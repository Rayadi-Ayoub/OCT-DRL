"""NEH development-aware evaluation of the FROZEN final V2.1 model
(V21_FINAL_MODEL_SPEC.md §3; plan = V21_EXTERNAL_COHORT_FEASIBILITY.md §4,
arm A1 only).

LABEL (binding, feasibility §4.7): every result produced here is a
**development-aware external** consistency check — the NEH cohort informed
the design of the system under test. NOTHING here is confirmatory external
validation, and no gate depends on it.

Scope (executor directive):
  * NATIVE-depth execution only (feasibility §4.1 A1; the fractional action
    space is depth-relative, no resampling, no adapter; the resampled-512
    continuity arm is out of scope for this run);
  * final model = M1 (configs/m1_fractional.json), full-pool final probe
    (data/probes/final/classifier.pt), final checkpoints
    results/final_model/seed{0,1,2}/ckpt_best.pt;
  * NEH embeddings = data/embeddings_neh_final/ (re-encoded with the final
    encoder by scripts/extract_neh_final_embeddings.py — representation
    consistency; the frozen-V2-encoder cache is NOT used);
  * cohorts: binary (98 vols: 48 AMD + 50 DME, AMD=0/DME=1) and OOD
    (50 Normal; forced-choice confidence/entropy + navigation only — NEVER
    accuracy; the system is never presented as 3-class);
  * schedule: frozen build_val_schedule(depths, val_seed=0, restarts=3)
    (identical construction to the frozen V2 validation harness);
  * metrics: src/eval_v21.py conventions (volume = statistical unit,
    Wilson 95% CI, clustered bootstrap seed 44, per-volume argmax of
    restart-meaned terminal probs headline + per-episode secondary);
  * baselines (same representation, same probe): central-1, uniform-K,
    matched-K random (K = DRL unique selections per restart, seed 42,
    1000 draws) — feasibility §4.5 subset required by the directive;
  * navigation sanity: clamped-jump share (expected ~0 for fractional
    actions — verified, see clamped_jump_block), STOP/truncation/
    premature-STOP rates, IR/SR vs native N.

Lesion coverage is NOT computed: NEH has no lesion masks (burden = 0, B_v
== 0 -> coverage undefined, never fabricated — neh convention).

Reads neh_external_validation (cohort CSVs) READ-ONLY. Writes exactly once
per output dir (refuse-to-rerun guard, feasibility §4.9); --overwrite
replaces outputs wholesale.

Usage (from v21_finalization root):
  python scripts/eval_neh_final.py                 # all 3 seeds, both cohorts
  python scripts/eval_neh_final.py --seed 0 --cohort binary
"""

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

V21_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(V21_ROOT))

from src.agents.masked_dqn_v21 import MaskedDQNAgent  # noqa: E402
from src.env.oct_navigation_env_v21 import (  # noqa: E402
    N_MOVE_ACTIONS, OCTNavigationEnvV21)
from src.eval_v21 import (  # noqa: E402
    VAL_SEED, RESTARTS, _jsonable, build_val_schedule, diagnostic_metrics,
    episode_metrics, eval_central1_and_uniform, eval_matched_k_random,
    load_fold_embeddings, navigation_block, pooled_rows_metrics,
    run_fold_traces, volume_predictions, wilson_ci)
from src.models.classifier import VolumeClassifier  # noqa: E402
from src.probes.fold_probe import _guard_out  # noqa: E402

NEH_ROOT = V21_ROOT.parent / "neh_external_validation"   # READ-ONLY
EMB_DIR = V21_ROOT / "data" / "embeddings_neh_final"
PROBE = V21_ROOT / "data" / "probes" / "final" / "classifier.pt"
CONFIG_PATH = V21_ROOT / "configs" / "m1_fractional.json"
FINAL_ROOT = V21_ROOT / "results" / "final_model"
OUT_ROOT = V21_ROOT / "results" / "neh_dev_aware"

COHORTS = {
    "binary": {"csv": NEH_ROOT / "data" / "cohort_binary_env.csv",
               "n_volumes": 98, "labeled_classes": True},
    "ood": {"csv": NEH_ROOT / "data" / "cohort_ood_normal_env.csv",
            "n_volumes": 50, "labeled_classes": False},
}
SEEDS = (0, 1, 2)

DEV_AWARE_LABEL = ("development-aware external evaluation — this cohort "
                   "informed the design of the system under test; results "
                   "are consistency checks, not confirmatory external "
                   "validation")


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def md5_of(path: Path) -> str:
    return hashlib.md5(Path(path).read_bytes()).hexdigest()


def clamped_jump_block(traces: list[dict]) -> dict:
    """Clamped-jump share over MOVEMENT steps (navigation sanity check).

    For each executed movement step: intended = pos_before + jump (the
    fractional/absolute jump at the volume's native depth, from the trace's
    move_jumps_at_native_depth); the step is CLIPPED if the intended target
    lies outside [0, N-1] (the env clips the landing). Legacy mode (M1)
    additionally logs full no-ops as notes: 'boundary_clip' (clipped to the
    current position) and 'zero_rounding_noop' (fractional jump rounds to 0
    at this N — a priced no-op, NOT a clamp). Expected for the fractional
    action space: clip share ~0 (jumps are depth-relative, magnitude
    <= (N-1)/16 or 1 scan), unlike the frozen V2 absolute jumps at native
    NEH depths.
    """
    n_move = n_clip = n_noop_boundary = n_zero_round = 0
    per_volume = {}
    for t in traces:
        n = int(t["volume_depth"])
        jumps = [int(j) for j in t["move_jumps_at_native_depth"]]
        pos_before = int(t["start_pos"])
        v_move = v_clip = 0
        for s in t["steps"]:
            a = int(s["action"])
            if a < N_MOVE_ACTIONS:
                n_move += 1
                v_move += 1
                jump = jumps[a]
                intended = pos_before + jump
                if intended < 0 or intended > n - 1:
                    n_clip += 1
                    v_clip += 1
                note = s.get("note")
                if note == "boundary_clip":
                    n_noop_boundary += 1
                elif note == "zero_rounding_noop":
                    n_zero_round += 1
            pos_before = int(s["pos"])
        key = t["volume_id"]
        pm = per_volume.setdefault(key, {"move_steps": 0, "clipped": 0})
        pm["move_steps"] += v_move
        pm["clipped"] += v_clip
    return {
        "definition": ("movement step clipped iff pos_before + jump outside "
                       "[0, N-1] at native depth N (landing clipped by the "
                       "env); share over all executed movement steps"),
        "n_move_steps": n_move,
        "n_clipped": n_clip,
        "clipped_share": (n_clip / n_move) if n_move else None,
        "n_noop_boundary_clip": n_noop_boundary,
        "n_zero_rounding_noop": n_zero_round,
        "zero_rounding_note": ("fractional +-1/64 rounds to jump 0 at short "
                               "N (priced no-op in M1 legacy mode, masked "
                               "under full mask) — pre-registered structural "
                               "caveat (feasibility §4.1), NOT a clamp"),
        "per_volume": per_volume,
    }


def ood_block(traces: list[dict]) -> dict:
    """OOD forced-choice behavior (feasibility §4.2/§4.6): per-volume
    restart-meaned forced-choice AMD probability and 2-class entropy, plus
    episode-level aggregates. NEVER accuracy — Normal has no valid binary
    ground truth in this system."""
    vols = volume_predictions(traces)
    p_amd, ent = [], []
    for v in vols:
        mp = v["mean_terminal_probs"]
        if mp is None:
            continue
        p = float(np.clip(mp[0], 1e-12, 1 - 1e-12))
        p_amd.append(p)
        ent.append(float(-(p * np.log(p) + (1 - p) * np.log(1 - p))))
    ep_probs = [t["terminal_probs"][0] for t in traces
                if t["terminal_probs"] is not None]
    return {
        "unit_note": "forced-choice confidence/entropy ONLY — never "
                     "accuracy; the system is never presented as 3-class",
        "n_volumes_with_forced_choice": len(p_amd),
        "p_amd_volume": {"mean": float(np.mean(p_amd)),
                         "sd": float(np.std(p_amd, ddof=1)) if len(p_amd) > 1
                         else 0.0,
                         "median": float(np.median(p_amd)),
                         "min": float(np.min(p_amd)),
                         "max": float(np.max(p_amd))},
        "entropy_volume_nats": {"mean": float(np.mean(ent)),
                                "sd": float(np.std(ent, ddof=1))
                                if len(ent) > 1 else 0.0},
        "p_amd_episode_mean": float(np.mean(ep_probs))
        if ep_probs else None,
        "per_volume": [{"volume_id": v["volume_id"],
                        "mean_terminal_probs": v["mean_terminal_probs"],
                        "n_selected_mean": v["mean_n_selected"],
                        "truncation_fraction": v["truncation_fraction"]}
                       for v in vols],
    }


def evaluate_seed_cohort(seed: int, cohort: str, cfg: dict,
                         overwrite: bool = False) -> dict:
    spec = COHORTS[cohort]
    out_dir = _guard_out(OUT_ROOT / f"seed{seed}" / cohort, V21_ROOT)
    manifest_path = out_dir / "eval_manifest.json"
    if manifest_path.exists() and not overwrite:
        raise SystemExit(f"REFUSED: {manifest_path} exists (decision-freeze "
                         "guard, feasibility §4.9); pass --overwrite")
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    ckpt = torch.load(PROBE, weights_only=True)
    clf = VolumeClassifier()
    clf.load_state_dict(ckpt["classifier"])
    clf.eval()
    for p in clf.parameters():
        p.requires_grad_(False)

    env = OCTNavigationEnvV21(EMB_DIR, spec["csv"], classifier=clf,
                              max_steps=cfg["max_steps"], **cfg["env"])
    n_volumes = len(env.df)
    assert n_volumes == spec["n_volumes"], \
        f"cohort {cohort}: expected {spec['n_volumes']} volumes, env has {n_volumes}"

    agent = MaskedDQNAgent(seed=seed, **cfg["agent"])
    ckpt_path = FINAL_ROOT / f"seed{seed}" / "ckpt_best.pt"
    ckpt_meta = agent.load(ckpt_path)
    agent.q.eval()
    for p in agent.q.parameters():
        p.requires_grad_(False)

    meta = {"config": cfg["name"], "seed": int(seed), "fold": "neh_native",
            "cohort": cohort}
    traces = run_fold_traces(env, agent, val_seed=VAL_SEED,
                             restarts=RESTARTS, meta=meta)
    assert len(traces) == n_volumes * RESTARTS, \
        f"trace count {len(traces)} != {n_volumes * RESTARTS}"
    traces_path = out_dir / "traces.jsonl"
    with open(traces_path, "w", encoding="utf-8") as f:
        for t in traces:
            f.write(json.dumps(t, default=_jsonable) + "\n")

    embs = load_fold_embeddings(env)
    vols = volume_predictions(traces)
    ep = episode_metrics(traces)
    nav = navigation_block(traces, embs, masked_config=False)
    nav["clamped_jump_analysis"] = clamped_jump_block(traces)

    result = {
        "label": DEV_AWARE_LABEL,
        "arm": "A1 native-depth (no resampling; fractional actions are "
               "depth-relative)",
        "cohort": cohort,
        "run": {"config": cfg["name"], "seed": int(seed),
                "fold": "neh_native",
                "checkpoint": str(ckpt_path.relative_to(V21_ROOT)),
                "checkpoint_meta": ckpt_meta},
        "schedule": {"val_seed": VAL_SEED, "restarts": RESTARTS},
        "n_volumes": n_volumes,
        "diagnostics_episode_secondary": ep,
        "navigation": nav,
    }

    if spec["labeled_classes"]:
        keys = np.array([v["volume_id"] for v in vols])
        y = np.array([v["true_label"] for v in vols])
        pred = np.array([v["volume_pred"] if v["volume_pred"] is not None
                         else 1 - v["true_label"] for v in vols])
        p_amd = np.array([v["mean_terminal_probs"][0]
                          if v["mean_terminal_probs"] is not None else 0.5
                          for v in vols])
        diag = diagnostic_metrics(y, pred, p_amd, keys)
        diag["per_volume"] = vols
        result["diagnostics_volume_headline"] = diag

        vols_list = [{"volume_id": vid, "emb": e} for vid, e in embs.items()]
        baseline_rows = eval_central1_and_uniform(clf, vols_list, "neh")
        baseline_rows += eval_matched_k_random(clf, embs, traces, "neh")
        baseline_block: dict[str, list] = {}
        for r in baseline_rows:
            mk = r["method"] if r["method"] in ("central_1",
                                                "matched_k_random") \
                else f"{r['method']}_K{r['K']}"
            baseline_block.setdefault(mk, []).append(r)
        baselines = {}
        for mk, rows in baseline_block.items():
            baselines[mk] = {**pooled_rows_metrics(rows),
                             "mean_n_selected": float(np.mean(
                                 [r["n_selected"] for r in rows])),
                             "per_volume": rows}
        result["baselines"] = baselines
        result["coverage_note"] = ("lesion coverage not computed: NEH has "
                                   "no lesion masks (burden=0) — coverage "
                                   "undefined, never fabricated")
    else:
        result["ood_forced_choice"] = ood_block(traces)
        result["diagnostics_volume_headline"] = None
        result["accuracy_note"] = ("OOD Normal cohort: accuracy is NEVER "
                                   "computed or reported (feasibility "
                                   "§4.2/§4.6); forced-choice confidence/"
                                   "entropy and navigation behavior only")

    with open(out_dir / "run_metrics.json", "w", encoding="utf-8") as f:
        json.dump(result, f, indent=1, default=_jsonable)

    manifest = {
        "status": "complete",
        "label": DEV_AWARE_LABEL,
        "cohort": cohort, "seed": int(seed),
        "git_head": None,
        "wall_sec": float(time.perf_counter() - t0),
        "checkpoint": str(ckpt_path.relative_to(V21_ROOT)),
        "checkpoint_sha256": sha256_of(ckpt_path),
        "probe_md5": md5_of(PROBE),
        "probe_sha256": sha256_of(PROBE),
        "embeddings_dir": str(EMB_DIR.relative_to(V21_ROOT)),
        "embeddings_manifest_sha256": sha256_of(EMB_DIR / "_manifest.json"),
        "cohort_csv": str(spec["csv"]),
        "cohort_csv_read_only": True,
        "n_traces": len(traces),
        "expected_traces": n_volumes * RESTARTS,
        "outputs": ["traces.jsonl", "run_metrics.json"],
    }
    import subprocess
    try:
        manifest["git_head"] = subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True,
            check=True, cwd=V21_ROOT).stdout.strip()
    except Exception:
        manifest["git_head"] = "unknown"
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=1, default=_jsonable)
    return result


def mean_sd(vals) -> dict:
    vals = [v for v in vals if v is not None]
    if not vals:
        return None
    return {"mean": float(np.mean(vals)),
            "sd": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
            "n_seeds": len(vals)}


def summarize(out_root: Path = OUT_ROOT) -> dict:
    """Per-seed + 3-seed mean±SD summary across both cohorts."""
    summary = {"label": DEV_AWARE_LABEL, "cohorts": {}}
    for cohort, spec in COHORTS.items():
        per_seed = {}
        for seed in SEEDS:
            with open(out_root / f"seed{seed}" / cohort /
                      "run_metrics.json") as f:
                r = json.load(f)
            entry = {"n_volumes": r["n_volumes"],
                     "n_traces": r["diagnostics_episode_secondary"]
                     ["n_episodes"],
                     "navigation": {
                         "stop_rate": r["navigation"]["stop_rate"],
                         "truncation_rate": r["navigation"]
                         ["truncation_rate"],
                         "premature_stop_share_of_episodes":
                             r["navigation"]
                             ["premature_stop_share_of_episodes"],
                         "inspection_ratio_mean": r["navigation"]
                         ["inspection_ratio"]["mean"],
                         "selection_ratio_mean": r["navigation"]
                         ["selection_ratio"]["mean"],
                         "clamped_jump_share": r["navigation"]
                         ["clamped_jump_analysis"]["clipped_share"],
                         "n_move_steps": r["navigation"]
                         ["clamped_jump_analysis"]["n_move_steps"],
                         "n_zero_rounding_noop": r["navigation"]
                         ["clamped_jump_analysis"]
                         ["n_zero_rounding_noop"],
                     }}
            if spec["labeled_classes"]:
                d = r["diagnostics_volume_headline"]
                entry["diagnostics"] = {
                    "accuracy": d["accuracy"],
                    "accuracy_wilson_ci95": d["accuracy_wilson_ci95"],
                    "balanced_accuracy": d["balanced_accuracy"],
                    "sensitivity_amd_recall": d["sensitivity_amd_recall"],
                    "specificity_dme_recall": d["specificity_dme_recall"],
                    "f1_macro": d["f1_macro"],
                    "roc_auc_amd_positive": d["roc_auc_amd_positive"],
                    "ece": d["ece"],
                    "brier_full_vector": d["brier_full_vector"],
                    "confusion_matrix_labels_0amd_1dme":
                        d["confusion_matrix_labels_0amd_1dme"],
                }
                entry["baselines"] = {
                    mk: {"accuracy": b["accuracy"],
                         "roc_auc_amd_positive":
                             b["roc_auc_amd_positive"],
                         "mean_n_selected": b["mean_n_selected"]}
                    for mk, b in r["baselines"].items()}
            else:
                o = r["ood_forced_choice"]
                entry["ood"] = {"p_amd_volume": o["p_amd_volume"],
                                "entropy_volume_nats":
                                    o["entropy_volume_nats"]}
            per_seed[f"seed{seed}"] = entry

        agg = {}
        if spec["labeled_classes"]:
            for k in ("accuracy", "balanced_accuracy",
                      "sensitivity_amd_recall", "specificity_dme_recall",
                      "f1_macro", "roc_auc_amd_positive", "ece"):
                agg[k] = mean_sd([s["diagnostics"][k]
                                  for s in per_seed.values()])
        for k in ("stop_rate", "truncation_rate",
                  "premature_stop_share_of_episodes",
                  "inspection_ratio_mean", "selection_ratio_mean",
                  "clamped_jump_share"):
            agg[k] = mean_sd([s["navigation"][k]
                              for s in per_seed.values()])
        summary["cohorts"][cohort] = {"per_seed": per_seed,
                                      "seeds_mean_sd": agg}
    out_path = _guard_out(out_root / "neh_dev_aware_summary.json", V21_ROOT)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=1, default=_jsonable)
    return summary


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--cohort", choices=list(COHORTS), default=None)
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--summarize-only", action="store_true")
    args = ap.parse_args()

    if args.summarize_only:
        s = summarize()
        print(json.dumps({c: v["seeds_mean_sd"]
                          for c, v in s["cohorts"].items()},
                         indent=1, default=_jsonable))
        return 0

    with open(CONFIG_PATH) as f:
        cfg = json.load(f)
    seeds = [args.seed] if args.seed is not None else list(SEEDS)
    cohorts = [args.cohort] if args.cohort else list(COHORTS)
    for seed in seeds:
        if seed not in SEEDS:
            ap.error(f"seed {seed} outside the sealed set {SEEDS}")
        for cohort in cohorts:
            r = evaluate_seed_cohort(seed, cohort, cfg,
                                     overwrite=args.overwrite)
            nav = r["navigation"]
            line = (f"seed{seed}/{cohort}: traces "
                    f"{r['diagnostics_episode_secondary']['n_episodes']} "
                    f"stop {nav['stop_rate']:.3f} trunc "
                    f"{nav['truncation_rate']:.3f} clamped "
                    f"{nav['clamped_jump_analysis']['clipped_share']}")
            if cohort == "binary":
                d = r["diagnostics_volume_headline"]
                line += (f" acc {d['accuracy']:.4f} "
                         f"(Wilson {d['accuracy_wilson_ci95'][0]:.3f}-"
                         f"{d['accuracy_wilson_ci95'][1]:.3f}) AUC "
                         f"{d['roc_auc_amd_positive']:.4f}")
            else:
                line += (f" p_AMD mean "
                         f"{r['ood_forced_choice']['p_amd_volume']['mean']:.3f}")
            print(line, flush=True)
    summarize()
    return 0


if __name__ == "__main__":
    sys.exit(main())
