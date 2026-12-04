"""Phase 6 part F — input robustness of the frozen C4 navigation policies.

Question: does the frozen DRL policy change drastically under small,
anatomy-preserving image perturbations? The raw uint8 validation volumes are
perturbed (Gaussian noise, intensity shift, contrast scaling), re-encoded,
and the frozen C4-S1/S2/S3 agents re-run on the temporary embeddings under
the §14A controlled identical-start protocol (start fractions 0.25/0.50/0.75,
reset seeds 4501/4502/4503, greedy argmax-Q on CPU, Reward V2 env config).
Perturbed trajectories are compared against the CLEAN re-encoded condition
(action-sequence equality, selected-set Jaccard, stopping-position shift,
confidence shift) so that pure re-encoding noise is separated from
perturbation effects. The stored-embedding clean reference is recorded as an
additional comparison row.

Mandatory first step — encoder reproduction
-------------------------------------------

The stored embeddings ``data/embeddings/{vid}.emb.pt`` were produced by
``src/training/train_classifier.py``'s ``extract_embeddings``: preprocessing
is exactly ``uint8 -> float32 / 255.0 -> (N,1,224,224)`` (no ImageNet
normalization; see ``src/datasets/oct_dataset.py``), encoded with
``encode_volume`` (batch 64, eval mode). The encoder, however, is the
FINE-TUNED encoder stored in ``checkpoints/classifier.pt`` (key "encoder") —
extraction ran with ``--extract-only`` after classifier training, loading
that state dict. Numerically verified on the first labeled validation volume
(AMD0803): the fine-tuned checkpoint encoder reproduces the stored
embeddings with max abs diff ~1.3e-5 (< 1e-3), while a fresh
``BScanEncoder(pretrained=True)`` does NOT (max abs diff ~15.8). This script
therefore tries the pretrained encoder first (the originally assumed
pipeline) and falls back to the checkpoint encoder; if NEITHER reproduces
the stored embeddings within 1e-3 it writes
``results/system_evaluation/robustness_summary.json`` with
status=ENCODER_REPRODUCTION_FAILED and stops — no robustness numbers are
ever produced on a mismatched pipeline.

Determinism: perturbation RNG is ``np.random.default_rng(2026)`` — one fresh
stream per perturbation condition, volumes consumed in fixed cohort order
(only the gaussian_noise conditions draw from it). All episode reset seeds
come from the frozen §14A schedule. Temporary embeddings are written to a
tempfile directory only — never into ``data/embeddings/``.

Run (frozen defaults = full protocol)::

    PYTHONPATH=. ../../../tools/tools/python.exe \\
        experiments/system_evaluation/robustness_eval.py

Smoke test (small, fast, non-default output dir)::

    PYTHONPATH=. ../../../tools/tools/python.exe \\
        experiments/system_evaluation/robustness_eval.py \\
        --volumes 1 --conditions gaussian_noise:2 --models C4-S1 \\
        --restarts 1 --out-dir /tmp/robustness_smoke
"""

from __future__ import annotations

import argparse
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
from scipy import stats as scipy_stats

try:  # namespace package when run from the repo root with PYTHONPATH=.
    from experiments.system_evaluation import common
except ImportError:  # direct script directory fallback
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import common

from src.env.oct_navigation_env import OCTNavigationEnv
from src.evaluation import adaptivity_analysis as aa
from src.models.encoder import BScanEncoder, encode_volume
from src.training.validation import _terminal_probs

SEED = 2026                      # perturbation RNG seed (recorded)
REPRODUCTION_THRESHOLD = 1e-3    # max abs embedding diff for reproduction
ENCODER_BATCH_SIZE = 64          # frozen runtime guard (CPU batch encoding)

CLEAN_CONDITION = "clean"                  # re-encoded, unperturbed
STORED_CONDITION = "stored"                # stored-embedding clean reference

# condition id -> (kind, magnitude); applied to uint8 images, clipped [0,255]
PERTURBATIONS: dict[str, tuple[str, float]] = {
    "gaussian_noise:2": ("gaussian_noise", 2.0),
    "gaussian_noise:5": ("gaussian_noise", 5.0),
    "intensity_shift:+10": ("intensity_shift", +10.0),
    "intensity_shift:-10": ("intensity_shift", -10.0),
    "contrast_scale:1.10": ("contrast_scale", 1.10),
    "contrast_scale:0.90": ("contrast_scale", 0.90),
}

try:
    from sklearn.metrics import roc_auc_score as _sk_auc
except ImportError:  # pragma: no cover - sklearn present on this host
    _sk_auc = None


# ---------------------------------------------------------------------------
# perturbations (uint8 in -> uint8 out, clipped to [0, 255], rounded)
# ---------------------------------------------------------------------------
def apply_perturbation(imgs_u8: np.ndarray, kind: str, magnitude: float,
                       rng: np.random.Generator) -> np.ndarray:
    """One anatomy-preserving perturbation on a uint8 (N,224,224) volume."""
    x = imgs_u8.astype(np.float64)
    if kind == "gaussian_noise":
        x = x + rng.normal(0.0, magnitude, size=x.shape)
    elif kind == "intensity_shift":
        x = x + magnitude
    elif kind == "contrast_scale":
        means = x.mean(axis=(1, 2), keepdims=True)
        x = means + (x - means) * magnitude
    else:  # pragma: no cover - guarded by PERTURBATIONS keys
        raise ValueError(f"unknown perturbation kind {kind!r}")
    return np.clip(np.rint(x), 0, 255).astype(np.uint8)


def _preprocess(imgs_u8: np.ndarray) -> torch.Tensor:
    """The exact stored-embedding preprocessing (src/datasets/oct_dataset.py):
    uint8 (N,224,224) -> float32 / 255.0 -> (N,1,224,224). No normalization."""
    return torch.from_numpy(imgs_u8).float().div(255.0).unsqueeze(1)


# ---------------------------------------------------------------------------
# mandatory encoder reproduction check
# ---------------------------------------------------------------------------
def check_encoder_reproduction(volume_id: str, imgs_u8: np.ndarray,
                               stored_emb: torch.Tensor,
                               batch_size: int) -> tuple[dict, torch.nn.Module | None]:
    """Re-encode ONE unperturbed volume and compare to the stored embeddings.

    Tries the originally assumed pipeline (BScanEncoder(pretrained=True))
    first, then the fine-tuned encoder from checkpoints/classifier.pt (the
    pipeline that actually produced the embeddings). Returns (diagnostics,
    encoder); encoder is None when neither reproduces within 1e-3.
    """
    x = _preprocess(imgs_u8)
    diag = {
        "volume_id": volume_id,
        "threshold_max_abs_diff": REPRODUCTION_THRESHOLD,
        "preprocessing": ("uint8 -> float32 / 255.0 -> (N,1,224,224); no "
                          "ImageNet normalization (src/datasets/oct_dataset.py)"),
        "encoding": f"encode_volume, batch_size={batch_size}, eval mode, CPU",
        "candidates": {},
    }
    candidates = []
    enc_pre = BScanEncoder(pretrained=True).eval()
    candidates.append(("pretrained_imagenet1k_v1", enc_pre))
    enc_ft = BScanEncoder(pretrained=False).eval()
    enc_ft.load_state_dict(
        torch.load(common.CLASSIFIER_PATH, weights_only=True)["encoder"])
    candidates.append(("finetuned_classifier_checkpoint", enc_ft))

    chosen = None
    for name, enc in candidates:
        emb = encode_volume(enc, x, batch_size, common.DEVICE)
        max_abs_diff = float((emb - stored_emb).abs().max())
        ok = max_abs_diff < REPRODUCTION_THRESHOLD
        diag["candidates"][name] = {"max_abs_diff": max_abs_diff,
                                    "reproduces": bool(ok)}
        if ok and chosen is None:
            chosen = (name, enc)
    if chosen is None:
        diag["status"] = "ENCODER_REPRODUCTION_FAILED"
        diag["encoder_used"] = None
        return diag, None
    diag["status"] = "OK"
    diag["encoder_used"] = chosen[0]
    return diag, chosen[1]


# ---------------------------------------------------------------------------
# rank-based AUC fallback (Mann-Whitney; used only if sklearn is unavailable)
# ---------------------------------------------------------------------------
def _rank_auc(labels: np.ndarray, scores: np.ndarray) -> float | None:
    labels = np.asarray(labels, dtype=int)
    scores = np.asarray(scores, dtype=float)
    n_pos = int(labels.sum())
    n_neg = int(labels.size - n_pos)
    if n_pos == 0 or n_neg == 0:
        return None
    ranks = scipy_stats.rankdata(scores, method="average")
    return float((ranks[labels == 1].sum() - n_pos * (n_pos + 1) / 2)
                 / (n_pos * n_neg))


def _auc(labels, scores) -> tuple[float | None, str]:
    labels = list(labels)
    if len(set(labels)) < 2:
        return None, "undefined (single-class label set)"
    if _sk_auc is not None:
        return float(_sk_auc(labels, scores)), "sklearn roc_auc_score"
    return _rank_auc(np.asarray(labels), np.asarray(scores)), \
        "manual rank-based (Mann-Whitney; sklearn unavailable)"


# ---------------------------------------------------------------------------
# controlled trajectories on a given embedding directory
# ---------------------------------------------------------------------------
@torch.no_grad()
def run_condition(condition_id: str, emb_dir: Path, cohort: list[dict],
                  actors: dict, classifier, schedule: list[dict]) -> list[dict]:
    """Run the frozen §14A controlled schedule for every actor on one
    embedding directory; returns one measurement row per trajectory."""
    env = OCTNavigationEnv(emb_dir, common.SPLITS_DIR / "val.csv",
                           classifier=classifier, random_start=True,
                           device=common.DEVICE, **common.c4_env_kwargs())
    rows = []
    for model_id, actor in actors.items():
        for entry in schedule:
            trace = aa._run_controlled_episode(env, actor, entry, model_id)
            probs = _terminal_probs(env)
            vol = cohort[int(entry["volume_idx"])]
            rows.append({
                "condition": condition_id,
                "volume_idx": int(entry["volume_idx"]),
                "volume_id": vol["name"],
                "model_id": model_id,
                "restart_id": int(entry["restart_id"]),
                "start_fraction": float(entry["start_fraction"]),
                "start_pos": int(entry["start_pos"]),
                "reset_seed": int(entry["reset_seed"]),
                "true_label": int(vol["label"]),
                "disease": vol["disease"],
                "termination_type": env.termination_type,
                "truncated": int(env.termination_type == "truncated"),
                "n_steps": int(trace["n_steps"]),
                "n_unique_visited": int(trace["n_unique_visited"]),
                "n_selected": int(trace["n_selected"]),
                "first_select_index": trace["first_select_index"],
                "stop_pos": env.stop_pos,
                "selected_indices": list(trace["selected_indices"]),
                "terminal_pred": (int(np.argmax(probs))
                                  if probs is not None else None),
                "terminal_prob_0": probs[0] if probs is not None else None,
                "terminal_prob_1": probs[1] if probs is not None else None,
                "action_sequence": list(trace["action_sequence"]),
            })
    return rows


# ---------------------------------------------------------------------------
# per-row comparisons vs the clean re-encoded condition
# ---------------------------------------------------------------------------
def _jaccard(a: list[int], b: list[int]) -> float:
    sa, sb = set(a), set(b)
    if not sa and not sb:
        return 1.0
    union = sa | sb
    return len(sa & sb) / len(union) if union else 1.0


def add_clean_comparisons(rows: list[dict], clean_rows: list[dict],
                          stored_burdens: dict[str, np.ndarray]) -> None:
    """Attach lesion coverage (from STORED burden — post-hoc truth) and the
    vs-clean comparisons (Jaccard, action-sequence equality, stopping-position
    shift, confidence shift) to every row, in place."""
    clean_by_key = {(r["volume_idx"], r["model_id"], r["restart_id"]): r
                    for r in clean_rows}
    for r in rows:
        burden = stored_burdens[r["volume_id"]]
        sel = aa.unique_selected_indices(
            {"selected_indices": r["selected_indices"]})
        r["lesion_coverage"] = (float(burden[sel].sum() / burden.sum())
                                if sel else 0.0)
        if r["condition"] == CLEAN_CONDITION:
            r["jaccard_vs_clean"] = None
            r["action_seq_equal_vs_clean"] = None
            r["stop_pos_shift_vs_clean"] = None
            r["conf_shift_vs_clean"] = None
            continue
        c = clean_by_key[(r["volume_idx"], r["model_id"], r["restart_id"])]
        r["jaccard_vs_clean"] = _jaccard(r["selected_indices"],
                                         c["selected_indices"])
        r["action_seq_equal_vs_clean"] = int(
            r["action_sequence"] == c["action_sequence"])
        if r["stop_pos"] is not None and c["stop_pos"] is not None:
            r["stop_pos_shift_vs_clean"] = int(r["stop_pos"] - c["stop_pos"])
        else:
            r["stop_pos_shift_vs_clean"] = None
        conf = (max(r["terminal_prob_0"], r["terminal_prob_1"])
                if r["terminal_prob_0"] is not None else None)
        c_conf = (max(c["terminal_prob_0"], c["terminal_prob_1"])
                  if c["terminal_prob_0"] is not None else None)
        r["conf_shift_vs_clean"] = (conf - c_conf
                                    if conf is not None and c_conf is not None
                                    else None)


# ---------------------------------------------------------------------------
# per-condition aggregates
# ---------------------------------------------------------------------------
def _mean(vals) -> float | None:
    vals = [v for v in vals if v is not None]
    return float(np.mean(vals)) if vals else None


def aggregate_condition(condition_id: str, rows: list[dict],
                        model_ids: list[str], cohort: list[dict]) -> dict:
    """Volume-level diagnostic aggregates per model (accuracy, AUC) plus
    trajectory-level acquisition and vs-clean divergence aggregates."""
    per_model = {}
    for m in model_ids:
        mrows = [r for r in rows if r["model_id"] == m]
        labels, scores, preds = [], [], []
        for vi, vol in enumerate(cohort):
            valid = [r for r in mrows
                     if r["volume_idx"] == vi and r["terminal_prob_1"] is not None]
            if not valid:
                continue
            p1 = float(np.mean([r["terminal_prob_1"] for r in valid]))
            p0 = float(np.mean([r["terminal_prob_0"] for r in valid]))
            labels.append(int(vol["label"]))
            scores.append(p1)
            preds.append(int(p1 >= p0))
        n_eval = len(labels)
        accuracy = (float(np.mean([p == y for p, y in zip(preds, labels)]))
                    if n_eval else None)
        auc, auc_method = _auc(labels, scores) if n_eval else (None, "n/a")
        per_model[m] = {"accuracy": accuracy, "auc": auc,
                        "auc_method": auc_method,
                        "n_evaluable_volumes": n_eval}
    accs = [v["accuracy"] for v in per_model.values() if v["accuracy"] is not None]
    aucs = [v["auc"] for v in per_model.values() if v["auc"] is not None]
    agg = {
        "n_trajectories": len(rows),
        "per_model": per_model,
        "accuracy_mean_over_models": _mean(accs),
        "auc_mean_over_models": _mean(aucs),
        "mean_lesion_coverage": _mean([r["lesion_coverage"] for r in rows]),
        "mean_n_unique_visited": _mean([r["n_unique_visited"] for r in rows]),
        "mean_n_selected": _mean([r["n_selected"] for r in rows]),
        "truncation_rate": (float(np.mean([r["truncated"] for r in rows]))
                            if rows else None),
    }
    if condition_id == CLEAN_CONDITION:
        agg.update({
            "trajectory_divergence_vs_clean": None,
            "mean_jaccard_vs_clean": None,
            "mean_action_seq_equal_vs_clean": None,
            "mean_stop_pos_shift_vs_clean": None,
            "mean_conf_shift_vs_clean": None,
            "mean_abs_conf_shift_vs_clean": None,
            "vs_clean_note": "reference condition; comparisons undefined",
        })
    else:
        shifts = [r["conf_shift_vs_clean"] for r in rows]
        agg.update({
            "trajectory_divergence_vs_clean": float(np.mean(
                [1 - r["action_seq_equal_vs_clean"] for r in rows])) if rows else None,
            "mean_jaccard_vs_clean": _mean([r["jaccard_vs_clean"] for r in rows]),
            "mean_action_seq_equal_vs_clean": _mean(
                [r["action_seq_equal_vs_clean"] for r in rows]),
            "mean_stop_pos_shift_vs_clean": _mean(
                [r["stop_pos_shift_vs_clean"] for r in rows]),
            "mean_conf_shift_vs_clean": _mean(shifts),
            "mean_abs_conf_shift_vs_clean": _mean(
                [abs(s) if s is not None else None for s in shifts]),
        })
    return agg


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------
def parse_args(argv=None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--volumes", type=int, default=None,
                    help="use only the first N labeled validation volumes "
                         "(smoke tests; default: all 18)")
    ap.add_argument("--conditions", type=str, default=None,
                    help="comma-separated perturbation condition ids to run "
                         "(default: all six); clean and stored always run")
    ap.add_argument("--models", type=str, default=None,
                    help="comma-separated frozen model ids (default: C4-S1,"
                         "C4-S2,C4-S3)")
    ap.add_argument("--restarts", type=int, default=len(aa.START_FRACTIONS),
                    help="use only the first N controlled restart strata "
                         "(smoke tests; default: all 3)")
    ap.add_argument("--batch-size", type=int, default=ENCODER_BATCH_SIZE,
                    help="encoder batch size (frozen default: 64)")
    ap.add_argument("--out-dir", type=Path, default=common.RESULTS_DIR,
                    help="output directory (default: results/system_evaluation)")
    return ap.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    t_start = time.time()
    common.ensure_output_dirs()
    out_dir = common.safe_output_path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # frozen artifact identity (classifier MD5 — computed, never assumed)
    clf_md5 = common.classifier_md5()
    if clf_md5 != common.CLASSIFIER_MD5:
        raise RuntimeError(f"classifier MD5 mismatch: {clf_md5}")

    # the only measurement cohort: the 18 labeled validation volumes
    cohort = common.load_labeled_val_volumes()
    if args.volumes is not None:
        cohort = cohort[: args.volumes]
    volume_ids = [v["name"] for v in cohort]

    model_ids = (args.models.split(",") if args.models
                 else list(common.model_registry()))
    selected_conditions = (args.conditions.split(",") if args.conditions
                           else list(PERTURBATIONS))
    unknown = [c for c in selected_conditions if c not in PERTURBATIONS]
    if unknown:
        raise ValueError(f"unknown condition ids {unknown}; "
                         f"valid: {sorted(PERTURBATIONS)}")

    print(f"[robustness] cohort: {len(cohort)} volumes; models: {model_ids}; "
          f"perturbations: {selected_conditions}")

    # raw uint8 volumes + stored embeddings (stored burden = post-hoc truth)
    imgs_by_id: dict[str, np.ndarray] = {}
    stored_emb_by_id: dict[str, torch.Tensor] = {}
    stored_burdens: dict[str, np.ndarray] = {}
    for v in cohort:
        proc = common.load_processed_volume(v["name"])
        imgs_by_id[v["name"]] = proc["imgs"]
        emb, burden = common.load_embeddings(v["name"])
        stored_emb_by_id[v["name"]] = torch.from_numpy(emb)
        stored_burdens[v["name"]] = burden

    # ---- mandatory encoder reproduction check (first cohort volume) ----
    repro_vid = volume_ids[0]
    repro_diag, encoder = check_encoder_reproduction(
        repro_vid, imgs_by_id[repro_vid], stored_emb_by_id[repro_vid],
        args.batch_size)
    print(f"[robustness] encoder reproduction: {repro_diag['status']} "
          f"(used: {repro_diag['encoder_used']})")
    if encoder is None:
        payload = {
            "status": "ENCODER_REPRODUCTION_FAILED",
            "encoder_reproduction": repro_diag,
            "hardware_info": common.hardware_info(),
            "seed": SEED,
            "note": ("no robustness numbers produced: the stored embeddings "
                     "could not be reproduced within "
                     f"{REPRODUCTION_THRESHOLD} by any candidate encoder"),
        }
        common.write_json(out_dir / "robustness_summary.json", payload)
        return 1

    classifier = common.load_classifier()

    # frozen actors, loaded once (identity verified inside load_frozen_actor);
    # state_dim from a constructed env's observation space, as committed §14A
    probe_env = OCTNavigationEnv(common.EMB_DIR, common.SPLITS_DIR / "val.csv",
                                 classifier=classifier, random_start=True,
                                 device=common.DEVICE, **common.c4_env_kwargs())
    state_dim = int(probe_env.observation_space.shape[0])
    actors = {m: common.load_frozen_actor(m, state_dim)[0] for m in model_ids}

    # frozen §14A controlled schedule over the actual depths
    depths = [int(stored_emb_by_id[v].shape[0]) for v in volume_ids]
    schedule = [e for e in aa.build_controlled_schedule(depths)
                if e["restart_id"] < args.restarts]

    conditions = [CLEAN_CONDITION, *selected_conditions, STORED_CONDITION]
    all_rows: list[dict] = []
    for cond in conditions:
        t0 = time.time()
        if cond == STORED_CONDITION:
            rows = run_condition(cond, common.EMB_DIR, cohort, actors,
                                 classifier, schedule)
        else:
            with tempfile.TemporaryDirectory(
                    prefix="robustness_emb_") as tmp:
                tmp_dir = Path(tmp)
                if cond == CLEAN_CONDITION:
                    perturbed = {v: imgs_by_id[v] for v in volume_ids}
                else:
                    kind, mag = PERTURBATIONS[cond]
                    # one fresh recorded stream per condition, cohort order
                    rng = np.random.default_rng(SEED)
                    perturbed = {v: apply_perturbation(imgs_by_id[v], kind,
                                                       mag, rng)
                                 for v in volume_ids}
                label_by_id = {v["name"]: int(v["label"]) for v in cohort}
                for v in volume_ids:
                    emb = encode_volume(encoder, _preprocess(perturbed[v]),
                                        args.batch_size, common.DEVICE)
                    torch.save({"emb": emb,
                                "burden": torch.from_numpy(stored_burdens[v]),
                                "label": label_by_id[v],
                                "name": v},
                               tmp_dir / f"{v}.emb.pt")
                rows = run_condition(cond, tmp_dir, cohort, actors,
                                     classifier, schedule)
        all_rows.extend(rows)
        print(f"[robustness] condition {cond}: {len(rows)} trajectories "
              f"in {time.time() - t0:.1f}s")

    clean_rows = [r for r in all_rows if r["condition"] == CLEAN_CONDITION]
    add_clean_comparisons(all_rows, clean_rows, stored_burdens)

    # ---- CSV: one row per condition x volume x model x restart ----
    csv_fields = [
        "condition", "volume_idx", "volume_id", "model_id", "restart_id",
        "start_fraction", "start_pos", "reset_seed", "true_label", "disease",
        "termination_type", "truncated", "n_steps", "n_unique_visited",
        "n_selected", "first_select_index", "stop_pos", "terminal_pred",
        "terminal_prob_0", "terminal_prob_1", "lesion_coverage",
        "jaccard_vs_clean", "action_seq_equal_vs_clean",
        "stop_pos_shift_vs_clean", "conf_shift_vs_clean", "action_sequence",
    ]
    csv_rows = []
    for r in all_rows:
        row = {k: r.get(k) for k in csv_fields}
        row["action_sequence"] = "|".join(
            str(a) for a in r["action_sequence"])
        csv_rows.append(row)
    csv_path = common.write_csv(out_dir / "robustness_results.csv",
                                csv_fields, csv_rows)

    # ---- summary JSON ----
    per_condition = {}
    for cond in conditions:
        crows = [r for r in all_rows if r["condition"] == cond]
        per_condition[cond] = aggregate_condition(cond, crows, model_ids,
                                                  cohort)
    summary = {
        "status": "OK",
        "section": "Phase 6 part F — input robustness",
        "encoder_reproduction": repro_diag,
        "seed": SEED,
        "perturbation_rng": {
            "seed": SEED,
            "scheme": ("one fresh np.random.default_rng(2026) per "
                       "perturbation condition; volumes consumed in fixed "
                       "cohort order; only gaussian_noise conditions draw"),
        },
        "perturbations": {c: {"kind": PERTURBATIONS[c][0],
                              "magnitude": PERTURBATIONS[c][1],
                              "domain": "uint8, clipped to [0,255], rounded"}
                          for c in selected_conditions},
        "comparison_reference": ("all vs-clean comparisons use the "
                                 "re-encoded clean condition so encoding "
                                 "noise is separated from perturbation "
                                 "effects; 'stored' is the stored-embedding "
                                 "clean reference row set"),
        "conditions_run": conditions,
        "models": model_ids,
        "model_registry": {m: {"checkpoint_path": s.checkpoint_path,
                               "checkpoint_sha256": s.checkpoint_sha256,
                               "training_seed": s.training_seed}
                           for m, s in common.model_registry().items()
                           if m in model_ids},
        "classifier_md5": clf_md5,
        "env_config": common.c4_env_kwargs(),
        "schedule": {"start_fractions": [float(f) for f in aa.START_FRACTIONS],
                     "controlled_reset_seeds": [int(s) for s in
                                                aa.CONTROLLED_RESET_SEEDS],
                     "restarts_used": int(args.restarts)},
        "n_volumes": len(cohort),
        "volume_ids": volume_ids,
        "cli": {"volumes": args.volumes, "conditions": args.conditions,
                "models": args.models, "restarts": args.restarts,
                "batch_size": args.batch_size, "out_dir": str(out_dir)},
        "hardware_info": common.hardware_info(),
        "runtime_seconds": time.time() - t_start,
        "per_condition": per_condition,
    }
    json_path = common.write_json(out_dir / "robustness_summary.json", summary)
    print(f"[robustness] wrote {csv_path}")
    print(f"[robustness] wrote {json_path} "
          f"({time.time() - t_start:.1f}s total)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
