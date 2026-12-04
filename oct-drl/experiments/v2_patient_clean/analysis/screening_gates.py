"""V2 reward screening — gate evaluation over the frozen 11-config matrix.

Reads (read-only):
  - runs/v2_patient_clean/<CONFIG>/seed0/val_traces_ep*.jsonl   (8 cadences)
  - runs/v2_patient_clean/<CONFIG>/seed0/val_history.jsonl      (cross-check only)
  - data/embeddings_v2/<VOLUME>.emb.pt                          (burden only)
  - data/splits/v2/val.csv                                      (labeled cohort only)
  - results/v2_patient_clean/analysis/v3_stop_economics_train.json (G3 reference)

NEVER reads test.csv (refused by name). No training. Deterministic: the only
RNG is one np.random.default_rng(BASELINE_SEED=42) stream for the matched
Random-K (A2) coverage reference, mirroring src/training/baselines.py
conventions exactly (K = per-restart n_selected, N = volume_depth, 1000 draws,
volume -> restart -> draw order; the A3 inspection-matched subset draw is
consumed unconditionally after each A2 draw so the stream matches the frozen
baselines.py discipline, even though A3 itself is not computed here — the
classifier is outside the declared read scope).

Gates are applied exactly per reports/v2_reward_design.md §3.3 / §4:
  G0 kill: acc >= 15/18; class-collapse constraints carried from B1 L1
           (AMD/DME recall >= 0.50, |recall gap| <= 0.50, predicted-class
           count >= 2 per class; invalid-STOP <= 5%; truncation <= 0.50;
           diagnostic_complete; scripted-collapse rejection per B1 §11 R2);
  G1 primary: (a) mean n_unique_selected > 1; (b) mean n_selected/64 < 0.5;
           (c) coverage > Random-K bar;
  G2 lexicographic ranking among G1-passers: coverage margin, accuracy,
           InspectionRatio, selection efficiency;
  G3 analytic cross-check vs v3_stop_economics argmax-k (qualitative).

Output: results/v2_patient_clean/analysis/screening_gates.json
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

# Frozen constants (src/training/baselines.py — never tuning knobs).
BASELINE_SEED = 42
N_BASELINE_DRAWS = 1000

CONFIGS = [
    "R0_ref", "R1_beta_low", "R2_beta_high", "R3_kappa_low", "R4_kappa_high",
    "R5_ptrunc_low", "R6_ptrunc_high", "R7_gamma_099", "R8_gamma_0995",
    "R9_lesion_high", "R10_spam_stress",
]
CADENCES = [250, 500, 750, 1000, 1250, 1500, 1750, 2000]
FINAL_EPISODE = 2000
MAX_STEPS = 64

# G0 thresholds (v2_reward_design.md §3.3 + B1 L1 carried floors).
G0_ACC_MIN_NUM, G0_N_VOLUMES = 15, 18          # val accuracy >= 15/18
RECALL_FLOOR = 0.50                            # B1 §5 (6/12, 3/6 as fractions)
RECALL_GAP_MAX = 0.50
PRED_COUNT_MIN = 2                             # per predicted class (2/18)
INVALID_STOP_MAX = 0.05
TRUNCATION_MAX = 0.50
# B1 §11 R2 scripted collapse (reject iff ALL THREE).
R2_P_K1 = 0.90
R2_POS_IQR = 0.05
R2_CLASS_DIFF = 0.5
# G1 thresholds.
G1B_CAP_OCCUPANCY = 0.5


def _refuse_test(path_like) -> None:
    if "test" in Path(path_like).name.lower():
        raise SystemExit(f"REFUSED: TEST split is sealed ({path_like}).")


def _load_traces(path: Path) -> list[dict]:
    traces = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                traces.append(json.loads(line))
    return sorted(traces, key=lambda t: (t["volume_idx"], t["restart_id"]))


def _load_burden(emb_dir: Path, volume_id: str) -> np.ndarray:
    blob = torch.load(emb_dir / f"{volume_id}.emb.pt", map_location="cpu",
                      weights_only=True)
    return blob["burden"].numpy()


def _iqr(values: list[float]) -> float:
    if not values:
        return 0.0
    q = np.percentile(np.asarray(values, dtype=float), [25, 75])
    return float(q[1] - q[0])


def evaluate_cadence(traces: list[dict], burdens: dict[str, np.ndarray],
                     rng: np.random.Generator) -> dict:
    """All metrics for one checkpoint; consumes the shared baseline stream in
    fixed volume -> restart -> draw order (A2 subset first, A3 subset drawn
    and discarded, both unconditional — baselines.py stream discipline)."""
    by_volume: dict[int, list[dict]] = {}
    for t in traces:
        by_volume.setdefault(int(t["volume_idx"]), []).append(t)

    volumes = []
    for volume_idx in sorted(by_volume):
        restarts = by_volume[volume_idx]
        rk_restart_means = []
        for t in restarts:  # restart_id order (traces pre-sorted)
            n = int(t["volume_depth"])
            k = int(t["n_selected"])
            m = int(t["n_unique_visited"])
            burden = burdens[t["volume_id"]]
            b_total = float(burden.sum())
            cov_draws = []
            for _ in range(N_BASELINE_DRAWS):
                sel = rng.choice(n, size=k, replace=False)      # A2
                rng.choice(n, size=m, replace=False)            # A3 (stream only)
                if b_total > 0:
                    # K == 0 -> empty selection sums to 0.0 -> coverage 0.0.
                    cov_draws.append(min(1.0, float(burden[sel].sum()) / b_total))
            rk_restart_means.append(
                float(np.mean(cov_draws)) if cov_draws else None)

        probs = [t["terminal_probs"] for t in restarts]
        vol_probs = [float(np.mean([p[c] for p in probs])) for c in (0, 1)]
        covs, rk_vol = [], []
        cov_check = []
        for t, rk_r in zip(restarts, rk_restart_means):
            burden = burdens[t["volume_id"]]
            b_total = float(burden.sum())
            if b_total > 0:
                sel_idx = [int(i) for i in t["selected_indices"]]
                cov = min(1.0, float(burden[sel_idx].sum()) / b_total) \
                    if sel_idx else 0.0
                covs.append(cov)
                if t.get("lesion_coverage") is not None:
                    cov_check.append(abs(cov - float(t["lesion_coverage"])))
            if rk_r is not None:
                rk_vol.append(rk_r)
        volumes.append({
            "volume_id": restarts[0]["volume_id"],
            "true_label": int(restarts[0]["true_label"]),
            "pred": int(np.argmax(vol_probs)),
            "n_selected_mean": float(np.mean([t["n_selected"] for t in restarts])),
            "n_unique_visited_mean": float(
                np.mean([t["n_unique_visited"] for t in restarts])),
            "inspection_ratio_mean": float(np.mean(
                [t["n_unique_visited"] / t["volume_depth"] for t in restarts])),
            "coverage_mean": float(np.mean(covs)) if covs else None,
            "random_k_coverage_mean": float(np.mean(rk_vol)) if rk_vol else None,
            "max_abs_coverage_vs_trace": max(cov_check) if cov_check else None,
        })

    n_vol = len(volumes)
    correct = [v["pred"] == v["true_label"] for v in volumes]
    n_correct = int(sum(correct))
    cls = {}
    for name, label in (("amd", 0), ("dme", 1)):
        cv = [v for v in volumes if v["true_label"] == label]
        cls[f"{name}_recall"] = (float(np.mean(
            [v["pred"] == v["true_label"] for v in cv])) if cv else None)
        cls[f"pred_{name}_count"] = int(sum(v["pred"] == label
                                            for v in volumes))

    n_restarts = len(traces)
    n_trunc = sum(t["termination_type"] == "truncated" for t in traces)
    n_stop = sum(t["termination_type"] == "stop" for t in traces)
    total_steps = sum(int(t["n_steps"]) for t in traces)
    total_invalid = sum(int(t["invalid_stop_count"]) for t in traces)

    cov_vals = [v["coverage_mean"] for v in volumes
                if v["coverage_mean"] is not None]
    rk_vals = [v["random_k_coverage_mean"] for v in volumes
               if v["random_k_coverage_mean"] is not None]
    mean_n_sel = float(np.mean([v["n_selected_mean"] for v in volumes]))
    coverage_mean = float(np.mean(cov_vals)) if cov_vals else None
    rk_bar = float(np.mean(rk_vals)) if rk_vals else None
    coverage_adv = (coverage_mean - rk_bar
                    if coverage_mean is not None and rk_bar is not None
                    else None)

    # Scripted-collapse components (B1 §11 R2; reject iff ALL THREE).
    p_k1 = float(np.mean([t["n_selected"] == 1 for t in traces]))
    pos_norm = [int(i) / int(t["volume_depth"]) for t in traces
                for i in t["selected_indices"]]
    pos_iqr = _iqr(pos_norm)
    per_class_nsel = {}
    for name, label in (("amd", 0), ("dme", 1)):
        vals = [v["n_selected_mean"] for v in volumes
                if v["true_label"] == label]
        per_class_nsel[name] = float(np.mean(vals)) if vals else None
    class_diff = (abs(per_class_nsel["amd"] - per_class_nsel["dme"])
                  if None not in per_class_nsel.values() else None)
    scripted_collapse = bool(
        p_k1 > R2_P_K1 and pos_iqr < R2_POS_IQR
        and class_diff is not None and class_diff < R2_CLASS_DIFF)

    n_sel_restart = [int(t["n_selected"]) for t in traces]
    metrics = {
        "accuracy": n_correct / n_vol,
        "n_correct": n_correct,
        "n_volumes": n_vol,
        **cls,
        "mean_n_unique_selected": mean_n_sel,
        "frac_k_ge_2_restarts": float(np.mean([k >= 2 for k in n_sel_restart])),
        "n_selected_restart_hist": {str(k): n_sel_restart.count(k)
                                    for k in sorted(set(n_sel_restart))},
        "mean_n_unique_visited": float(np.mean(
            [v["n_unique_visited_mean"] for v in volumes])),
        "inspection_ratio_mean": float(np.mean(
            [v["inspection_ratio_mean"] for v in volumes])),
        "truncation_rate": n_trunc / n_restarts,
        "stop_rate": n_stop / n_restarts,
        "invalid_stop_rate": total_invalid / total_steps,
        "coverage_mean": coverage_mean,
        "coverage_n_defined": len(cov_vals),
        "random_k_coverage_bar": rk_bar,
        "coverage_advantage": coverage_adv,
        "n_selected_per_max_steps": mean_n_sel / MAX_STEPS,
        "diagnostic_complete": n_vol == G0_N_VOLUMES,
        "scripted_collapse": scripted_collapse,
        "r2_components": {"p_n_selected_eq_1": p_k1,
                          "selected_pos_iqr": pos_iqr,
                          "per_class_n_selected_diff": class_diff},
        "max_abs_coverage_vs_trace": max(
            v["max_abs_coverage_vs_trace"] or 0.0 for v in volumes),
    }

    # ---- gates ----
    g0_checks = {
        "accuracy_ge_15_18": n_correct >= G0_ACC_MIN_NUM,
        "amd_recall_floor": (cls["amd_recall"] is not None
                             and cls["amd_recall"] >= RECALL_FLOOR),
        "dme_recall_floor": (cls["dme_recall"] is not None
                             and cls["dme_recall"] >= RECALL_FLOOR),
        "recall_gap": (cls["amd_recall"] is not None
                       and cls["dme_recall"] is not None
                       and abs(cls["amd_recall"] - cls["dme_recall"])
                       <= RECALL_GAP_MAX),
        "pred_count_min": (cls["pred_amd_count"] >= PRED_COUNT_MIN
                           and cls["pred_dme_count"] >= PRED_COUNT_MIN),
        "invalid_stop": metrics["invalid_stop_rate"] <= INVALID_STOP_MAX,
        "truncation": metrics["truncation_rate"] <= TRUNCATION_MAX,
        "diagnostic_complete": metrics["diagnostic_complete"],
        "no_scripted_collapse": not scripted_collapse,
    }
    g0_pass = all(g0_checks.values())
    g1_checks = {
        "a_mean_n_selected_gt_1": mean_n_sel > 1.0,
        "b_below_cap_occupancy": (metrics["n_selected_per_max_steps"]
                                  < G1B_CAP_OCCUPANCY),
        "c_coverage_above_random_k": (coverage_adv is not None
                                      and coverage_adv > 0.0),
    }
    gates = {
        "G0_pass": g0_pass,
        "G0_checks": g0_checks,
        "G0_failures": [k for k, ok in g0_checks.items() if not ok],
        "G1_pass": g0_pass and all(g1_checks.values()),
        "G1_checks": g1_checks,
        "G1_failures": [k for k, ok in g1_checks.items() if not ok],
    }
    return {"metrics": metrics, "gates": gates, "per_volume": volumes}


def main() -> None:
    repo = Path(__file__).resolve().parents[3]
    runs_dir = repo / "runs" / "v2_patient_clean"
    emb_dir = repo / "data" / "embeddings_v2"
    val_csv = repo / "data" / "splits" / "v2" / "val.csv"
    stop_econ_path = (repo / "results" / "v2_patient_clean" / "analysis"
                      / "v3_stop_economics_train.json")
    out_path = (repo / "results" / "v2_patient_clean" / "analysis"
                / "screening_gates.json")
    for p in (val_csv,):
        _refuse_test(p)

    out = {
        "provenance": {
            "script": str(Path(__file__).relative_to(repo)),
            "reads": [str(runs_dir.relative_to(repo)),
                      str(emb_dir.relative_to(repo)),
                      str(val_csv.relative_to(repo)),
                      str(stop_econ_path.relative_to(repo))],
            "test_access": "none (test.csv refused by name)",
            "constants": {"BASELINE_SEED": BASELINE_SEED,
                          "N_BASELINE_DRAWS": N_BASELINE_DRAWS,
                          "MAX_STEPS": MAX_STEPS,
                          "final_episode": FINAL_EPISODE,
                          "cadences": CADENCES},
            "gates_spec": "reports/v2_reward_design.md §3.3/§4; B1 L1 floors "
                          "carried as fractions (V2 val cohort is 11 AMD / 7 "
                          "DME, not the 12:6 anchor cohort)",
        },
        "configs": {},
    }

    for cfg in CONFIGS:
        run_dir = runs_dir / cfg / "seed0"
        # One BASELINE_SEED stream per config, replayed across cadences in
        # increasing-episode order (deterministic; A2-only conventions).
        rng = np.random.default_rng(BASELINE_SEED)
        burdens: dict[str, np.ndarray] = {}
        history = []
        hist_path = run_dir / "val_history.jsonl"
        if hist_path.exists():
            with open(hist_path, "r", encoding="utf-8") as f:
                history = [json.loads(line) for line in f if line.strip()]
        hist_acc = {h["episode"]: h["summary"]["diagnostic"]["accuracy"]
                    for h in history}
        cadence_rows = []
        for ep in CADENCES:
            traces = _load_traces(run_dir / f"val_traces_ep{ep:04d}.jsonl")
            for t in traces:
                if t["volume_id"] not in burdens:
                    burdens[t["volume_id"]] = _load_burden(
                        emb_dir, t["volume_id"])
            row = evaluate_cadence(traces, burdens, rng)
            row["episode"] = ep
            row["val_history_accuracy"] = hist_acc.get(ep)
            row["accuracy_matches_val_history"] = (
                hist_acc.get(ep) is None
                or abs(row["metrics"]["accuracy"] - hist_acc[ep]) < 1e-9)
            cadence_rows.append(row)
        out["configs"][cfg] = {
            "final": cadence_rows[-1],
            "cadence": [{k: r[k] for k in ("episode", "metrics", "gates",
                                           "val_history_accuracy",
                                           "accuracy_matches_val_history")}
                        for r in cadence_rows],
        }

    # ---- G2 lexicographic ranking among final-checkpoint G1-passers ----
    passers = [c for c in CONFIGS
               if out["configs"][c]["final"]["gates"]["G1_pass"]]
    rankable = [c for c in CONFIGS
                if out["configs"][c]["final"]["gates"]["G0_pass"]]
    ranking = sorted(
        rankable,
        key=lambda c: (
            -(out["configs"][c]["final"]["metrics"]["coverage_advantage"]
              or -np.inf),                       # (i) coverage margin desc
            -out["configs"][c]["final"]["metrics"]["accuracy"],  # (ii) acc desc
            out["configs"][c]["final"]["metrics"]["inspection_ratio_mean"],
            # (iii) inspection efficiency asc
            out["configs"][c]["final"]["metrics"]["mean_n_unique_selected"],
            # (iv) selection efficiency asc
        ))
    finalists = [c for c in ranking
                 if out["configs"][c]["final"]["gates"]["G1_pass"]][:3]

    # ---- amendment 4: gamma selection among G1-passers, ties -> 1.0 ----
    gamma_set = {"R7_gamma_099": 0.99, "R0_ref": 1.0, "R8_gamma_0995": 0.995}
    gamma_ranked = [c for c in ranking if c in gamma_set]
    gamma_sel = None
    if gamma_ranked:
        best = gamma_ranked[0]
        bm = out["configs"][best]["final"]["metrics"]
        tied = [c for c in gamma_ranked
                if (out["configs"][c]["final"]["metrics"]
                    ["coverage_advantage"] == bm["coverage_advantage"]
                    and out["configs"][c]["final"]["metrics"]["accuracy"]
                    == bm["accuracy"]
                    and out["configs"][c]["final"]["metrics"]
                    ["inspection_ratio_mean"] == bm["inspection_ratio_mean"]
                    and out["configs"][c]["final"]["metrics"]
                    ["mean_n_unique_selected"] == bm["mean_n_unique_selected"])]
        gamma_sel = {"config": "R0_ref" if "R0_ref" in tied else best,
                     "gamma": gamma_set["R0_ref" if "R0_ref" in tied else best],
                     "g2_order": gamma_ranked, "tie": len(tied) > 1,
                     "g1_passers_in_set": [c for c in gamma_set
                                           if c in passers]}
    else:
        gamma_sel = {"config": None, "gamma": None, "g2_order": [],
                     "g1_passers_in_set": [c for c in gamma_set
                                           if c in passers],
                     "note": "no gamma candidate passed G0"}

    # ---- amendment 6: P_trunc selection (smallest with trunc < 0.10) ----
    ptrunc_set = {"R5_ptrunc_low": 0.5, "R0_ref": 1.0, "R6_ptrunc_high": 2.0}
    ptrunc_passers = {c: p for c, p in ptrunc_set.items() if c in passers}
    under_010 = sorted(
        ((p, c) for c, p in ptrunc_passers.items()
         if out["configs"][c]["final"]["metrics"]["truncation_rate"] < 0.10))
    if under_010:
        ptrunc_sel = {"rule": "smallest P_trunc with truncation < 0.10",
                      "config": under_010[0][1], "p_trunc": under_010[0][0],
                      "fallback_used": False}
    elif ptrunc_passers:
        rates = sorted({out["configs"][c]["final"]["metrics"]
                        ["truncation_rate"] for c in ptrunc_passers})
        best_rate = rates[0]
        tied = [c for c in ptrunc_passers
                if out["configs"][c]["final"]["metrics"]["truncation_rate"]
                == best_rate]
        chosen = "R0_ref" if "R0_ref" in tied else sorted(
            tied, key=lambda c: ptrunc_set[c])[0]
        ptrunc_sel = {
            "rule": "fallback: P_trunc minimizing val truncation rate "
                    "subject to G1 passing; ties -> 1.0",
            "config": chosen, "p_trunc": ptrunc_set[chosen],
            "fallback_used": True,
            "note": "NO G1-passing config achieved truncation < 0.10",
            "truncation_rates": {c: out["configs"][c]["final"]["metrics"]
                                 ["truncation_rate"] for c in ptrunc_set},
        }
    else:
        ptrunc_sel = {"rule": "no rule applies", "config": None,
                      "p_trunc": None, "fallback_used": True,
                      "note": "no P_trunc candidate passed G1 — the "
                              "pre-registered rule has no applicable case",
                      "truncation_rates": {c: out["configs"][c]["final"]
                                           ["metrics"]["truncation_rate"]
                                           for c in ptrunc_set}}

    # ---- G3 analytic cross-check reference (qualitative) ----
    stop_econ = json.load(open(stop_econ_path, "r", encoding="utf-8"))
    g3_ref = {
        "source": str(stop_econ_path.relative_to(repo)),
        "tag": stop_econ["summary"]["tag"],
        "split_csv": stop_econ["summary"]["split_csv"],
        "coefficients": "V3 R0_ref only",
        "greedy_pooled_mean_argmax_k_v3":
            stop_econ["summary"]["greedy_pooled"]["mean_argmax_k_v3"],
        "greedy_evidence_mean_argmax_k_v3":
            stop_econ["summary"]["greedy_evidence"]["mean_argmax_k_v3"],
        "uniform_mean_argmax_k_v3":
            stop_econ["summary"]["uniform"]["mean_argmax_k_v3"],
        "uniform_frac_k1_optimal_v3":
            stop_econ["summary"]["uniform"]["frac_k1_optimal_v3"],
    }
    for cfg in CONFIGS:
        m = out["configs"][cfg]["final"]["metrics"]
        out["configs"][cfg]["final"]["gates"]["G3_note"] = (
            f"trained mean n_selected={m['mean_n_unique_selected']:.2f} vs "
            "analytic V3-R0_ref argmax-k on TRAIN: greedy_pooled=20 (cap), "
            "greedy_evidence=20 (cap), uniform mean=13.46 — analytic model "
            "is in the SELECT-spam regime; qualitative cross-check only, "
            "train-split reference (no val reference exists)")

    out["selection"] = {
        "g0_passers": [c for c in CONFIGS
                       if out["configs"][c]["final"]["gates"]["G0_pass"]],
        "g1_passers": passers,
        "g2_ranking": ranking,
        "finalists": finalists,
        "gamma_selection": gamma_sel,
        "p_trunc_selection": ptrunc_sel,
        "g3_reference": g3_ref,
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"wrote {out_path}")

    # Compact stdout screening table (final checkpoint).
    hdr = (f"{'config':<17}{'acc':>6}{'amd_r':>6}{'dme_r':>6}{'nsel':>6}"
           f"{'nvis':>6}{'IR':>7}{'trunc':>6}{'stop':>6}{'invS':>6}"
           f"{'cov':>7}{'randK':>7}{'adv':>7}  G0 G1")
    print(hdr)
    for cfg in CONFIGS:
        r = out["configs"][cfg]["final"]
        m, g = r["metrics"], r["gates"]
        print(f"{cfg:<17}{m['n_correct']}/18"
              f"{'—' if m['amd_recall'] is None else format(m['amd_recall'], '.2f'):>6}"
              f"{'—' if m['dme_recall'] is None else format(m['dme_recall'], '.2f'):>6}"
              f"{m['mean_n_unique_selected']:>6.2f}"
              f"{m['mean_n_unique_visited']:>6.1f}"
              f"{m['inspection_ratio_mean']:>7.3f}"
              f"{m['truncation_rate']:>6.2f}{m['stop_rate']:>6.2f}"
              f"{m['invalid_stop_rate']:>6.3f}"
              f"{'—' if m['coverage_mean'] is None else format(m['coverage_mean'], '.3f'):>7}"
              f"{'—' if m['random_k_coverage_bar'] is None else format(m['random_k_coverage_bar'], '.3f'):>7}"
              f"{'—' if m['coverage_advantage'] is None else format(m['coverage_advantage'], '+.3f'):>7}"
              f"  {'P' if g['G0_pass'] else 'F':>2} {'P' if g['G1_pass'] else 'F':>2}")
    print("\nG2 ranking:", " > ".join(ranking) if ranking else "(none)")
    print("finalists:", finalists)
    print("gamma:", gamma_sel)
    print("p_trunc:", ptrunc_sel)


if __name__ == "__main__":
    sys.exit(main())
