"""V2 amendment-round (step A) gate evaluation: R11 and R12, screening mode.

Sibling of screening_gates.py / full_budget_gates.py — same machinery, same
frozen constants, same Random-K stream discipline (one
np.random.default_rng(42) per config, volume -> restart -> draw across the
8 screening cadences in increasing-episode order; A3 draws consumed and
discarded).

  R11_lesion5_ptrunc2:        w_lesion 5.0 + trunc_pen 2.0, gamma 1.0
  R12_lesion5_ptrunc2_gamma099: same, gamma 0.99
  (screening mode: 2000 episodes, seed 0, val cadence 250)

Also computes the dense-probe DME-recall ceiling on val from
results/v2_patient_clean/saturation/ (slice-level and volume-level variants)
so each config's DME recall is reported against the ceiling explicitly.

Reads (read-only): runs/v2_patient_clean/{R11,R12}*/seed0/,
data/embeddings_v2 (burden only), data/splits/v2/val.csv,
results/v2_patient_clean/{analysis/screening_gates.json,
analysis/full_budget_gates.json, saturation/volume_summary.csv,
saturation/full_volume_per_volume.csv}. NEVER reads test.csv.

Output: results/v2_patient_clean/analysis/amendment_round_gates.json
"""

from __future__ import annotations

import csv
import json
import statistics as st
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import screening_gates as sg  # noqa: E402

AMEND_CONFIGS = ["R11_lesion5_ptrunc2", "R12_lesion5_ptrunc2_gamma099"]
CADENCES = sg.CADENCES            # 250..2000
FINAL_EPISODE = 2000


def dense_dme_ceiling(sat_dir: Path) -> dict:
    """Dense-probe (every-slice) DME reference levels on the 18-volume val
    cohort — the ceiling any selection policy's DME recall is bounded by in
    expectation (the probe sees everything and still misses DME)."""
    vs = [r for r in csv.DictReader(open(sat_dir / "volume_summary.csv"))
          if r["split"] == "val"]
    fv = [r for r in csv.DictReader(
        open(sat_dir / "full_volume_per_volume.csv")) if r["split"] == "val"]
    dme_vs = [r for r in vs if r["disease"] == "DME"]
    dme_fv = [r for r in fv if r["disease"] == "DME"]
    amd_fv = [r for r in fv if r["disease"] == "AMD"]
    return {
        "source": "results/v2_patient_clean/saturation/",
        "slice_level_dme_acc_macro": st.mean(
            float(r["frac_correct"]) for r in dme_vs),
        "volume_level_dme_recall_majority_vote": (
            sum(float(r["frac_correct"]) > 0.5 for r in dme_vs)
            / len(dme_vs)),
        "volume_level_dme_recall_dense_pooled": (
            sum(r["correct"] == "True" for r in dme_fv) / len(dme_fv)),
        "volume_level_amd_recall_dense_pooled": (
            sum(r["correct"] == "True" for r in amd_fv) / len(amd_fv)),
        "dense_val_acc_pooled": (
            sum(r["correct"] == "True" for r in fv) / len(fv)),
        "n_dme_val": len(dme_vs),
        "note": ("pre-registered G0 DME-recall floor is 0.50 (= 4/7); the "
                 "dense probe itself reaches only 1/7 (pooled), 3/7 "
                 "(majority vote), 0.445 (slice-level) on val DME — the "
                 "floor sits ABOVE the dense ceiling"),
    }


def main() -> None:
    repo = Path(__file__).resolve().parents[3]
    runs_dir = repo / "runs" / "v2_patient_clean"
    emb_dir = repo / "data" / "embeddings_v2"
    val_csv = repo / "data" / "splits" / "v2" / "val.csv"
    sg._refuse_test(val_csv)
    res_dir = repo / "results" / "v2_patient_clean" / "analysis"
    screening = json.load(open(res_dir / "screening_gates.json"))
    full = json.load(open(res_dir / "full_budget_gates.json"))
    ceiling = dense_dme_ceiling(
        repo / "results" / "v2_patient_clean" / "saturation")
    out_path = res_dir / "amendment_round_gates.json"

    out = {
        "provenance": {
            "script": str(Path(__file__).relative_to(repo)),
            "budget": {"episodes": 2000, "mode": "screening", "seed": 0,
                       "cadences": CADENCES},
            "test_access": "none (test.csv refused by name)",
            "gates_spec": "identical to screening_gates.py "
                          "(reports/v2_reward_design.md §3.3/§4)",
        },
        "dense_dme_ceiling": ceiling,
        "configs": {},
    }

    for cfg in AMEND_CONFIGS:
        run_dir = runs_dir / cfg / "seed0"
        rng = np.random.default_rng(sg.BASELINE_SEED)
        burdens: dict[str, np.ndarray] = {}
        hist_acc: dict[int, float] = {}
        with open(run_dir / "val_history.jsonl", "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    h = json.loads(line)
                    hist_acc[h["episode"]] = h["summary"]["diagnostic"][
                        "accuracy"]
        cadence_rows = []
        for ep in CADENCES:
            traces = sg._load_traces(run_dir / f"val_traces_ep{ep:04d}.jsonl")
            for t in traces:
                if t["volume_id"] not in burdens:
                    burdens[t["volume_id"]] = sg._load_burden(
                        emb_dir, t["volume_id"])
            row = sg.evaluate_cadence(traces, burdens, rng)
            row["episode"] = ep
            row["val_history_accuracy"] = hist_acc.get(ep)
            row["accuracy_matches_val_history"] = (
                hist_acc.get(ep) is None
                or abs(row["metrics"]["accuracy"] - hist_acc[ep]) < 1e-9)
            dme_r = row["metrics"]["dme_recall"]
            row["metrics"]["dme_recall_vs_dense_ceiling"] = {
                "dme_recall": dme_r,
                "dense_slice_level": ceiling["slice_level_dme_acc_macro"],
                "dense_majority_vote": ceiling[
                    "volume_level_dme_recall_majority_vote"],
                "dense_pooled": ceiling["volume_level_dme_recall_dense_pooled"],
                "gap_to_majority_ceiling": (
                    dme_r - ceiling["volume_level_dme_recall_majority_vote"]
                    if dme_r is not None else None),
                "above_dense_pooled_ceiling": (
                    dme_r > ceiling["volume_level_dme_recall_dense_pooled"]
                    if dme_r is not None else None),
            }
            cadence_rows.append(row)
        out["configs"][cfg] = {
            "final": cadence_rows[-1],
            "cadence": [{k: r[k] for k in ("episode", "metrics", "gates",
                                           "val_history_accuracy",
                                           "accuracy_matches_val_history")}
                        for r in cadence_rows],
        }

    # Head-to-head vs the full-budget frontrunners (ep5000) and screening
    # references (ep2000), on the comparison metric set.
    cmp_keys = ["n_correct", "amd_recall", "dme_recall",
                "mean_n_unique_selected", "truncation_rate", "stop_rate",
                "invalid_stop_rate", "coverage_advantage",
                "inspection_ratio_mean"]
    head_to_head = {}
    for cfg in AMEND_CONFIGS:
        head_to_head[cfg] = {k: out["configs"][cfg]["final"]["metrics"][k]
                             for k in cmp_keys}
    for cfg in ("R9_lesion_high", "R7_gamma_099", "R6_ptrunc_high"):
        head_to_head[f"{cfg}@5000"] = {
            k: full["configs"][cfg]["final"]["metrics"][k] for k in cmp_keys}
        head_to_head[f"{cfg}@2000"] = {
            k: screening["configs"][cfg]["final"]["metrics"][k]
            for k in cmp_keys}
    out["head_to_head"] = head_to_head

    # Amendment-4 gamma decision input: R11 (1.0) vs R12 (0.99), all else equal.
    r11 = out["configs"]["R11_lesion5_ptrunc2"]["final"]["metrics"]
    r12 = out["configs"]["R12_lesion5_ptrunc2_gamma099"]["final"]["metrics"]
    out["gamma_decision_input"] = {
        "pair": {"gamma_1.0": "R11_lesion5_ptrunc2",
                 "gamma_0.99": "R12_lesion5_ptrunc2_gamma099"},
        "g2_order_at_ep2000": sorted(
            AMEND_CONFIGS,
            key=lambda c: (
                -(out["configs"][c]["final"]["metrics"]["coverage_advantage"]
                  or -np.inf),
                -out["configs"][c]["final"]["metrics"]["accuracy"],
                out["configs"][c]["final"]["metrics"]["inspection_ratio_mean"],
                out["configs"][c]["final"]["metrics"]
                ["mean_n_unique_selected"])),
        "metrics": {g: {k: m[k] for k in cmp_keys} for g, m in
                    (("R11_gamma_1.0", r11), ("R12_gamma_0.99", r12))},
        "note": ("G2 lexicographic order (coverage margin, accuracy, "
                 "InspectionRatio, selection efficiency); amendment-4 "
                 "tie-break toward gamma=1.0 applies on exact ties"),
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"wrote {out_path}")

    for cfg in AMEND_CONFIGS:
        print(f"\n== {cfg}")
        for r in out["configs"][cfg]["cadence"]:
            m, g = r["metrics"], r["gates"]
            print(f"  ep{r['episode']:>4}: acc {m['n_correct']}/18 "
                  f"amd {m['amd_recall']:.2f} dme {m['dme_recall']:.2f} "
                  f"nsel {m['mean_n_unique_selected']:.2f} "
                  f"trunc {m['truncation_rate']:.2f} stop {m['stop_rate']:.2f} "
                  f"invS {m['invalid_stop_rate']:.3f} "
                  f"adv {m['coverage_advantage']:+.3f} "
                  f"G0 {'P' if g['G0_pass'] else 'F'} "
                  f"G1 {'P' if g['G1_pass'] else 'F'} {g['G0_failures']}")
    print("\ndense DME ceiling:", {k: round(v, 4) for k, v in ceiling.items()
                                 if isinstance(v, float)})


if __name__ == "__main__":
    sys.exit(main())
