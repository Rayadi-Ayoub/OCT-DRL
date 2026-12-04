"""V2 full-budget (5000-episode) gate evaluation for the three step-B configs.

Sibling of screening_gates.py — reuses its metric/gate machinery exactly
(same frozen constants, same Random-K stream discipline: one
np.random.default_rng(42) per config, consumed volume -> restart -> draw
across cadences in increasing-episode order; A3 draws consumed and
discarded).

Artifact-coexistence note (verified 2026-10-25, recorded in output):
the full-budget retrain wrote into the SAME run dirs as the screening runs.
run_config.json was overwritten (now episodes=5000, mode="full");
episode_logs.jsonl holds 5000 lines; val_history.jsonl was APPENDED
(8 screening entries ep250-2000 followed by 20 full-run entries
ep250-5000 — episode numbers 250..2000 appear twice; the last occurrence
per episode is the full run's); val_traces_ep0250..ep2000.jsonl were
REWRITTEN by the full runs (mtimes interleave with ep2250+) but reproduce
the screening ep2000 metrics bit-identically (same seed-0 deterministic
trajectory — verified against screening_gates.json). Collision is
therefore numerically harmless for ep<=2000 but the screening
run_config.json provenance is lost.

Reads (read-only): runs/v2_patient_clean/{R9_lesion_high,R7_gamma_099,
R6_ptrunc_high}/seed0/, data/embeddings_v2 (burden only),
data/splits/v2/val.csv, results/v2_patient_clean/analysis/
screening_gates.json (ep2000 comparison baseline). NEVER reads test.csv.

Output: results/v2_patient_clean/analysis/full_budget_gates.json
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import screening_gates as sg  # noqa: E402

FULL_CONFIGS = ["R9_lesion_high", "R7_gamma_099", "R6_ptrunc_high"]
FULL_CADENCES = list(range(250, 5001, 250))
FINAL_EPISODE = 5000
COMPARE_EPISODE = 2000

# Amendment-round candidates referenced in the recommendation.
GAMMA_SET = {"R7_gamma_099": 0.99, "R0_ref": 1.0, "R8_gamma_0995": 0.995}
PTRUNC_SET = {"R5_ptrunc_low": 0.5, "R0_ref": 1.0, "R6_ptrunc_high": 2.0}


def main() -> None:
    repo = Path(__file__).resolve().parents[3]
    runs_dir = repo / "runs" / "v2_patient_clean"
    emb_dir = repo / "data" / "embeddings_v2"
    val_csv = repo / "data" / "splits" / "v2" / "val.csv"
    sg._refuse_test(val_csv)
    screening_path = (repo / "results" / "v2_patient_clean" / "analysis"
                      / "screening_gates.json")
    out_path = (repo / "results" / "v2_patient_clean" / "analysis"
                / "full_budget_gates.json")
    screening = json.load(open(screening_path, "r", encoding="utf-8"))

    out = {
        "provenance": {
            "script": str(Path(__file__).relative_to(repo)),
            "budget": {"episodes": 5000, "final_episode": FINAL_EPISODE,
                       "cadences": FULL_CADENCES, "seed": 0, "val_seed": 0},
            "artifact_coexistence": (
                "full runs reused the screening run dirs; run_config.json "
                "overwritten (mode=full); val_history.jsonl appended "
                "(episodes 250-2000 duplicated; last occurrence = full run); "
                "val_traces_ep0250-ep2000 rewritten by the full runs but "
                "bit-identical in derived metrics to the screening artifacts "
                "(verified vs screening_gates.json: acc/trunc/nsel match "
                "exactly for all three configs)"),
            "test_access": "none (test.csv refused by name)",
            "gates_spec": "identical to screening_gates.py "
                          "(reports/v2_reward_design.md §3.3/§4)",
        },
        "configs": {},
    }

    for cfg in FULL_CONFIGS:
        run_dir = runs_dir / cfg / "seed0"
        rng = np.random.default_rng(sg.BASELINE_SEED)
        burdens: dict[str, np.ndarray] = {}
        # val_history: appended file — last occurrence per episode wins.
        hist_acc: dict[int, float] = {}
        with open(run_dir / "val_history.jsonl", "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    h = json.loads(line)
                    hist_acc[h["episode"]] = h["summary"]["diagnostic"][
                        "accuracy"]
        cadence_rows = []
        for ep in FULL_CADENCES:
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
            cadence_rows.append(row)

        scr_final = screening["configs"][cfg]["final"]["metrics"]
        full_final = cadence_rows[-1]["metrics"]
        compare_keys = ["n_correct", "mean_n_unique_selected",
                        "truncation_rate", "stop_rate", "invalid_stop_rate",
                        "coverage_advantage", "inspection_ratio_mean"]
        out["configs"][cfg] = {
            "final": cadence_rows[-1],
            "cadence": [{k: r[k] for k in ("episode", "metrics", "gates",
                                           "val_history_accuracy",
                                           "accuracy_matches_val_history")}
                        for r in cadence_rows],
            "ep2000_vs_ep5000": {
                k: {"ep2000_screening": scr_final[k],
                    "ep5000_full": full_final[k],
                    "delta": (full_final[k] - scr_final[k]
                              if scr_final[k] is not None
                              and full_final[k] is not None else None)}
                for k in compare_keys},
        }

    passers = [c for c in FULL_CONFIGS
               if out["configs"][c]["final"]["gates"]["G1_pass"]]
    g0_passers = [c for c in FULL_CONFIGS
                  if out["configs"][c]["final"]["gates"]["G0_pass"]]
    ranking = sorted(
        g0_passers,
        key=lambda c: (
            -(out["configs"][c]["final"]["metrics"]["coverage_advantage"]
              or -np.inf),
            -out["configs"][c]["final"]["metrics"]["accuracy"],
            out["configs"][c]["final"]["metrics"]["inspection_ratio_mean"],
            out["configs"][c]["final"]["metrics"]["mean_n_unique_selected"]))

    # Gate-based selections only have applicable cases among G1-passers of
    # THIS full-budget cohort (R7 is the only gamma candidate present, R6 the
    # only non-reference P_trunc candidate; R0_ref was not retrained).
    gamma_state = {
        "candidates_present": {c: GAMMA_SET[c] for c in FULL_CONFIGS
                               if c in GAMMA_SET},
        "g1_passers_present": [c for c in passers if c in GAMMA_SET],
        "rule": "among G1-passers by G2 ranking, ties -> gamma=1.0 "
                "(amendment 4); R0_ref/R8 not retrained at full budget",
    }
    ptrunc_state = {
        "candidates_present": {c: PTRUNC_SET[c] for c in FULL_CONFIGS
                               if c in PTRUNC_SET},
        "rule": "smallest P_trunc with val truncation < 0.10 among "
                "G1-passers; fallback minimizes truncation subject to G1, "
                "ties -> 1.0 (§4); R0_ref/R5 not retrained at full budget",
        "truncation_rates": {c: out["configs"][c]["final"]["metrics"]
                             ["truncation_rate"] for c in FULL_CONFIGS},
    }
    if ptrunc_state["candidates_present"]:
        under = sorted((p, c) for c, p in
                       ptrunc_state["candidates_present"].items()
                       if c in passers
                       and out["configs"][c]["final"]["metrics"]
                       ["truncation_rate"] < 0.10)
        ptrunc_state["selection"] = (
            {"config": under[0][1], "p_trunc": under[0][0],
             "fallback_used": False} if under else
            {"config": None, "note": "no G1-passing candidate achieved "
             "truncation < 0.10; fallback inapplicable unless a candidate "
             "passes G1"})

    out["selection"] = {
        "g0_passers": g0_passers,
        "g1_passers": passers,
        "g2_ranking": ranking,
        "gamma": gamma_state,
        "p_trunc": ptrunc_state,
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"wrote {out_path}")

    print(f"{'config':<15}{'acc':>6}{'amd_r':>6}{'dme_r':>6}{'nsel':>6}"
          f"{'IR':>7}{'trunc':>6}{'stop':>6}{'invS':>6}{'cov':>7}"
          f"{'randK':>7}{'adv':>7}  G0 G1   (ep5000)")
    for cfg in FULL_CONFIGS:
        r = out["configs"][cfg]["final"]
        m, g = r["metrics"], r["gates"]
        print(f"{cfg:<15}{m['n_correct']}/18"
              f"{m['amd_recall']:>6.2f}{m['dme_recall']:>6.2f}"
              f"{m['mean_n_unique_selected']:>6.2f}"
              f"{m['inspection_ratio_mean']:>7.3f}"
              f"{m['truncation_rate']:>6.2f}{m['stop_rate']:>6.2f}"
              f"{m['invalid_stop_rate']:>6.3f}"
              f"{m['coverage_mean']:>7.3f}{m['random_k_coverage_bar']:>7.3f}"
              f"{m['coverage_advantage']:>+7.3f}"
              f"  {'P' if g['G0_pass'] else 'F':>2} "
              f"{'P' if g['G1_pass'] else 'F':>2}  {g['G0_failures']}")
    print("\nep2000 -> ep5000:")
    for cfg in FULL_CONFIGS:
        cmp_ = out["configs"][cfg]["ep2000_vs_ep5000"]
        print(f"  {cfg}: " + ", ".join(
            f"{k} {cmp_[k]['ep2000_screening']} -> "
            f"{round(cmp_[k]['ep5000_full'], 4)}"
            for k in compare_keys))
    print("\nG0 passers:", g0_passers, "| G1 passers:", passers)


if __name__ == "__main__":
    sys.exit(main())
