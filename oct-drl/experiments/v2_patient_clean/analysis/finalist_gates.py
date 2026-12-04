"""V2 finalist-stage gate evaluation under the AMENDED (§8) gates.

Configs x seeds:
  R12_lesion5_ptrunc2_gamma099, R11_lesion5_ptrunc2, R6_ptrunc_high
  x seeds {0, 1, 2}, 5000 episodes, val cadence 250 -> 20 cadences.

Amended G0 (reports/v2_reward_design.md §8, owner-ratified): accuracy
>= 11/18 (dense pooled ceiling - 1), DME recall >= 3/7 (dense
majority-vote ceiling), recall gap <= 0.50, truncation <= 0.50,
invalid-STOP <= 0.05; unchanged components: AMD recall >= 0.50,
predicted-class count >= 2 per class, diagnostic_complete, no scripted
collapse. G1 unchanged in form (operates on amended G0): mean
n_unique_selected > 1, cap occupancy < 0.5, coverage > Random-K bar.
G2 lexicographic order unchanged. Seed-stability: an outcome present in
< 2 of 3 seeds is reported unstable, not selected (Level-6 pattern).
gamma decision (amendment 4 + §8): R11 (1.0) vs R12 (0.99) per-seed G2
order, >= 2/3 seeds required, tie/unstable -> gamma = 1.0.

Metrics and Random-K reference identical to screening_gates.py (one
np.random.default_rng(42) stream per config x seed, consumed across
cadences in increasing-episode order; A3 draws consumed and discarded).

Modes:
  (default)  REAL: requires all 9 config x seed dirs with val traces up
             to ep5000; writes results/v2_patient_clean/analysis/
             finalist_gates.json.
  --smoke    PRELIMINARY smoke: evaluates whatever cadences exist in the
             CURRENT dirs (R11/R12 screening seed0 = ep2000 final,
             R6 seed0 full = ep5000 final; seed1/seed2 absent -> reported
             missing), tags every verdict "PRELIMINARY smoke", writes
             finalist_gates_SMOKE_PRELIMINARY.json instead.

Read-only on runs/ and data/. NEVER reads test.csv.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import screening_gates as sg  # noqa: E402

FINALISTS = ["R12_lesion5_ptrunc2_gamma099", "R11_lesion5_ptrunc2",
             "R6_ptrunc_high"]
SEEDS = [0, 1, 2]
FULL_CADENCES = list(range(250, 5001, 250))
FINAL_EPISODE = 5000
GAMMA_PAIR = {"R11_lesion5_ptrunc2": 1.0, "R12_lesion5_ptrunc2_gamma099": 0.99}

# Amended G0 thresholds (§8).
ACC_MIN_NUM = 11                 # >= 11/18 (dense pooled ceiling - 1)
DME_RECALL_FLOOR = 3 / 7         # dense majority-vote ceiling
KEY_METRICS = ["n_correct", "amd_recall", "dme_recall",
               "mean_n_unique_selected", "mean_n_unique_visited",
               "inspection_ratio_mean", "truncation_rate", "stop_rate",
               "invalid_stop_rate", "coverage_mean",
               "random_k_coverage_bar", "coverage_advantage"]


def amended_gates(metrics: dict) -> dict:
    """§8-amended G0 + unchanged-form G1, computed from a metrics dict."""
    g0_checks = {
        "accuracy_ge_11_18": metrics["n_correct"] >= ACC_MIN_NUM,
        "amd_recall_floor": (metrics["amd_recall"] is not None
                             and metrics["amd_recall"] >= sg.RECALL_FLOOR),
        "dme_recall_floor_amended": (metrics["dme_recall"] is not None
                                     and metrics["dme_recall"]
                                     >= DME_RECALL_FLOOR - 1e-12),
        "recall_gap": (metrics["amd_recall"] is not None
                       and metrics["dme_recall"] is not None
                       and abs(metrics["amd_recall"] - metrics["dme_recall"])
                       <= sg.RECALL_GAP_MAX),
        "pred_count_min": (metrics["pred_amd_count"] >= sg.PRED_COUNT_MIN
                           and metrics["pred_dme_count"] >= sg.PRED_COUNT_MIN),
        "invalid_stop": (metrics["invalid_stop_rate"]
                         <= sg.INVALID_STOP_MAX),
        "truncation": metrics["truncation_rate"] <= sg.TRUNCATION_MAX,
        "diagnostic_complete": metrics["diagnostic_complete"],
        "no_scripted_collapse": not metrics["scripted_collapse"],
    }
    g0_pass = all(g0_checks.values())
    g1_checks = {
        "a_mean_n_selected_gt_1": metrics["mean_n_unique_selected"] > 1.0,
        "b_below_cap_occupancy": (metrics["n_selected_per_max_steps"]
                                  < sg.G1B_CAP_OCCUPANCY),
        "c_coverage_above_random_k": (
            metrics["coverage_advantage"] is not None
            and metrics["coverage_advantage"] > 0.0),
    }
    return {
        "G0_pass_amended": g0_pass,
        "G0_checks_amended": g0_checks,
        "G0_failures_amended": [k for k, ok in g0_checks.items() if not ok],
        "G1_pass_amended": g0_pass and all(g1_checks.values()),
        "G1_checks": g1_checks,
        "G1_failures": [k for k, ok in g1_checks.items() if not ok],
    }


def g2_key(metrics: dict) -> tuple:
    return (-(metrics["coverage_advantage"] or -np.inf),
            -metrics["accuracy"],
            metrics["inspection_ratio_mean"],
            metrics["mean_n_unique_selected"])


def evaluate_seed(run_dir: Path, emb_dir: Path, cadences: list[int],
                  ) -> tuple[list[dict], list[int]]:
    """All available cadences for one config x seed. Returns (rows,
    missing_cadences). One Random-K stream per config x seed."""
    rng = np.random.default_rng(sg.BASELINE_SEED)
    burdens: dict[str, np.ndarray] = {}
    hist_acc: dict[int, float] = {}
    hist_path = run_dir / "val_history.jsonl"
    if hist_path.exists():
        with open(hist_path, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    h = json.loads(line)
                    hist_acc[h["episode"]] = h["summary"]["diagnostic"][
                        "accuracy"]
    rows, missing = [], []
    for ep in cadences:
        tp = run_dir / f"val_traces_ep{ep:04d}.jsonl"
        if not tp.exists():
            missing.append(ep)
            continue
        traces = sg._load_traces(tp)
        for t in traces:
            if t["volume_id"] not in burdens:
                burdens[t["volume_id"]] = sg._load_burden(emb_dir,
                                                          t["volume_id"])
        row = sg.evaluate_cadence(traces, burdens, rng)
        row["gates"] = amended_gates(row["metrics"])  # AMENDED gates
        row["episode"] = ep
        row["val_history_accuracy"] = hist_acc.get(ep)
        row["accuracy_matches_val_history"] = (
            hist_acc.get(ep) is None
            or abs(row["metrics"]["accuracy"] - hist_acc[ep]) < 1e-9)
        rows.append(row)
    return rows, missing


def main() -> None:
    smoke = "--smoke" in sys.argv
    repo = Path(__file__).resolve().parents[3]
    runs_dir = repo / "runs" / "v2_patient_clean"
    emb_dir = repo / "data" / "embeddings_v2"
    sg._refuse_test(repo / "data" / "splits" / "v2" / "val.csv")
    res_dir = repo / "results" / "v2_patient_clean" / "analysis"
    out_path = res_dir / ("finalist_gates_SMOKE_PRELIMINARY.json" if smoke
                          else "finalist_gates.json")

    out = {
        "provenance": {
            "script": str(Path(__file__).relative_to(repo)),
            "mode": ("PRELIMINARY smoke — partial artifacts (R11/R12 seed0 "
                     "screening ep2000; R6 seed0 full ep5000; seed1/2 "
                     "missing); NOT a finalist result"
                     if smoke else "REAL finalist evaluation"),
            "gates": "AMENDED §8 (accuracy >= 11/18, DME recall >= 3/7, "
                     "gap <= 0.50, trunc <= 0.50, invS <= 0.05; AMD floor, "
                     "pred counts, diagnostic_complete, scripted-collapse "
                     "unchanged)",
            "final_episode": FINAL_EPISODE, "seeds": SEEDS,
            "test_access": "none (test.csv refused by name)",
        },
        "missing": {},
        "configs": {},
    }

    for cfg in FINALISTS:
        per_seed = {}
        for seed in SEEDS:
            run_dir = runs_dir / cfg / f"seed{seed}"
            if not run_dir.exists():
                out["missing"][f"{cfg}/seed{seed}"] = "run dir absent"
                continue
            cadences = FULL_CADENCES
            rows, missing = evaluate_seed(run_dir, emb_dir, cadences)
            if FINAL_EPISODE in [r["episode"] for r in rows]:
                final = next(r for r in rows
                             if r["episode"] == FINAL_EPISODE)
            else:
                final = rows[-1] if rows else None
                out["missing"][f"{cfg}/seed{seed}"] = (
                    f"final ep{FINAL_EPISODE} absent; latest "
                    f"ep{final['episode'] if final else '—'} used"
                    + ("" if smoke else " — REAL mode requires ep5000"))
                if not smoke:
                    raise SystemExit(
                        f"REAL mode: {cfg}/seed{seed} missing final "
                        f"ep{FINAL_EPISODE} traces; aborting (use --smoke "
                        "for partial artifacts).")
            per_seed[str(seed)] = {
                "final": final,
                "cadence": [{k: r[k] for k in ("episode", "metrics", "gates",
                                               "val_history_accuracy",
                                               "accuracy_matches_val_history")
                             } for r in rows],
                "missing_cadences": missing,
            }
        out["configs"][cfg] = {"per_seed": per_seed}

    # ---- cross-seed aggregation (configs with >= 1 seed evaluated) ----
    for cfg in FINALISTS:
        per_seed = out["configs"][cfg]["per_seed"]
        finals = {int(s): ps["final"] for s, ps in per_seed.items()
                  if ps["final"] is not None}
        if not finals:
            continue
        agg = {}
        for k in KEY_METRICS:
            vals = [f["metrics"][k] for f in finals.values()
                    if f["metrics"][k] is not None]
            agg[k] = {"mean": float(np.mean(vals)),
                      "std": float(np.std(vals, ddof=1)) if len(vals) > 1
                      else 0.0,
                      "per_seed": {str(s): f["metrics"][k]
                                   for s, f in finals.items()}}
        g0_by_seed = {str(s): f["gates"]["G0_pass_amended"]
                      for s, f in finals.items()}
        g1_by_seed = {str(s): f["gates"]["G1_pass_amended"]
                      for s, f in finals.items()}
        n_seeds = len(finals)
        out["configs"][cfg]["cross_seed"] = {
            "n_seeds_evaluated": n_seeds,
            "metrics": agg,
            "G0_pass_by_seed": g0_by_seed,
            "G1_pass_by_seed": g1_by_seed,
            "G0_stable_pass": (sum(g0_by_seed.values()) >= 2
                               and n_seeds == 3),
            "G1_stable_pass": (sum(g1_by_seed.values()) >= 2
                               and n_seeds == 3),
            "stability_note": (">=2/3 seed rule over evaluated seeds"
                               if n_seeds == 3 else
                               f"ONLY {n_seeds}/3 seeds evaluated — "
                               "stability undecidable (PRELIMINARY)"),
        }

    # ---- gamma decision (amendment 4 + §8): R11 vs R12, seed-paired ----
    pair_results = {}
    for seed in SEEDS:
        s = str(seed)
        try:
            m11 = out["configs"]["R11_lesion5_ptrunc2"]["per_seed"][s][
                "final"]["metrics"]
            m12 = out["configs"]["R12_lesion5_ptrunc2_gamma099"]["per_seed"][
                s]["final"]["metrics"]
        except (KeyError, TypeError):
            pair_results[s] = {"winner": None, "note": "seed missing"}
            continue
        winner = ("R11_lesion5_ptrunc2" if g2_key(m11) <= g2_key(m12)
                  else "R12_lesion5_ptrunc2_gamma099")
        pair_results[s] = {
            "winner": winner, "gamma": GAMMA_PAIR[winner],
            "exact_tie": g2_key(m11) == g2_key(m12),
            "R11_g2_key": g2_key(m11), "R12_g2_key": g2_key(m12)}
    wins = [p["winner"] for p in pair_results.values()
            if p.get("winner")]
    decided = (len(wins) == 3
               and max(wins.count(w) for w in set(wins)) >= 2)
    if decided:
        winner = max(set(wins), key=wins.count)
        gamma_sel = {"selected_config": winner, "gamma": GAMMA_PAIR[winner],
                     "per_seed": pair_results, "stable": True}
    else:
        gamma_sel = {"selected_config": "R11_lesion5_ptrunc2", "gamma": 1.0,
                     "per_seed": pair_results, "stable": False,
                     "note": ("<2/3 seed agreement or seeds missing — "
                              "unstable; tie-break to gamma=1.0 per §8"
                              + (" (PRELIMINARY smoke: seeds incomplete)"
                                 if smoke else ""))}
    out["gamma_selection"] = gamma_sel

    # ---- DQN-family-ready summary ----
    out["dqn_family_summary"] = {
        "note": ("All three finalists are dueling + double DQN "
                 "(run_config agent.double=true, agent.dueling=true); the "
                 "variant ablation (Exp-V2-A) runs only after the reward "
                 "configuration is fixed by this stage. Reward-relevant "
                 "coefficients per finalist:"),
        "configs": {
            "R12_lesion5_ptrunc2_gamma099": {"w_lesion": 5.0,
                                             "trunc_pen": 2.0,
                                             "gamma": 0.99},
            "R11_lesion5_ptrunc2": {"w_lesion": 5.0, "trunc_pen": 2.0,
                                    "gamma": 1.0},
            "R6_ptrunc_high": {"w_lesion": 2.0, "trunc_pen": 2.0,
                               "gamma": 1.0}},
        "fixed_across_finalists": {"w_clinical": 1.0, "w_term_q": 1.0,
                                   "beta": 0.05, "kappa": 0.03,
                                   "step_cost": 0.01, "revisit_pen": 0.05,
                                   "invalid_pen": 0.05, "max_steps": 64},
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"wrote {out_path}")

    # stdout summary
    print(f"\n{'config':<32}{'seed':>5}{'acc':>6}{'dme_r':>6}{'trunc':>6}"
          f"{'stop':>6}{'invS':>6}{'adv':>7}  G0* G1*   (*amended §8)")
    for cfg in FINALISTS:
        for s, ps in sorted(out["configs"][cfg]["per_seed"].items()):
            f = ps["final"]
            if f is None:
                print(f"{cfg:<32}{s:>5}  (no traces)")
                continue
            m, g = f["metrics"], f["gates"]
            print(f"{cfg:<32}{s:>5}{m['n_correct']:>4}/18"
                  f"{m['dme_recall']:>6.2f}{m['truncation_rate']:>6.2f}"
                  f"{m['stop_rate']:>6.2f}{m['invalid_stop_rate']:>6.3f}"
                  f"{m['coverage_advantage']:>+7.3f}"
                  f"  {'P' if g['G0_pass_amended'] else 'F':>3}"
                  f" {'P' if g['G1_pass_amended'] else 'F':>3}"
                  f"  ep{f['episode']}"
                  f"{'' if g['G0_pass_amended'] else ' ' + str(g['G0_failures_amended'])}")
    print("\nmissing:", out["missing"] or "none")
    print("gamma selection:", gamma_sel["selected_config"],
          "gamma =", gamma_sel["gamma"], "| stable:", gamma_sel["stable"])


if __name__ == "__main__":
    sys.exit(main())
