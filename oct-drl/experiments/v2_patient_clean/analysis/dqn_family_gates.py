"""Phase I — DQN-family variant ablation gate evaluation (validation only).

Variants (all at the frozen R12 reward coefficients, gamma=0.99, 5000 eps,
seeds {0,1,2}):
  v_dqn     (double=false, dueling=false)
  v_ddqn    (double=true,  dueling=false)
  v_dueling (double=false, dueling=true)
  R12_lesion5_ptrunc2_gamma099  (double=true, dueling=true — the incumbent,
                                 evaluated with identical machinery and
                                 cross-checked against finalist_gates.json)

Amended §8 G0 / unchanged-form G1 / G2 lexicographic order, identical metric
and Random-K conventions to screening_gates.py / finalist_gates.py (one
np.random.default_rng(42) per variant x seed across cadences ep250..ep5000).

Interpretation frame (reports/v2_lit_scout_a_splitting_selection_dqn.md
§B6): Double fixes maximization overestimation bias (van Hasselt 2010;
van Hasselt, Guez & Silver AAAI 2016 — especially relevant to STOP-value
inflation); Dueling helps when many actions have similar value (Wang et
al. ICML 2016 — the 512-position navigation space); Henderson et al. seed
variance: n=3 seeds supports paired effect-size reporting only, never
significance claims.

Reads (read-only): runs/v2_patient_clean/{v_*,R12*}/seed{0,1,2}/,
data/embeddings_v2 (burden only), data/splits/v2/val.csv,
results/v2_patient_clean/analysis/finalist_gates.json (incumbent
cross-check only). NEVER reads test.csv.

Output: results/v2_patient_clean/analysis/dqn_family_gates.json
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import finalist_gates as fg  # noqa: E402  (imports screening_gates as sg)

VARIANTS = {  # evaluation order (fixed)
    "v_dqn": {"double": False, "dueling": False},
    "v_ddqn": {"double": True, "dueling": False},
    "v_dueling": {"double": False, "dueling": True},
    "R12_lesion5_ptrunc2_gamma099": {"double": True, "dueling": True},
}
INCUMBENT = "R12_lesion5_ptrunc2_gamma099"
SEEDS = [0, 1, 2]
LABEL = {"v_dqn": "DQN", "v_ddqn": "DDQN", "v_dueling": "Dueling",
         INCUMBENT: "Dueling+Double (incumbent)"}


def main() -> None:
    repo = Path(__file__).resolve().parents[3]
    runs_dir = repo / "runs" / "v2_patient_clean"
    emb_dir = repo / "data" / "embeddings_v2"
    fg.sg._refuse_test(repo / "data" / "splits" / "v2" / "val.csv")
    res_dir = repo / "results" / "v2_patient_clean" / "analysis"
    out_path = res_dir / "dqn_family_gates.json"
    finalist = json.load(open(res_dir / "finalist_gates.json"))

    out = {
        "provenance": {
            "script": str(Path(__file__).relative_to(repo)),
            "phase": "I — DQN-family ablation at frozen R12 coefficients "
                     "(w_lesion 5.0, trunc_pen 2.0, gamma 0.99)",
            "gates": "AMENDED §8 (identical to finalist_gates.py)",
            "final_episode": fg.FINAL_EPISODE, "seeds": SEEDS,
            "test_access": "none (test.csv refused by name)",
        },
        "variants": {},
    }

    for var in VARIANTS:
        per_seed = {}
        for seed in SEEDS:
            run_dir = runs_dir / var / f"seed{seed}"
            if not run_dir.exists():
                raise SystemExit(f"missing {var}/seed{seed}")
            rows, missing = fg.evaluate_seed(run_dir, emb_dir,
                                             fg.FULL_CADENCES)
            finals = [r for r in rows
                      if r["episode"] == fg.FINAL_EPISODE]
            if not finals or missing:
                raise SystemExit(
                    f"{var}/seed{seed}: incomplete cadences "
                    f"(missing {missing})")
            per_seed[str(seed)] = {
                "final": finals[0],
                "cadence": [{k: r[k] for k in ("episode", "metrics", "gates",
                                               "val_history_accuracy",
                                               "accuracy_matches_val_history")
                             } for r in rows],
            }
        finals_by_seed = {int(s): ps["final"] for s, ps in per_seed.items()}
        agg = {}
        for k in fg.KEY_METRICS:
            vals = [f["metrics"][k] for f in finals_by_seed.values()
                    if f["metrics"][k] is not None]
            agg[k] = {"mean": float(np.mean(vals)),
                      "std": float(np.std(vals, ddof=1)),
                      "per_seed": {str(s): f["metrics"][k]
                                   for s, f in finals_by_seed.items()}}
        g0_by_seed = {str(s): f["gates"]["G0_pass_amended"]
                      for s, f in finals_by_seed.items()}
        g1_by_seed = {str(s): f["gates"]["G1_pass_amended"]
                      for s, f in finals_by_seed.items()}
        out["variants"][var] = {
            "architecture": VARIANTS[var],
            "per_seed": per_seed,
            "cross_seed": {
                "metrics": agg,
                "G0_pass_by_seed": g0_by_seed,
                "G1_pass_by_seed": g1_by_seed,
                "n_seeds_G0_pass": sum(g0_by_seed.values()),
                "n_seeds_G1_pass": sum(g1_by_seed.values()),
                "G0_stable_pass": sum(g0_by_seed.values()) >= 2,
                "G1_stable_pass": sum(g1_by_seed.values()) >= 2,
            },
        }

    # Incumbent cross-check against finalist_gates.json.
    inc_finalist = finalist["configs"][INCUMBENT]["per_seed"]
    crosscheck = {}
    for s in ("0", "1", "2"):
        a = out["variants"][INCUMBENT]["per_seed"][s]["final"]["metrics"]
        b = inc_finalist[s]["final"]["metrics"]
        crosscheck[s] = all(
            abs(a[k] - b[k]) < 1e-9 if isinstance(a[k], float)
            else a[k] == b[k]
            for k in ("n_correct", "truncation_rate", "coverage_advantage",
                      "mean_n_unique_selected"))
    out["incumbent_vs_finalist_gates_crosscheck"] = crosscheck

    # ---- G2 ranking: cross-seed mean order + per-seed paired order ----
    mean_order = sorted(
        VARIANTS, key=lambda v: fg.g2_key(
            {"coverage_advantage": out["variants"][v]["cross_seed"]
             ["metrics"]["coverage_advantage"]["mean"],
             "accuracy": out["variants"][v]["cross_seed"]
             ["metrics"]["n_correct"]["mean"] / 18,
             "inspection_ratio_mean": out["variants"][v]["cross_seed"]
             ["metrics"]["inspection_ratio_mean"]["mean"],
             "mean_n_unique_selected": out["variants"][v]["cross_seed"]
             ["metrics"]["mean_n_unique_selected"]["mean"]}))
    per_seed_order = {}
    for seed in SEEDS:
        per_seed_order[str(seed)] = sorted(
            VARIANTS,
            key=lambda v: fg.g2_key(
                out["variants"][v]["per_seed"][str(seed)]["final"]
                ["metrics"]))

    # Paired effect sizes vs incumbent (same-seed differences; n=3, no
    # significance claims — Henderson et al. seed-variance warning).
    effects = {}
    for var in VARIANTS:
        if var == INCUMBENT:
            continue
        e = {}
        for k in ("n_correct", "coverage_advantage", "truncation_rate",
                  "stop_rate", "invalid_stop_rate"):
            diffs = [out["variants"][var]["per_seed"][str(s)]["final"]
                     ["metrics"][k]
                     - out["variants"][INCUMBENT]["per_seed"][str(s)][
                         "final"]["metrics"][k]
                     for s in SEEDS]
            e[f"delta_{k}_vs_incumbent"] = {
                "mean": float(np.mean(diffs)),
                "std": float(np.std(diffs, ddof=1)),
                "per_seed": diffs}
        effects[var] = e

    # ---- architecture selection ----
    # Gate-stage first: variants with stable (>=2/3) amended G1 pass rank
    # ahead; within/beyond that, the cross-seed-mean G2 order decides;
    # Henderson caveat: a non-incumbent winner must win >=2/3 seeds on the
    # paired G2 order to displace the incumbent.
    inc_wins = sum(per_seed_order[s][0] == INCUMBENT for s in map(str, SEEDS))
    top = mean_order[0]
    selection = {
        "g2_mean_order": mean_order,
        "g2_per_seed_order": per_seed_order,
        "incumbent_top_seed_count": inc_wins,
        "paired_effects_vs_incumbent": effects,
        "selected_variant": top,
        "selected_architecture": VARIANTS[top],
        "representative_model_set": [f"{top}/seed{s}" for s in SEEDS],
        "selection_note": (
            "representative set = ALL 3 seeds of the selected variant "
            "(never a 'best seed'); per-seed checkpoints frozen separately"),
    }
    if top != INCUMBENT and inc_wins >= 2:
        selection["selected_variant"] = INCUMBENT
        selection["selected_architecture"] = VARIANTS[INCUMBENT]
        selection["representative_model_set"] = [
            f"{INCUMBENT}/seed{s}" for s in SEEDS]
        selection["selection_note"] += (
            " | mean order displaced the incumbent but the incumbent wins "
            ">=2/3 seed-paired G2 orders — incumbent retained under the "
            "Henderson seed-variance rule")
    out["selection"] = selection

    out["literature_frame"] = {
        "source": "reports/v2_lit_scout_a_splitting_selection_dqn.md §B6",
        "expected": ("Double mitigates STOP-value overestimation "
                     "(van Hasselt AAAI 2016); Dueling suits the "
                     "many-similar-action navigation space (Wang ICML "
                     "2016); Rainbow (Hessel AAAI 2018) shows the pair "
                     "combines largely additively; Henderson et al.: n=3 "
                     "seeds -> paired effect sizes only, no significance "
                     "claims"),
    }

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"wrote {out_path}")

    # stdout summary
    print(f"\n{'variant':<32}{'arch':>16}{'seed':>5}{'acc':>6}{'amd':>5}"
          f"{'dme':>5}{'nsel':>6}{'trunc':>6}{'stop':>6}{'invS':>6}"
          f"{'adv':>7}  G0* G1*")
    for var in VARIANTS:
        arch = f"{'D' if VARIANTS[var]['double'] else '-'}{'D' if VARIANTS[var]['dueling'] else '-'}"
        for s in SEEDS:
            f_ = out["variants"][var]["per_seed"][str(s)]["final"]
            m, g = f_["metrics"], f_["gates"]
            print(f"{var if s == 0 else '':<32}{arch if s == 0 else '':>16}"
                  f"{s:>5}{m['n_correct']:>4}/18{m['amd_recall']:>5.2f}"
                  f"{m['dme_recall']:>5.2f}{m['mean_n_unique_selected']:>6.2f}"
                  f"{m['truncation_rate']:>6.2f}{m['stop_rate']:>6.2f}"
                  f"{m['invalid_stop_rate']:>6.3f}"
                  f"{m['coverage_advantage']:>+7.3f}"
                  f"  {'P' if g['G0_pass_amended'] else 'F':>3}"
                  f" {'P' if g['G1_pass_amended'] else 'F':>3}")
        cs = out["variants"][var]["cross_seed"]
        print(f"{'  cross-seed mean+-std':<32}{'':>16}{'':>5}"
              f"{cs['metrics']['n_correct']['mean']:>4.1f}   "
              f"{cs['metrics']['amd_recall']['mean']:>5.2f}"
              f"{cs['metrics']['dme_recall']['mean']:>5.2f}"
              f"{cs['metrics']['mean_n_unique_selected']['mean']:>6.2f}"
              f"{cs['metrics']['truncation_rate']['mean']:>6.2f}"
              f"{cs['metrics']['stop_rate']['mean']:>6.2f}"
              f"{cs['metrics']['invalid_stop_rate']['mean']:>6.3f}"
              f"{cs['metrics']['coverage_advantage']['mean']:>+7.3f}"
              f"  {cs['n_seeds_G0_pass']}/3 {cs['n_seeds_G1_pass']}/3")
    print("\nG2 mean order:", " > ".join(mean_order))
    print("G2 per-seed order:", per_seed_order)
    print("incumbent cross-check vs finalist_gates.json:", crosscheck)
    print("SELECTED:", selection["selected_variant"],
          selection["selected_architecture"])


if __name__ == "__main__":
    sys.exit(main())
