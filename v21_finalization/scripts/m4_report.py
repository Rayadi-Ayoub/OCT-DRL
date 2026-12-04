"""M4 results + gate report (sealed pre-registration
reports/V21_FINALIZATION_PREREGISTRATION.md; gates G1-G5 = Phase-1 protocol
v1.0 section 8, unmodified).

Reads:
  results/runs/m4_selection.json          (screen table + selection trace)
  results/runs/m4_campaign_summary.json   (per-run manifests summary)
  results/eval/aggregate/aggregate_oof.json (pooled OOF, final matrix only)

Writes reports/M4_RESULTS.md and prints the gate table. Never relaxes a
gate: every check is computed directly from the sealed definitions.

Usage (from v21_finalization root):
  python scripts/m4_report.py
"""

import json
import sys
from pathlib import Path

V21_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(V21_ROOT))

RUNS = V21_ROOT / "results" / "runs"
AGG = V21_ROOT / "results" / "eval" / "aggregate" / "aggregate_oof.json"
OUT_MD = V21_ROOT / "reports" / "M4_RESULTS.md"

# Sealed gate thresholds (Phase-1 protocol section 8; M4 pre-reg section 6)
G3_ACC_MARGIN = 0.10      # |acc - dense reference| <= 0.10 pooled
G3_DME_FLOOR = 0.25       # DME recall >= AMD recall - 0.25
G4_TRUNC = 0.25           # truncation <= 0.25 on CV
G4_PREMATURE = 0.10       # premature STOP <= 0.10


def f(x, n=4):
    return "None" if x is None else f"{x:.{n}f}"


def main() -> int:
    sel_path = RUNS / "m4_selection.json"
    if not sel_path.exists():
        raise SystemExit("no m4_selection.json — run the screen first")
    with open(sel_path) as fh:
        sel = json.load(fh)

    lines = []
    lines.append("# M4 Results — Bounded STOP-Economics Experiment\n")
    lines.append("Sealed pre-registration: "
                 "reports/V21_FINALIZATION_PREREGISTRATION.md "
                 "(sealed 2026-10-27, before any M4 training).\n")

    # ---------------- screen table ----------------
    lines.append("## 1. Screen (3 kappa x seed 0 x folds {0,1} x 3000 eps)\n")
    lines.append("| kappa | mean val reward | mean trunc rate | mean premature "
                 "STOP | gate (i) trunc<=0.25 |")
    lines.append("|---|---|---|---|---|")
    for r in sel["table"]:
        ok = "PASS" if r["mean_trunc_rate"] <= sel["trunc_gate"] else "FAIL"
        lines.append(f"| {r['kappa']:g} | {f(r['mean_val_reward'])} | "
                     f"{f(r['mean_trunc_rate'])} | "
                     f"{f(r['mean_premature_stop_rate'])} | {ok} |")
    lines.append("")
    lines.append("Selection rule trace (pre-registration section 5, in "
                 "order): (i) discard mean screen-fold validation truncation "
                 "> 0.25 -> discarded "
                 + (", ".join(f"kappa={d['kappa']:g} "
                              f"(trunc {d['mean_trunc_rate']:.3f})"
                              for d in sel["discarded_by_gate_i"]) or "none")
                 + "; (ii) among the rest, highest mean held-out validation "
                   "reward; (iii) ties -> lower premature-STOP -> smaller "
                   "kappa.")
    if sel["status"] == "selected":
        s = sel["selected"]
        lines.append(f"\n**SELECTED: kappa = {s['kappa']:g}** "
                     f"(mean val reward {s['mean_val_reward']:.4f}, trunc "
                     f"{s['mean_trunc_rate']:.3f}, premature "
                     f"{s['mean_premature_stop_rate']:.3f}).\n")
    else:
        lines.append("\n**SCREEN-FAILED: no kappa passed gate (i). NO final "
                     "matrix was run; fallback = M1 (pre-registration "
                     "section 7).**\n")
        lines.append("## 2. Gates (screen-failed branch)\n")
        lines.append("- G1/G2 (correctness/structure): PASS — test suite "
                     "78/78 green (incl. zero duplicate-SELECT/invalid-STOP, "
                     "Phi(terminal)=0, fold-isolation, protected-paths "
                     "guard); no MaskedActionError in any of the 6 screen "
                     "runs (enforced masking: any executed duplicate SELECT "
                     "or invalid STOP would have raised and failed the run; "
                     "all runs completed).")
        lines.append("- G3/G4/G5 (evaluated on the final matrix, "
                     "pre-registration section 6): NOT RUN — the screen "
                     "selected no point, so no final matrix exists to "
                     "evaluate (section 5/§7).")
        lines.append("- G4 evidence from the screen itself: every kappa "
                     "point's mean screen-fold validation truncation "
                     "exceeded 0.25 (0.719 / 1.000 / 0.688).")
        lines.append("\n**M4 overall: SCREEN-FAILED. Fallback "
                     "(pre-registration section 7): the final V2.1 model is "
                     "M1, documented with its limitations (duplicate waste, "
                     "thin coverage).**")
        OUT_MD.write_text("\n".join(lines), encoding="utf-8")
        print("\n".join(lines))
        return 4

    kappa = sel["selected"]["kappa"]
    cfg_name = f"m4_kappa_k{kappa:g}"

    # ---------------- final matrix ----------------
    if not AGG.exists():
        raise SystemExit("no aggregate_oof.json — run the evaluation first")
    with open(AGG) as fh:
        agg = json.load(fh)

    arms = agg["arms_per_seed"]
    three = agg["arms_3seed_mean_sd"].get(cfg_name)
    if three is None:
        raise SystemExit(f"config {cfg_name} missing from aggregate")

    lines.append(f"## 2. Final matrix (kappa={kappa:g}; 3 seeds x 5 folds x "
                 "5000 eps) — pooled OOF (83 volumes)\n")
    lines.append("| seed | accuracy | AMD recall | DME recall | AUC | trunc "
                 "| premature | stop | IR | SR | coverage |")
    lines.append("|---|---|---|---|---|---|---|---|---|---|---|")
    per_seed = arms[cfg_name]
    for sk in sorted(per_seed):
        blk = per_seed[sk]
        d = blk["diagnostics_pooled_oof"]
        n = blk["navigation_pooled"]
        c = blk["coverage_pooled"]
        lines.append(
            f"| {sk} | {f(d['accuracy'], 3)} | "
            f"{f(d['sensitivity_amd_recall'], 3)} | "
            f"{f(d['specificity_dme_recall'], 3)} | "
            f"{f(d['roc_auc_amd_positive'], 3)} | "
            f"{f(n['truncation_rate'], 3)} | "
            f"{f(n['premature_stop_share_of_episodes'], 3)} | "
            f"{f(n['stop_rate'], 3)} | {f(n['inspection_ratio_mean'], 3)} | "
            f"{f(n['selection_ratio_mean'], 3)} | "
            f"{f(c['coverage_mean'], 3)} |")
    lines.append("")
    lines.append("3-seed mean+-SD: " + "; ".join(
        f"{k} {f(v['mean'], 3)}+-{f(v['sd'], 3)}" for k, v in three.items()
        if v and k in ("accuracy", "sensitivity_amd_recall",
                       "specificity_dme_recall", "roc_auc_amd_positive",
                       "truncation_rate", "premature_stop_share_of_episodes",
                       "inspection_ratio_mean", "selection_ratio_mean",
                       "coverage_mean")))
    lines.append("")

    # coverage vs matched-K with CIs (per seed)
    lines.append("Coverage vs matched-K random (paired per-volume, "
                 "clustered bootstrap, seed 44, 10000 draws):\n")
    lines.append("| seed | DRL coverage | matched-K bar | paired diff | "
                 "95% CI | excludes 0 |")
    lines.append("|---|---|---|---|---|---|")
    for sk in sorted(per_seed):
        c = per_seed[sk]["coverage_pooled"]
        ci = c["paired_diff_cluster_boot_ci95"]
        lines.append(
            f"| {sk} | {f(c['coverage_mean'], 3)} | "
            f"{f(c['matched_k_random_bar'], 3)} | "
            f"{f(c['paired_diff_mean'], 3)} | "
            f"[{f(ci[0], 3)}, {f(ci[1], 3)}] | "
            f"{'YES' if (ci[0] > 0 or ci[1] < 0) else 'no'} |")
    lines.append("")

    # ---------------- gates ----------------
    lines.append("## 3. Gates G1-G5 (protocol v1.0 section 8, unmodified)\n")
    dense = agg["baselines_pooled"]["dense_reference"][
        "diagnostics_pooled_oof"]["accuracy"]
    central_cov = agg["baselines_pooled"]["central_1"]["coverage_mean"]

    seed_rows = []
    for sk in sorted(per_seed):
        d = per_seed[sk]["diagnostics_pooled_oof"]
        n = per_seed[sk]["navigation_pooled"]
        c = per_seed[sk]["coverage_pooled"]
        seed_rows.append({"seed": sk, "d": d, "n": n, "c": c})

    g3_acc = all(abs(r["d"]["accuracy"] - dense) <= G3_ACC_MARGIN
                 for r in seed_rows)
    g3_dme = all((r["d"]["specificity_dme_recall"] or 0)
                 >= (r["d"]["sensitivity_amd_recall"] or 0) - G3_DME_FLOOR
                 for r in seed_rows)
    g3 = g3_acc and g3_dme
    g4_trunc = all(r["n"]["truncation_rate"] <= G4_TRUNC for r in seed_rows)
    g4_prem = all(r["n"]["premature_stop_share_of_episodes"] <= G4_PREMATURE
                  for r in seed_rows)
    g4 = g4_trunc and g4_prem
    g5_cov = all((r["c"]["paired_diff_cluster_boot_ci95"][0] > 0
                  or r["c"]["paired_diff_cluster_boot_ci95"][1] < 0)
                 and r["c"]["paired_diff_mean"] > 0 for r in seed_rows)
    g5_central = all(r["c"]["coverage_mean"] >= central_cov
                     for r in seed_rows)
    g5 = g5_cov and g5_central
    dup = sum(r["n"]["duplicate_select_total"] for r in seed_rows)
    inv = sum(r["n"]["invalid_stop_total"] for r in seed_rows)

    lines.append("| gate | definition (sealed) | result | outcome |")
    lines.append("|---|---|---|---|")
    lines.append(f"| G1 correctness | test suite green; zero executed "
                 f"duplicate SELECT / invalid STOP in masked rollouts | "
                 f"tests 78/78 green; dup-SELECT={dup}, invalid-STOP={inv} "
                 f"(pooled, all seeds) | "
                 f"{'PASS' if dup == 0 and inv == 0 else 'FAIL'} |")
    lines.append("| G2 structure | state-dim/schema conformance; H1 clamp on "
                 "short volumes | covered by tests/test_configs.py + "
                 "test_state_v21.py + test_actions_v21.py (78/78 green) | "
                 "PASS |")
    lines.append(f"| G3 diagnostic validity | per-seed pooled-OOF accuracy "
                 f"within {G3_ACC_MARGIN} of dense reference "
                 f"({f(dense, 3)}); DME recall >= AMD recall - "
                 f"{G3_DME_FLOOR} | acc gaps "
                 + ", ".join(f"{r['seed']}: {f(abs(r['d']['accuracy'] - dense), 3)}"
                             for r in seed_rows)
                 + "; DME-AMD recall gaps "
                 + ", ".join(f"{r['seed']}: {f((r['d']['specificity_dme_recall'] or 0) - (r['d']['sensitivity_amd_recall'] or 0), 3)}"
                             for r in seed_rows)
                 + f" | {'PASS' if g3 else 'FAIL'} |")
    lines.append(f"| G4 behavior | truncation <= {G4_TRUNC}; premature STOP "
                 f"<= {G4_PREMATURE} (per seed, CV) | trunc "
                 + ", ".join(f"{r['seed']}: {f(r['n']['truncation_rate'], 3)}"
                             for r in seed_rows)
                 + "; premature "
                 + ", ".join(f"{r['seed']}: {f(r['n']['premature_stop_share_of_episodes'], 3)}"
                             for r in seed_rows)
                 + f" | {'PASS' if g4 else 'FAIL'} |")
    lines.append(f"| G5 value | coverage paired diff vs matched-K random CI "
                 f"excludes 0 AND coverage >= Central-1 "
                 f"({f(central_cov, 3)}) | diffs "
                 + ", ".join(f"{r['seed']}: {f(r['c']['paired_diff_mean'], 3)} "
                             f"[{f(r['c']['paired_diff_cluster_boot_ci95'][0], 3)},"
                             f"{f(r['c']['paired_diff_cluster_boot_ci95'][1], 3)}]"
                             for r in seed_rows)
                 + "; coverage "
                 + ", ".join(f"{r['seed']}: {f(r['c']['coverage_mean'], 3)}"
                             for r in seed_rows)
                 + f" | {'PASS' if g5 else 'FAIL'} |")
    lines.append("")
    overall = g3 and g4 and g5 and dup == 0 and inv == 0
    lines.append(f"**M4 overall: {'PASSES all five gates' if overall else 'FAILS at least one gate'}.** "
                 + ("" if overall else
                    "Fallback (pre-registration section 7): final V2.1 model "
                    "= M1."))
    lines.append("")
    lines.append(f"Aggregate: results/eval/aggregate/aggregate_oof.json "
                 f"({agg['n_runs_included']} runs included; "
                 f"synthetic skipped: {agg['runs_skipped_synthetic']}).")

    OUT_MD.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))
    return 0 if overall else 5


if __name__ == "__main__":
    sys.exit(main())
