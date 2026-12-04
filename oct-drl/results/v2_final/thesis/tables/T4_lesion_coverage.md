## T4 — Post-hoc lesion (burden-mass) coverage

*Post-hoc burden-mass coverage of SELECTED scans (burden never enters an observation). TEST advantages over the matched Random-K bar (seed 42, 1000 draws): +0.0025 / +0.0030 / +0.0017 for seeds 0/1/2 (3-seed mean +0.0024 ± 0.0007). VAL advantages: +0.0035 / +0.0045 / +0.0048. ORACLE burden-topK is a NEVER-DEPLOYABLE ground-truth ceiling (evaluation-only upper bound).*

**Source:** `results/v2_final/test_diagnostics.json (coverage_matched_random_k); results/v2_final/test_budget_curves_summary.json (oracle); results/v2_patient_clean/analysis/finalist_gates.json`

| Split | Seed | DRL coverage (mean) | Matched Random-K bar | Advantage vs Random-K | n volumes |
|---|---|---|---|---|---|
| VAL | seed0 | 0.010150 | 0.006653 | +0.0035 | 18 |
| VAL | seed1 | 0.012035 | 0.007534 | +0.0045 | 18 |
| VAL | seed2 | 0.012256 | 0.007465 | +0.0048 | 18 |
| TEST | seed0 | 0.008954 | 0.006500 | +0.0025 | 21 |
| TEST | seed1 | 0.009813 | 0.006775 | +0.0030 | 21 |
| TEST | seed2 | 0.010309 | 0.008595 | +0.0017 | 21 |
| TEST | 3-seed mean ± SD | 0.009692 ± 0.000685 | 0.007290 | +0.0024 ± 0.0007 | 21 |
| TEST | ORACLE burden-topK (NEVER-DEPLOYABLE ceiling) | K=1: 0.0194 / K=5: 0.0921 | — | — | 21 |

**Notes:**
- Absolute coverage ≈ 0.01 at the DRL operating point: above the matched random bar, far below the oracle ceiling.
