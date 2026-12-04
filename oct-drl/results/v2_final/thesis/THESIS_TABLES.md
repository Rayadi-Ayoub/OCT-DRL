# Thesis tables + figures — FROZEN V2 build
## Deep Reinforcement Learning for Adaptive OCT Scan Analysis

Presentation/packaging only. All values are copied from the named frozen artifacts
(spot-checked by `build_thesis_package.py`; see `verification_log.txt`). No metric was
recomputed from traces; no test.csv was read; TEST was not re-run.

Framing contracts honored everywhere: the three R12 seeds are EQUALS; no
diagnostic-superiority claims (n=21 TEST → interval statements only); ORACLE
burden-topK rows are NEVER-DEPLOYABLE evaluation-only ceilings; Attention-MIL TEST =
null (frozen weights never persisted — pipeline lesson, not hidden); the ≈15.6
ms/skipped-scan figure is a DERIVED Phase-6 estimate, not a TEST measurement.

## Tables

| ID | File (CSV / MD) | Caption | Provenance |
|---|---|---|---|
| T1 | tables/T1_diagnostic_performance.{csv,md} | Diagnostic performance (accuracy/AUC/F1/per-class recall, clustered CIs), per seed + 3-seed mean±SD, val + test, dense + Central-1 + Attention-MIL references | results/v2_final/{test_diagnostics.json, test_budget_curves_summary.json}; results/v2_patient_clean/{baselines/budget_curves_summary.json, baselines/attention_mil_summary.json, analysis/finalist_gates.json} |
| T2 | tables/T2_navigation_adaptivity.{csv,md} | Navigation/adaptivity: visited, selected, InspectionRatio, SelectionRatio, revisits, episode length, STOP position; first-SELECT vs max-burden Spearman ρ=0.044, p=0.56 (TEST pooled) | results/v2_final/test_diagnostics.json; results/v2_patient_clean/navigation/navigation_metrics.json |
| T3 | tables/T3_visited_vs_selected.{csv,md} | VISITED≠SELECTED contrast: TEST pooled mean unique visited 20.9 vs selected 3.72 (≈5.6×), per seed, val + test | results/v2_final/test_diagnostics.json; results/v2_patient_clean/navigation/navigation_metrics.json |
| T4 | tables/T4_lesion_coverage.{csv,md} | Lesion coverage per seed, val + test, matched Random-K bars, advantages +0.0025/+0.0030/+0.0017 (TEST); ORACLE never-deployable ceiling | results/v2_final/{test_diagnostics.json, test_budget_curves_summary.json}; results/v2_patient_clean/analysis/finalist_gates.json |
| T5 | tables/T5_stop_truncation.{csv,md} | STOP/truncation: TEST pooled STOP 60.8% / truncation 39.2%; invalid-STOP 23/189; premature STOP 6.3%; zero-selection 3.7%; duplicate-SELECT 87.1%; earliest STOP step 36/64 (VAL) | results/v2_final/{test_diagnostics.json, failure_analysis_test.json}; results/v2_patient_clean/{navigation/navigation_metrics.json, systems/failure_analysis_v2.json} |
| T6 | tables/T6_seed_variability.{csv,md} | Seed variability (accuracy/AUC/coverage/latency spread, mean±SD) + gate-stability record: amended G0 2/3 pass, G1 adaptivity checks 3/3 true (cumulative flag 2/3), γ=0.99 by amendment-4 | results/v2_final/{test_diagnostics.json, latency_test.json}; results/v2_patient_clean/{baselines/budget_curves_summary.json, systems/latency_v2.json, analysis/finalist_gates.json, analysis/amendment_round_gates.json} |
| T7 | tables/T7_latency_efficiency.{csv,md} | Latency/efficiency (cached, CPU): DRL 31.7–35.7 ms/vol vs full 1.03 vs Central-K 0.63; DERIVED encode-on-demand ≈15.6 ms/skipped scan clearly labeled | results/v2_final/latency_test.json; results/v2_patient_clean/systems/latency_v2.json |
| T8 | tables/T8_failure_cases.{csv,md} | Failure-mode frequencies val + test with named volume IDs; AMD3702-class oscillation history vs V2 zero-oscillation (single-reversal definition); DME weakness 7/24 wrong (TEST pooled) | results/v2_final/failure_analysis_test.json; results/v2_patient_clean/systems/failure_analysis_v2.json; reports/05d_a2_adaptivity_results.md (V1 reference) |

## Figures

| ID | File | Caption | Provenance |
|---|---|---|---|
| F1 | figures/F1_accuracy_vs_k_test.png | TEST accuracy vs budget K, all methods; DRL native operating points starred; MIL null noted | results/v2_final/test_budget_curves_summary.json |
| F2 | figures/F2_coverage_vs_k_test.png | TEST lesion coverage vs K; ORACLE dashed never-deployable ceiling | results/v2_final/test_budget_curves_summary.json |
| F3 | figures/F3_per_seed_diagnostics.png | Per-seed accuracy bar chart, VAL vs TEST, with TEST cluster-boot CI whiskers | results/v2_final/test_diagnostics.json; results/v2_patient_clean/baselines/budget_curves_summary.json |
| F4 | figures/F4_latency_components.png | Latency components stacked per seed (embedding+env / navigation / classifier), TEST | results/v2_final/latency_test.json |
| F5 | figures/F5_trajectory_gallery/ (5 PNGs + F5_captions.md) | Trajectory gallery: the 5 frozen validation trajectory panels, copied verbatim with caption index | results/v2_patient_clean/navigation/figures/; figure_manifest in navigation_metrics.json |
| F6 | figures/F6_stop_truncation.png | STOP/truncation/invalid-STOP shares per seed, VAL vs TEST | results/v2_final/{test_diagnostics.json, failure_analysis_test.json}; results/v2_patient_clean/{navigation/navigation_metrics.json, systems/failure_analysis_v2.json} |

## Headline numbers (all verified against artifacts)

- TEST DRL R12 accuracy: seed0 0.667, seed1 0.905, seed2 0.905 → 3-seed 0.825 ± 0.137
  (AUC 0.856 ± 0.076); dense full-volume TEST 0.857; Central-1 TEST 0.762.
- TEST pooled: visited 20.9 vs selected 3.72; STOP 60.8% / truncation 39.2%;
  duplicate-SELECT 87.1%; premature STOP 6.3%; zero-selection 3.7%.
- Coverage advantages vs matched Random-K (TEST): +0.0025 / +0.0030 / +0.0017.
- Latency (TEST, cached): DRL 31.7–35.7 ms/vol vs full 1.03 ms / Central-K 0.63 ms.
- DME weakness: 7/24 DME×seed cells wrong on TEST; oscillation episodes: 0 (V2,
  single-reversal definition) vs V1 AMD3702 ±32 ping-pong history.
- First-SELECT vs max-burden: Spearman ρ = 0.044, p = 0.56 (TEST pooled, n=182).

*Generated by `build_thesis_package.py` (new file; packaging only).*
