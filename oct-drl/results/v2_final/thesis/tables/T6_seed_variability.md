## T6 — Seed variability and gate-stability record

*Three R12 seeds are EQUALS (frozen finalist selection). TEST accuracy spread 0.667–0.905 (mean 0.825 ± 0.137); the seed0/seed1–2 gap is within the n=21 interval regime. Gate-stability: amended G0 passes on 2/3 seeds (seed0 fails invalid_stop + truncation); all three G1 adaptivity checks hold on 3/3 seeds (the cumulative G1 pass flag is 2/3 because it is gated by G0); γ=0.99 chosen over γ=1.0 by the amendment-4 G2 lexicographic order (coverage margin, accuracy, InspectionRatio, selection efficiency).*

**Source:** `results/v2_final/{test_diagnostics.json, latency_test.json}; results/v2_patient_clean/{baselines/budget_curves_summary.json, systems/latency_v2.json, analysis/finalist_gates.json, analysis/amendment_round_gates.json}`

| Metric | Split | seed0 | seed1 | seed2 | Spread (max−min) | Mean ± SD |
|---|---|---|---|---|---|---|
| Accuracy | VAL | 0.6667 | 0.8889 | 0.7222 | 0.2222 | 0.7593 ± 0.1156 |
| Accuracy | TEST | 0.6667 | 0.9048 | 0.9048 | 0.2381 | 0.8254 ± 0.1375 |
| AUC (AMD+) | VAL | 0.7143 | 0.8831 | 0.7662 | 0.1688 | 0.7879 ± 0.0865 |
| AUC (AMD+) | TEST | 0.7692 | 0.9135 | 0.8846 | 0.1442 | 0.8558 ± 0.0763 |
| Lesion coverage | VAL | 0.010150 | 0.012035 | 0.012256 | 0.002107 | 0.011480 ± 0.001158 |
| Lesion coverage | TEST | 0.008954 | 0.009813 | 0.010309 | 0.001355 | 0.009692 ± 0.000685 |
| Latency ms/volume | VAL | 35.04 | 33.20 | 31.74 | 3.30 | 33.33 ± 1.65 |
| Latency ms/volume | TEST | 35.68 | 33.93 | 31.69 | 3.99 | 33.76 ± 2.00 |
| Amended finalist gate G0 (diagnostic floors) | VAL | fail (invalid_stop, truncation) | pass | pass | 2/3 pass | frozen Amendment §8 gates |
| Gate G1 adaptivity checks (mean n_selected > 1, below-cap occupancy, coverage > Random-K) | VAL | pass | pass | pass | 3/3 checks true | frozen Amendment §8 gates (G1 pass flag is cumulative with G0 → 2/3) |
| γ decision (amendment-4 G2 lexicographic order) | VAL | R12 (γ=0.99) > R11 (γ=1.0) |  |  | stable — R12 carried to 3-seed finalist | amendment_round_gates.json gamma_decision_input |
