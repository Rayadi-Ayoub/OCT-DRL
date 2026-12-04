## T1 — Diagnostic performance (AMD/DME), per seed and 3-seed mean ± SD

*Frozen probe on mean-pooled selected embeddings; DRL native budget. TEST = one-time terminal evaluation (n=21, 13 AMD / 8 DME); VAL = frozen ep5000 evaluation (n=18, 11 AMD / 7 DME). Three R12 seeds are EQUALS; no diagnostic-superiority claims (n=21 TEST → Wilson 95% half-widths ≈ ±15pp; interval statements only).*

**Source:** `results/v2_final/test_diagnostics.json; results/v2_final/test_budget_curves_summary.json; results/v2_patient_clean/baselines/budget_curves_summary.json; results/v2_patient_clean/analysis/finalist_gates.json; results/v2_patient_clean/baselines/attention_mil_summary.json`

| Method | Split | n volumes | Accuracy | Accuracy 95% CI | AUC (AMD+) | F1 (AMD+) | AMD recall | DME recall |
|---|---|---|---|---|---|---|---|---|
| DRL R12 seed0 | TEST | 21 | 0.6667 | [0.455, 0.857] | 0.7692 | 0.7200 | 0.6923 | 0.6250 |
| DRL R12 seed1 | TEST | 21 | 0.9048 | [0.750, 1.000] | 0.9135 | 0.9286 | 1.0000 | 0.7500 |
| DRL R12 seed2 | TEST | 21 | 0.9048 | [0.750, 1.000] | 0.8846 | 0.9286 | 1.0000 | 0.7500 |
| DRL R12 3-seed mean ± SD | TEST | 21 | 0.8254 ± 0.1375 | (per-seed cluster-boot CIs above) | 0.8558 ± 0.0763 | 0.8590 ± 0.1204 | 0.8974 ± 0.1776 | 0.7083 ± 0.0722 |
| Full volume (dense 512) | TEST | 21 | 0.8571 | [0.684, 1.000] | 0.8654 | 0.8966 | 1.0000 | 0.6250 |
| Central-1 | TEST | 21 | 0.7619 | [0.565, 0.917] | 0.9327 | 0.8387 | 1.0000 | 0.3750 |
| Attention-MIL (gated) | TEST | 21 | null | null | null | null | null | null |
| DRL R12 seed0 | VAL | 18 | 0.6667 | [0.471, 0.882] | 0.7143 | 0.7500 | 0.8182 | 0.4286 |
| DRL R12 seed1 | VAL | 18 | 0.8889 | [0.722, 1.000] | 0.8831 | 0.9167 | 1.0000 | 0.7143 |
| DRL R12 seed2 | VAL | 18 | 0.7222 | [0.526, 0.889] | 0.7662 | 0.7826 | 0.8182 | 0.5714 |
| DRL R12 3-seed mean ± SD | VAL | 18 | 0.7593 ± 0.1156 | (per-seed CIs above) | 0.7879 ± 0.0865 | 0.8164 ± 0.0883 | 0.8788 ± 0.1050 | 0.5714 ± 0.1429 |
| Full volume (dense 512) | VAL | 18 | 0.6667 | [0.421, 0.889] | 0.8571 | 0.7857 | 1.0000 | 0.1429 |
| Central-1 | VAL | 18 | 0.6111 | [0.353, 0.833] | 0.8182 | 0.7586 | 1.0000 | 0.0000 |
| Attention-MIL (gated) seed0 | VAL | 18 | 0.8333 | — | — | — | — | — |
| Attention-MIL (gated) seed1 | VAL | 18 | 0.8889 | — | — | — | — | — |
| Attention-MIL (gated) seed2 | VAL | 18 | 0.8333 | — | — | — | — | — |

**Notes:**
- TEST CIs: case-key-clustered bootstrap (10000 draws, seed 44); VAL CIs: frozen per-seed CI carried by budget_curves_summary.json.
- Attention-MIL TEST = null — frozen weights were never persisted (pipeline lesson, not hidden); VAL accuracy is report-only (fixed 200-epoch budget, no checkpoint selection on val).
- VAL 3-seed mean ± SD is plain arithmetic over the three frozen per-seed point estimates (no trace recompute).
