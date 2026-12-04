## T5 — STOP / truncation behavior

*TEST pooled: valid STOP 60.8%, truncation 39.2% (VAL pooled: 68.5% / 31.5%). Invalid-STOP episodes (≥1 STOP attempt with 0 selections): TEST 23/189 = 12.2% (VAL 12/162 = 7.4%). Premature terminal STOP (n_selected < 2): TEST 12/189 = 6.3%. Zero-selection episodes: TEST 7/189 = 3.7%. Duplicate-SELECT share of SELECT actions: TEST 87.1%. Earliest valid STOP: step 36/64 on VAL (seed1, AMD3002 r1); TEST earliest 22/64 (seed1).*

**Source:** `results/v2_final/test_diagnostics.json (navigation block); results/v2_final/failure_analysis_test.json; results/v2_patient_clean/navigation/navigation_metrics.json; results/v2_patient_clean/systems/failure_analysis_v2.json`

| Split | Seed | Episodes | STOP rate | Truncation rate | Invalid-STOP attempts (total) | Premature STOP (terminal <2 sel) | Zero-selection episodes | Duplicate-SELECT share | Earliest STOP step |
|---|---|---|---|---|---|---|---|---|---|
| VAL | seed0 | 54 | 0.4444 | 0.5556 | 185 | 6 | 3 | 0.8367 | 41/64 |
| VAL | seed1 | 54 | 0.7407 | 0.2593 | 59 | 1 | 3 | 0.8773 | 36/64 |
| VAL | seed2 | 54 | 0.8704 | 0.1296 | 16 | 4 | 0 | 0.8589 | 37/64 |
| VAL | pooled | 162 | 0.6852 | 0.3148 | 260 | 11 | 6 | 0.8603 | 36/64 |
| TEST | seed0 | 63 | 0.5079 | 0.4921 | 90 | 9 | 2 | 0.8845 | 40/64 |
| TEST | seed1 | 63 | 0.5397 | 0.4603 | 378 | 3 | 4 | 0.8826 | 22/64 |
| TEST | seed2 | 63 | 0.7778 | 0.2222 | 314 | 0 | 1 | 0.8456 | 31/64 |
| TEST | pooled | 189 | 0.6085 | 0.3915 | 782 | 12 | 7 | 0.8712 | 22/64 |
| VAL | seed0 (invalid-STOP episodes) | 54 | 7/54 = 0.130 |  |  |  |  |  |  |
| VAL | seed1 (invalid-STOP episodes) | 54 | 4/54 = 0.074 |  |  |  |  |  |  |
| VAL | seed2 (invalid-STOP episodes) | 54 | 1/54 = 0.019 |  |  |  |  |  |  |
| TEST | seed0 (invalid-STOP episodes) | 63 | 4/63 = 0.063 |  |  |  |  |  |  |
| TEST | seed1 (invalid-STOP episodes) | 63 | 10/63 = 0.159 |  |  |  |  |  |  |
| TEST | seed2 (invalid-STOP episodes) | 63 | 9/63 = 0.143 |  |  |  |  |  |  |

**Notes:**
- Premature STOP = valid terminal STOP with n_selected < 2 (V1 failure-mode definition, security_safety_audit.md 4b).
- Zero-selection truncations still yield a FORCED zero-pool classification (amendment 6) that enters the diagnostic denominator.
