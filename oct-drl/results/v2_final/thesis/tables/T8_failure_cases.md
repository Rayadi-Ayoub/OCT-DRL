## T8 — Failure-mode taxonomy (per-mode frequencies, val + test)

*DME weakness: TEST pooled wrong-DME predictions 7/24 = 29.2% of DME×seed cells (seed0 3/8, seed1 2/8, seed2 2/8; DME0201 and DME1701 wrong on all three seeds) vs wrong-AMD 4/39. The V1 AMD3702-class oscillation pathology (repeated +32/−32 ping-pong → truncation at 64 → zero-selection) is absent in V2 under the single-reversal definition (0/162 VAL, 0/189 TEST episodes — amendment-7 reversal masking); longer period-p cycle runs (≥4 cycles) remain rare: TEST 4/63, 3/63, 3/63 per seed, of which immediate-reversal (period-2) runs 1/63, 1/63, 0/63.*

**Source:** `results/v2_final/failure_analysis_test.json; results/v2_patient_clean/systems/failure_analysis_v2.json; results/v2_final/test_diagnostics.json (oscillation counters); reports/05d_a2_adaptivity_results.md (V1 reference)`

| Failure mode | Split | seed0 | seed1 | seed2 | Pooled | Named volume IDs (pooled/per-seed) |
|---|---|---|---|---|---|---|
| Wrong AMD prediction (→ DME) | VAL | 2/11 = 0.182 | 0/11 = 0.000 | 2/11 = 0.182 | 4/33 = 0.121 (per-class) | seed0: AMD3001, AMD3401 | seed1: — | seed2: AMD2201, AMD3001 |
| Wrong AMD prediction (→ DME) | TEST | 4/13 = 0.308 | 0/13 = 0.000 | 0/13 = 0.000 | 4/39 = 0.103 (per-class) | seed0: AMD0901, AMD1501, AMD2301, AMD2901 | seed1: — | seed2: — |
| Wrong DME prediction (→ AMD) | VAL | 4/7 = 0.571 | 2/7 = 0.286 | 3/7 = 0.429 | 9/21 = 0.429 (per-class) | seed0: DME0401, DME1201, DME1301, DME1601 | seed1: DME0401, DME1601 | seed2: DME0401, DME1201, DME1601 |
| Wrong DME prediction (→ AMD) | TEST | 3/8 = 0.375 | 2/8 = 0.250 | 2/8 = 0.250 | 7/24 = 0.292 (per-class) | seed0: DME0201, DME0901, DME1701 | seed1: DME0201, DME1701 | seed2: DME0201, DME1701 |
| Low-confidence prediction (<0.6) | VAL | 2/18 = 0.111 | 1/18 = 0.056 | 4/18 = 0.222 | 7/54 = 0.130 | seed0: AMD3401, AMD4001 | seed1: AMD3001 | seed2: AMD2201, AMD3001, DME0801, DME1301 |
| Low-confidence prediction (<0.6) | TEST | 2/21 = 0.095 | 1/21 = 0.048 | 0/21 = 0.000 | 3/63 = 0.048 | seed0: AMD2901, DME0901 | seed1: AMD1001 | seed2: — |
| Zero-selection episodes | VAL | 3/54 = 0.056 | 3/54 = 0.056 | 0/54 = 0.000 | — | seed0: AMD2201, AMD4001, DME1201 | seed1: AMD1601, DME1201 | seed2: — |
| Zero-selection episodes | TEST | 2/63 = 0.032 | 4/63 = 0.063 | 1/63 = 0.016 | — | seed0: AMD1301, DME1701 | seed1: AMD0701, AMD1301, AMD1501, AMD2102 | seed2: DME1101 |
| Very low lesion coverage (<0.1, post-hoc) | VAL | 54/54 = 1.000 | 54/54 = 1.000 | 54/54 = 1.000 | — | seed0: AMD0101, AMD0301, AMD0401, AMD1101, AMD1601, AMD2201, AMD3001, AMD3002, AMD3401, AMD3901, AMD4001, DME0401, DME0801, DME1201, DME1301, DME1601, DME1801, DME2401 | seed1: AMD0101, AMD0301, AMD0401, AMD1101, AMD1601, AMD2201, AMD3001, AMD3002, AMD3401, AMD3901, AMD4001, DME0401, DME0801, DME1201, DME1301, DME1601, DME1801, DME2401 | seed2: AMD0101, AMD0301, AMD0401, AMD1101, AMD1601, AMD2201, AMD3001, AMD3002, AMD3401, AMD3901, AMD4001, DME0401, DME0801, DME1201, DME1301, DME1601, DME1801, DME2401 |
| Very low lesion coverage (<0.1, post-hoc) | TEST | 63/63 = 1.000 | 63/63 = 1.000 | 63/63 = 1.000 | — | seed0: AMD0601, AMD0701, AMD0901, AMD1001, AMD1201, AMD1301, AMD1501, AMD2101, AMD2102, AMD2301, AMD2901, AMD2902, AMD4101, DME0201, DME0901, DME1101, DME1701, DME3101, DME3301, DME3501, DME3601 | seed1: AMD0601, AMD0701, AMD0901, AMD1001, AMD1201, AMD1301, AMD1501, AMD2101, AMD2102, AMD2301, AMD2901, AMD2902, AMD4101, DME0201, DME0901, DME1101, DME1701, DME3101, DME3301, DME3501, DME3601 | seed2: AMD0601, AMD0701, AMD0901, AMD1001, AMD1201, AMD1301, AMD1501, AMD2101, AMD2102, AMD2301, AMD2901, AMD2902, AMD4101, DME0201, DME0901, DME1101, DME1701, DME3101, DME3301, DME3501, DME3601 |
| Excessive navigation (truncation at 64 steps) | VAL | 30/54 = 0.556 | 14/54 = 0.259 | 7/54 = 0.130 | — | seed0: AMD0101, AMD0301, AMD1101, AMD1601, AMD2201, AMD3001, AMD3002, AMD3401, AMD3901, AMD4001, DME0401, DME0801, DME1201, DME1301, DME1601, DME2401 | seed1: AMD1101, AMD1601, AMD2201, AMD3001, AMD3002, AMD3401, AMD3901, AMD4001, DME1201 | seed2: AMD0301, DME0401, DME0801, DME1201, DME1301 |
| Excessive navigation (truncation at 64 steps) | TEST | 31/63 = 0.492 | 29/63 = 0.460 | 14/63 = 0.222 | — | seed0: AMD0601, AMD0701, AMD1201, AMD1301, AMD2101, AMD2102, AMD2301, AMD2901, AMD2902, AMD4101, DME0201, DME0901, DME1101, DME1701, DME3301, DME3501, DME3601 | seed1: AMD0701, AMD0901, AMD1001, AMD1201, AMD1301, AMD1501, AMD2101, AMD2102, AMD2301, AMD2901, AMD2902, AMD4101, DME0201, DME0901, DME1101, DME1701, DME3101 | seed2: AMD0601, AMD0701, AMD0901, AMD1301, AMD2102, AMD2901, AMD2902, DME1101, DME1701, DME3301, DME3601 |
| Repeated revisits (≥1 revisit) | VAL | 37/54 = 0.685 | 39/54 = 0.722 | 29/54 = 0.537 | — | seed0: — | seed1: — | seed2: — |
| Repeated revisits (≥1 revisit) | TEST | 43/63 = 0.683 | 39/63 = 0.619 | 38/63 = 0.603 | — | seed0: — | seed1: — | seed2: — |
| Invalid-STOP episodes (STOP attempted, 0 selections) | VAL | 7/54 = 0.130 | 4/54 = 0.074 | 1/54 = 0.019 | 12/162 = 0.074 | — |
| Premature terminal STOP (n_selected < 2) | VAL | 6/54 = 0.111 | 1/54 = 0.019 | 4/54 = 0.074 | 11/162 = 0.068 | — |
| Invalid-STOP episodes (STOP attempted, 0 selections) | TEST | 4/63 = 0.063 | 10/63 = 0.159 | 9/63 = 0.143 | 23/189 = 0.122 | — |
| Premature terminal STOP (n_selected < 2) | TEST | 9/63 = 0.143 | 3/63 = 0.048 | 0/63 = 0.000 | 12/189 = 0.063 | — |
| Oscillation — period-p cycle runs (≥4 cycles) | VAL | period-2: 0/54; any period: 7/54 | period-2: 1/54; any period: 3/54 | period-2: 0/54; any period: 2/54 | single-reversal definition (navigation_metrics): 0 episodes | — |
| Oscillation — period-p cycle runs (≥4 cycles) | TEST | period-2: 1/63; any period: 4/63 | period-2: 1/63; any period: 3/63 | period-2: 0/63; any period: 3/63 | single-reversal definition (navigation_metrics): 0 episodes | — |
| V1 history (reference): AMD3702 +32/−32 ping-pong → truncation at 64, zero-selection, all three C4 seeds | V1-VAL |  |  |  | 3/54, 4/54, 4/54 truncations (C4-S1/S2/S3) | AMD3702 (reports/05d_a2_adaptivity_results.md §9) |

**Notes:**
- All V2 counts are from frozen failure-analysis artifacts; frequencies are per-seed denominators (VAL 54 = 18 vol × 3 restarts; TEST 63 = 21 vol × 3 restarts) or per-class where stated.
- n = 63 TEST volume-level predictions; incorrect predictions are few — descriptive only (small-sample caveat).
