## T2 — Navigation and adaptivity metrics

*DRL R12 navigation over 512-B-scan volumes (max_steps=64, greedy + amendment-7 masked). TEST pooled first-SELECT vs max-burden position: Spearman ρ = 0.044, p = 0.56 (n=182) — no evidence the first SELECT lands on the max-burden slice. VAL pooled: ρ = −0.107, p = 0.186 (n=156).*

**Source:** `results/v2_final/test_diagnostics.json (navigation block); results/v2_patient_clean/navigation/navigation_metrics.json`

| Split | Seed | Episodes | Unique visited (mean) | Selected (mean) | InspectionRatio | SelectionRatio | Revisits (mean) | Revisit rate (mean) | Episode length (mean) | STOP step/64 (mean, stopped) | STOP pos norm (mean, stopped) | first-SELECT vs max-burden Spearman ρ (p) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| VAL | seed0 | 54 | 26.30 | 3.44 | 0.0514 | 0.006727 | 9.17 | 0.1594 | 59.8 | 0.8509 | 0.3209 | -0.062 (0.667) |
| VAL | seed1 | 54 | 19.83 | 3.87 | 0.0387 | 0.007559 | 5.02 | 0.0866 | 57.2 | 0.8559 | 0.5362 | -0.095 (0.508) |
| VAL | seed2 | 54 | 21.57 | 3.81 | 0.0421 | 0.007451 | 5.04 | 0.0940 | 53.7 | 0.8148 | 0.4857 | -0.173 (0.211) |
| VAL | pooled | 162 | 22.57 | 3.71 | 0.0441 | 0.007246 | 6.41 | 0.1133 | 56.9 | 0.8374 | 0.4683 | -0.107 (0.186) |
| TEST | seed0 | 63 | 24.13 | 3.32 | 0.0471 | 0.006479 | 6.32 | 0.1114 | 59.8 | 0.8711 | 0.2810 | 0.082 (0.530) |
| TEST | seed1 | 63 | 18.95 | 3.48 | 0.0370 | 0.006789 | 4.44 | 0.0785 | 58.5 | 0.8410 | 0.4143 | 0.021 (0.873) |
| TEST | seed2 | 63 | 19.62 | 4.37 | 0.0383 | 0.008526 | 4.48 | 0.0794 | 56.6 | 0.8508 | 0.4614 | 0.004 (0.975) |
| TEST | pooled | 189 | 20.90 | 3.72 | 0.0408 | 0.007265 | 5.08 | 0.0898 | 58.3 | 0.8535 | 0.3973 | 0.044 (0.559) |

**Notes:**
- InspectionRatio = unique_visited/depth; SelectionRatio = selected/depth (definitions frozen in navigation_metrics.json).
- stop_step_norm/stop_pos_norm means are over STOPPED episodes only.
