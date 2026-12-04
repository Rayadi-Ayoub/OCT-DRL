## T3 — VISITED ≠ SELECTED contrast

*The agent EXPLORES far more than it COMMITS: TEST pooled mean unique visited = 20.9 scans vs mean selected = 3.72 (≈5.6× more visited than selected); VAL pooled 22.57 visited vs 3.71 selected. VISITED and SELECTED are distinct sets.*

**Source:** `results/v2_final/test_diagnostics.json (navigation block); results/v2_patient_clean/navigation/navigation_metrics.json`

| Split | Seed | Mean unique visited | Mean selected | Visited/Selected ratio | InspectionRatio | SelectionRatio |
|---|---|---|---|---|---|---|
| VAL | seed0 | 26.30 | 3.44 | 7.63× | 0.0514 | 0.006727 |
| VAL | seed1 | 19.83 | 3.87 | 5.12× | 0.0387 | 0.007559 |
| VAL | seed2 | 21.57 | 3.81 | 5.66× | 0.0421 | 0.007451 |
| VAL | pooled | 22.57 | 3.71 | 6.08× | 0.0441 | 0.007246 |
| TEST | seed0 | 24.13 | 3.32 | 7.27× | 0.0471 | 0.006479 |
| TEST | seed1 | 18.95 | 3.48 | 5.45× | 0.0370 | 0.006789 |
| TEST | seed2 | 19.62 | 4.37 | 4.49× | 0.0383 | 0.008526 |
| TEST | pooled | 20.90 | 3.72 | 5.62× | 0.0408 | 0.007265 |
