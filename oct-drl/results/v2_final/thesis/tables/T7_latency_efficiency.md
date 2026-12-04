## T7 — Latency / efficiency (cached-embedding setting, CPU-only)

*Measured TEST: DRL R12 31.7–35.7 ms/volume vs full-volume dense pooling 1.03 ms and matched Central-K 0.63 ms (cached embeddings; 10 warmup + 30 measured runs per method×volume). Components: A embedding load, B env init+reset (carried with A for DRL), C navigation (agent forwards + env.step incl. probe evals), D terminal classifier. In this measured setting the agent is NET SLOWER than dense pooling — latency is never a motivation claim; evidence-efficiency is. The ≈15.6 ms/skipped-scan encode-on-demand figure is a DERIVED Phase-6 estimate, not a TEST measurement.*

**Source:** `results/v2_final/latency_test.json; results/v2_patient_clean/systems/latency_v2.json`

| Method | Split | Latency ms/volume (mean) | p95 ms | Embedding+env ms (A+B) | Navigation ms (C) | Classifier ms (D) | Throughput vol/s | Note |
|---|---|---|---|---|---|---|---|---|
| Full volume (dense 512, cached embeddings) | VAL | 1.25 | 1.97 | 0.77 |  | 0.465 | 803.1 | cached-embedding setting, CPU-only host |
| Central-K (K matched to pooled DRL mean n_selected) | VAL | 0.70 | 0.84 | 0.54 |  | 0.148 | 1432.4 | cached-embedding setting, CPU-only host |
| DRL R12 seed0 | VAL | 35.04 | 39.97 | 4.17 | 30.72 | 0.172 | 28.5 | cached-embedding setting, CPU-only host |
| DRL R12 seed1 | VAL | 33.20 | 37.03 | 4.08 | 28.95 | 0.168 | 30.1 | cached-embedding setting, CPU-only host |
| DRL R12 seed2 | VAL | 31.74 | 37.64 | 4.10 | 27.47 | 0.167 | 31.5 | cached-embedding setting, CPU-only host |
| Full volume (dense 512, cached embeddings) | TEST | 1.03 | 1.17 | 0.56 |  | 0.460 | 973.2 | cached-embedding setting, CPU-only host |
| Central-K (K matched to pooled DRL mean n_selected) | TEST | 0.63 | 0.93 | 0.49 |  | 0.133 | 1584.9 | cached-embedding setting, CPU-only host |
| DRL R12 seed0 | TEST | 35.68 | 38.27 | 4.20 | 31.33 | 0.174 | 28.0 | cached-embedding setting, CPU-only host |
| DRL R12 seed1 | TEST | 33.93 | 38.64 | 4.13 | 29.63 | 0.173 | 29.5 | cached-embedding setting, CPU-only host |
| DRL R12 seed2 | TEST | 31.69 | 38.78 | 4.19 | 27.32 | 0.175 | 31.6 | cached-embedding setting, CPU-only host |
| DERIVED: encode-on-demand saving per SKIPPED scan | — | ≈15.59 | 20.69 | — | — | — | — | DERIVED ESTIMATE, not measured on TEST — Phase-6 microbenchmark (mean 15.59, median 14.64 ms; n=1000 ResNet18 forwards, batch 1, CPU; reports/system_evaluation/computational_cost.md:194-197) |
