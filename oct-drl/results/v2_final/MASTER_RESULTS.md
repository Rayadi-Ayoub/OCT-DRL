# V2 (Patient-Clean) — Master Results

**Status: FROZEN synthesis, assembled after the one-time TEST unseal
(2026-10-25T14:31:21Z, `data/splits/v2/TEST_ACCESS_LOG.md` entry 1).**
This document only re-quotes existing artifacts; nothing was recomputed.
Machine-readable form: `results/v2_final/MASTER_RESULTS.csv` (115 rows;
`budget` column distinguishes native operating points from budget-curve
points; `split` ∈ {val, test}).

**Power honesty (binding):** n = 21 labeled TEST volumes → Wilson 95%
half-widths ≈ ±13–20pp. All TEST statements are interval statements; no
point-estimate or superiority claims (`reports/v2_final_test_protocol.md`
§7, §9).

## 1. Master comparison — TEST, native operating points

Source: `results/v2_final/test_diagnostics.json`,
`results/v2_final/test_budget_curves_summary.json`,
`results/v2_final/latency_test.json`. Accuracy CI = case-key-clustered
bootstrap (10000 draws, seed 44); Wilson CI in brackets where it differs.

| Method | Accuracy | AUC (AMD+) | F1 (AMD+) | Lesion coverage | n_selected | n_visited | InspectionRatio | Latency/vol (ms) |
|---|---|---|---|---|---|---|---|---|
| Full (dense 512) | 18/21 = 0.857 [0.684, 1.000] | 0.865 | 0.897 | 1.000 | 512 | 512 | 1.000 | 1.03 |
| Central-1 (= Uniform-1) | 16/21 = 0.762 [0.565, 0.917] | 0.933 | 0.839 | 0.0085 | 1 | 1 | 0.00195 | 0.63 (matched-K row) |
| **DRL R12 seed0** | **14/21 = 0.667** [0.455, 0.857] (Wilson [0.454, 0.828]) | 0.769 | 0.720 | 0.0090 | 3.32 | 24.13 | 0.0471 | 35.68 |
| **DRL R12 seed1** | **19/21 = 0.905** [0.750, 1.000] (Wilson [0.711, 0.973]) | 0.913 | 0.929 | 0.0098 | 3.48 | 18.95 | 0.0370 | 33.93 |
| **DRL R12 seed2** | **19/21 = 0.905** [0.750, 1.000] (Wilson [0.711, 0.973]) | 0.885 | 0.929 | 0.0103 | 4.37 | 19.62 | 0.0383 | 31.69 |
| DRL 3-seed mean ± SD | 0.825 ± 0.137 | 0.856 ± 0.076 | 0.859 ± 0.120 | 0.0097 ± 0.0007 | 3.72 | 20.90 | 0.0408 | 33.77 |
| Attention-MIL (3 seeds) | **null** — frozen MIL weights were never persisted before unseal (`attention_mil_v2.py` has no `torch.save`); retraining post-unseal forbidden. Validation-only reference in §3. | — | — | — | — | — | — | — |

`ORACLE_burden_topk` is **NEVER-DEPLOYABLE** (ground-truth burden ranking;
evaluation-only upper bound) and appears only in the budget curves (§4).

## 2. DRL navigation on TEST (pooled, 189 episodes = 21 × 3 restarts × 3 seeds)

Source: `results/v2_final/test_diagnostics.json:navigation.pooled`.

| Metric | Value |
|---|---|
| Deliberate STOP rate | **0.608** (per seed 0.508 / 0.540 / 0.778) |
| Truncation rate (accounted, forced classification) | 0.392 |
| n_selected per volume | **3.72** (V1: 1.06) |
| n_unique_visited | 20.90 |
| InspectionRatio | **0.0408** (≈ 4.1% of 512 slices) |
| Premature STOP (valid STOP, <2 selections) | **6.3%** of episodes (12/189; V1: 84%) |
| Zero-selection episodes | 3.7% (7/189; forced zero-pool classification, kept in denominator) |
| Duplicate-SELECT share of SELECT actions | **87.1%** (4753/5456) |
| Oscillation episodes (frozen navigation metric) | **0** |
| Lesion-coverage advantage vs matched Random-K | **+0.00245 / +0.00304 / +0.00171** per seed — all positive; 3-seed mean +0.0024 ± 0.0007 |

Post-hoc cycle detector (`failure_analysis_test.json:oscillation`, a
different, stricter instrument than the frozen navigation metric): 2/189
episodes show a period-2 cycle ≥ 4 (the advisory mask is bypassed when a
SELECT — which does not move — is interleaved between the two moves);
10/189 show any short-period (3–8) cycle ≥ 4.

## 3. Validation reference state (validation-only; for honest val→test comparison)

Per `reports/v2_final_test_protocol.md` §8 and
`results/v2_patient_clean/baselines/budget_curves_summary.json`,
`.../attention_mil_summary.json`, `.../analysis/finalist_gates.json`,
`.../analysis/dqn_family_gates.json` (val n = 18, 11 AMD / 7 DME):

| Method (val) | Accuracy | AUC | Notes |
|---|---|---|---|
| Full (dense ceiling) | 12/18 = 0.667 | 0.857 | probe DME recall 1/7 — probe-limited |
| Central-1 | 11/18 = 0.611 | 0.818 | |
| Uniform-2 (best fixed low-K) | 13/18 = 0.722 | 0.766 | |
| Random-K K=2 | 0.677 (draw expectation) | 0.753 | 1000 draws, seed 42 |
| probe_topk (any K) | 11/18 = 0.611 | ≤ 0.786 | DME recall 0/7 at all K |
| ORACLE_burden_topk K=5 (NEVER-DEPLOYABLE) | 12/18 = 0.667 | 0.909 | upper bound only |
| **Attention-MIL bag-level** | **15/16/15 of 18** (mean 0.852, CI [0.686, 1.000]) | 0.961 / 1.000 / 0.974 | strong non-RL competitor; **weights never persisted → TEST null** |
| Attention-MIL topK K=10 | seed-mean 0.907 (0.833–0.944) | — | aggregated from frozen `attention_mil_budget.csv` |
| DQN (R12 coef.) | 11/12/11 of 18 | — | ablation; never on TEST |
| Double DQN (R12 coef.) | 14/13/14 of 18 | — | ablation; never on TEST |
| Dueling DQN (R12 coef.) | 13/14/13 of 18 | — | ablation; never on TEST |
| **Dueling Double DQN = R12 (finalist)** | **12/16/13 of 18** | 0.714 / 0.883 / 0.766 | seeds 1–2 above the dense pooled ceiling on val **and** test |

R12 validation navigation: premature STOP 6.8%, truncation 31.5%,
duplicate-SELECT 86.0%, coverage advantage +0.0035/+0.0045/+0.0048, ECE
0.162. DQN-family ablation: removing the dueling head raised truncation by
+0.265 ± 0.028 (same sign on all 3 seeds) — dueling+double confirmed as
incumbent.

## 4. Budget curves on TEST — K ∈ {1, 2, 5, 10, 20, 40}

Source: `results/v2_final/test_budget_curves_summary.json` (frozen);
long form `results/v2_final/test_budget_curves.csv`. DRL prefix-at-K
replays the frozen TEST traces (hard-asserted replay); prefix saturates at
the policy's actual selections. Attention-MIL rows are null (§1).

**Accuracy** (n = 21; cluster-boot CI in `MASTER_RESULTS.csv`):

| Method | K=1 | K=2 | K=5 | K=10 | K=20 | K=40 |
|---|---|---|---|---|---|---|
| Uniform-K | 0.762 | 0.810 | 0.857 | 0.810 | 0.857 | 0.810 |
| Central-K | 0.762 | 0.762 | 0.762 | 0.810 | 0.762 | 0.762 |
| Random-K (draw mean) | 0.658 | 0.732 | 0.800 | 0.827 | 0.834 | 0.838 |
| probe_topk | 0.619 | 0.619 | 0.619 | 0.619 | 0.667 | 0.667 |
| ORACLE_burden_topk (NEVER-DEPLOYABLE) | 0.714 | 0.714 | 0.667 | 0.667 | 0.619 | 0.619 |
| DRL prefix seed0 | 0.603 | 0.619 | 0.619 | 0.619 | 0.619 | 0.619 |
| DRL prefix seed1 | 0.762 | 0.794 | 0.794 | 0.794 | 0.794 | 0.794 |
| DRL prefix seed2 | 0.698 | 0.810 | 0.841 | 0.841 | 0.841 | 0.841 |
| Full (dense, reference) | 0.857 at K = 512 |

**AUC (AMD-positive):**

| Method | K=1 | K=2 | K=5 | K=10 | K=20 | K=40 |
|---|---|---|---|---|---|---|
| Uniform-K | 0.933 | 0.817 | 0.837 | 0.875 | 0.875 | 0.885 |
| Central-K | 0.933 | 0.938 | 0.938 | 0.938 | 0.938 | 0.938 |
| Random-K | 0.750 | 0.760 | 0.769 | 0.779 | 0.808 | 0.837 |
| probe_topk | 0.750 | 0.813 | 0.813 | 0.875 | 0.875 | 0.875 |
| ORACLE_burden_topk (NEVER-DEPLOYABLE) | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.938 |
| DRL prefix seed0 | 0.702 | 0.740 | 0.769 | 0.769 | 0.769 | 0.769 |
| DRL prefix seed1 | 0.875 | 0.913 | 0.913 | 0.913 | 0.913 | 0.913 |
| DRL prefix seed2 | 0.808 | 0.875 | 0.875 | 0.885 | 0.885 | 0.885 |
| Full (dense) | 0.865 at K = 512 |

**Lesion coverage (burden-mass Recall@K):**

| Method | K=1 | K=2 | K=5 | K=10 | K=20 | K=40 |
|---|---|---|---|---|---|---|
| Uniform-K | 0.0085 | 0.0018 | 0.0111 | 0.0236 | 0.0408 | 0.0807 |
| Central-K | 0.0085 | 0.0166 | 0.0424 | 0.0866 | 0.1791 | 0.3590 |
| Random-K | 0.0020 | 0.0039 | 0.0098 | 0.0197 | 0.0390 | 0.0782 |
| probe_topk | 0.0030 | 0.0069 | 0.0196 | 0.0409 | 0.1007 | 0.2531 |
| ORACLE_burden_topk (NEVER-DEPLOYABLE) | 0.0194 | 0.0383 | 0.0921 | 0.1767 | 0.3263 | 0.5445 |
| DRL prefix seed0 | 0.0017 | 0.0040 | 0.0072 | 0.0090 | 0.0090 | 0.0090 |
| DRL prefix seed1 | 0.0031 | 0.0047 | 0.0084 | 0.0098 | 0.0098 | 0.0098 |
| DRL prefix seed2 | 0.0013 | 0.0035 | 0.0083 | 0.0103 | 0.0103 | 0.0103 |

Reading: at matched low budgets the DRL prefix is competitive with
Uniform-K on seeds 1–2 but not on seed 0; Uniform-K (a trivially
deployable fixed grid) matches the weaker seed at K ∈ {2, 5}. Absolute
coverage remains ~0.01 for the DRL operating point — above the matched
random bar, far below the oracle bound.

## 5. Latency (TEST cohort, CPU-only host; cached-embedding setting)

Source: `results/v2_final/latency_test.json` (10 warmup + 30 measured runs
per method × volume).

| Method | Latency/volume (ms) | p95 (ms) |
|---|---|---|
| Full (dense 512, cached embeddings) | 1.03 | 1.17 |
| Central-K (K matched to pooled DRL mean n_selected) | 0.63 | 0.93 |
| DRL R12 seed0 | 35.68 | 38.27 |
| DRL R12 seed1 | 33.93 | 38.64 |
| DRL R12 seed2 | 31.69 | 38.78 |

**DERIVED ESTIMATE (not measured on TEST):** in an encode-on-demand
deployment each skipped scan saves one ResNet18 forward ≈ **15.59 ms**
(mean; median 14.64, p95 20.69; n = 1000 forwards, batch 1, CPU;
`reports/system_evaluation/computational_cost.md:194-197`, Phase-6
microbenchmark). At ≈ 508 skipped scans/volume this would dwarf the ≈ 34 ms
navigation cost, but that trade is **not realized** in the measured
cached-embedding setting, where the DRL pipeline is net slower than dense
pooling. Latency is never a motivation claim for the agent;
evidence-efficiency is.

## 6. Figures

- `results/v2_final/figures/accuracy_vs_k.png` — TEST accuracy vs budget.
- `results/v2_final/figures/auc_vs_k.png` — TEST AUC vs budget.
- `results/v2_final/figures/coverage_vs_k.png` — TEST lesion coverage vs budget.
- Validation companions: `results/v2_patient_clean/baselines/figures/{accuracy_vs_k,auc_vs_k,coverage_vs_k}.png`.
- Example trajectories (validation): `results/v2_patient_clean/navigation/figures/traj_*.png`.

## 7. Provenance of this file

Assembled from: `results/v2_final/{test_diagnostics.json,
test_budget_curves_summary.json, failure_analysis_test.json,
latency_test.json}`, `results/v2_patient_clean/{baselines,navigation,
systems,analysis,saturation}/`, `reports/v2_final_test_protocol.md`,
`reports/v2_methodology.md`. No value was recomputed; no artifact was
modified.
