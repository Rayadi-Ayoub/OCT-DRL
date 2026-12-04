# V2 (Patient-Clean Rebuild) — Final TEST Results

**Status: FROZEN — V2 FINAL TEST IS CLOSED.**

This document records the frozen outcome of the one-time final TEST
evaluation of the V2 (patient-clean) experiment. It changes no artifact,
no methodology, and no source code. It mirrors the discipline of the V1-era
`reports/05c_c10_final_test_results.md`; it is a **new, separate
experiment** on the rebuilt V2 cohort and does not alter any V1 artifact
(all V1 numbers, including V1's 21/21 TEST, are preliminary only —
leakage-inflated, `reports/v2_patient_split_audit.md`).

## 1. Provenance

| Item | Value |
|---|---|
| Frozen protocol | `reports/v2_final_test_protocol.md` (FROZEN 2026-10-25) |
| Final configuration | **R12_lesion5_ptrunc2_gamma099** (Reward V3: w_clinical 1.0, w_lesion 5.0, β 0.05, step_cost 0.01, revisit_pen 0.05, w_term_q 1.0, κ 0.03, trunc_pen 2.0, invalid_pen 0.05), γ = 0.99, max_steps 64, Dueling Double DQN, greedy + amendment-7 masked eval |
| Classifier MD5 (pinned, verified at unseal) | `9fd5392341f14204cb4a7b10e7047af9` |
| TEST unseal (first and only authorized read) | **2026-10-25T14:31:21Z** — `data/splits/v2/TEST_ACCESS_LOG.md` entry 1 |
| Official artifacts | `results/v2_final/` |

Frozen TEST models (three independent training replicates; no seed was
selected or dropped; SHA-256 verified at unseal):

| Model | Seed | Checkpoint SHA-256 |
|---|---|---|
| R12-S0 | 0 | `38af8d8affa390d5883dd8a9d70ee2fc2f7dbd4078320219f65d2447f1d7d10d` |
| R12-S1 | 1 | `c6253eb3a7c6f51115c241ccfb7789107bbfdb3eef6ded095c66a2608328d85e` |
| R12-S2 | 2 | `e49c187b5c4aa60113f45ab212e3079559c10872aa8c368723263483c53b1a56` |

## 2. TEST cohort

- **21 labeled volumes: 13 AMD, 8 DME** (label 0 = AMD, 1 = DME; encoding
  asserted per volume), 19 case keys (`results/v2_final/test_diagnostics.json:cohort`).
- **Case/eye-level clean, not strictly patient-level clean**: ≈ 120 true
  patients behind the 135 case keys; an expected ~8 unidentifiable
  fellow-eye pairs straddle the V2 splits (`reports/v2_provenance.md` §6).
  Every claim inherits this caveat.
- 3 deterministic restarts per model × volume (val_seed 0 schedule);
volume = statistical unit; model seeds are training replicates, never
  biological samples.
- All three models: **diagnostic_complete = True** (forced classification
  at truncation; zero-pool included in the denominator).

## 3. Diagnostic results (per frozen model)

Source: `results/v2_final/test_diagnostics.json`. Accuracy CI:
case-key-clustered bootstrap, 10000 draws, seed 44 (Wilson in brackets).

| Metric | R12-S0 | R12-S1 | R12-S2 |
|---|---|---|---|
| Accuracy | **14/21 = 0.667** [0.455, 0.857] (Wilson [0.454, 0.828]) | **19/21 = 0.905** [0.750, 1.000] (Wilson [0.711, 0.973]) | **19/21 = 0.905** [0.750, 1.000] (Wilson [0.711, 0.973]) |
| ROC-AUC (AMD+) | 0.769 | 0.913 | 0.885 |
| Macro F1 | 0.654 | 0.893 | 0.893 |
| AMD recall | 0.692 (9/13) | 1.000 (13/13) | 1.000 (13/13) |
| DME recall | 0.625 (5/8) | 0.750 (6/8) | 0.750 (6/8) |
| Balanced accuracy | 0.659 | 0.875 | 0.875 |
| Confusion matrix | [[9,4],[3,5]] | [[13,0],[2,6]] | [[13,0],[2,6]] |

Three-seed summary (mean ± SD): accuracy **0.825 ± 0.137**; AUC
**0.856 ± 0.076**; macro F1 0.813 ± 0.138; AMD recall 0.897 ± 0.178;
DME recall 0.708 ± 0.072. Pooled calibration (3×21 predictions): **ECE
0.126**, Brier (full vector) 0.282. Dense **full_volume reference: 18/21 =
0.857** [0.684, 1.000], AUC 0.865.

**NO diagnostic superiority claim is made.** Seeds 1–2 sit above the dense
pooled ceiling on test (19/21 vs 18/21) as they did on validation (16/18
and 13/18 vs 12/18); at n = 21 the intervals overlap widely, and the
statement is descriptive only.

## 4. Efficiency and navigation results (pooled, 189 TEST episodes)

Source: `results/v2_final/test_diagnostics.json:navigation`.

| Metric | Value (per seed S0/S1/S2 where useful) |
|---|---|
| Deliberate STOP rate | **0.608** (0.508 / 0.540 / 0.778) |
| Truncation rate | 0.392 (0.492 / 0.460 / 0.222) |
| n_selected per volume | **3.72** (3.32 / 3.48 / 4.37) |
| n_unique_visited | 20.90 |
| InspectionRatio | **0.0408** (0.0471 / 0.0370 / 0.0383) |
| SelectionRatio | 0.00726 |
| Premature STOP (valid STOP, < 2 selections) | **6.3%** of episodes (12/189) |
| Zero-selection episodes | 3.7% (7/189) — forced zero-pool classification, kept in denominator |
| Duplicate-SELECT share of SELECT actions | **87.1%** |
| Revisit rate (mean) | 0.090 |
| Oscillation episodes (frozen metric) | **0** |
| Lesion coverage (selected) | 0.0097 (3-seed mean) |

Coverage vs selection-matched Random-K (1000 draws, seed 42): agent
0.00895/0.00981/0.01031 vs bar 0.00650/0.00677/0.00860 → advantage
**+0.00245 / +0.00304 / +0.00171 — all positive** (3-seed mean +0.0024 ±
0.0007). The absolute magnitude is small and is **not** described as
comprehensive lesion capture.

## 5. Baselines on TEST (budget curves, K ∈ {1, 2, 5, 10, 20, 40})

Full tables: `results/v2_final/MASTER_RESULTS.md` §4 and
`MASTER_RESULTS.csv` (source `results/v2_final/test_budget_curves_summary.json`).
Headline:

- **Uniform-K** reaches 0.810/0.857 at K = 2/5 — matching the weaker DRL
  seed's prefix at those budgets; **Central-1** = 0.762 (AUC 0.933).
- **Random-K** (draw expectation) climbs 0.658 → 0.838 from K = 1 to 40.
- **probe_topk** stalls at 0.619 until K = 20 (DME recall 0 at K ≤ 10).
- **ORACLE_burden_topk — NEVER-DEPLOYABLE** (ground-truth burden ranking;
  evaluation-only upper bound): AUC 1.000 at K ≤ 20, accuracy ≤ 0.714.
- **Attention-MIL: TEST null.** The frozen MIL weights were **never
  persisted** before unseal (`experiments/v2_patient_clean/attention_mil_v2.py`
  has no `torch.save`; verified at unseal), and reload-by-retraining is
  forbidden after unseal (terminal measurement). No substitute is invented.
  Validation-only reference: bag-level 15/16/15 of 18 per seed (mean 0.852
  [0.686, 1.000]); topK K=10 seed-mean 0.907 — a strong non-RL competitor.
  Pipeline lesson: every artifact intended for terminal evaluation must be
  persisted and hash-pinned **before** the seal.
- DRL prefix curves saturate at each policy's actual selections (prefix
  evaluation penalizes late-selecting policies by design).

## 6. Failure modes on TEST (frozen taxonomy)

Source: `results/v2_final/failure_analysis_test.json`.

- Wrong predictions pooled: 11/63 seed×volume (4 wrong-AMD, all from S0;
  7 wrong-DME). Wrong-DME volumes recur across seeds (DME0201, DME1701 in
  all three) — consistent with a probe-limited DME channel, not navigation.
- Low-confidence (< 0.6) predictions: 3/63.
- Excessive navigation (truncation at budget): 74/189 episodes.
- Repeated revisits (> 0): 120/189; mean revisit rate 0.090.
- Post-hoc cycle detector: 2/189 period-2 cycles ≥ 4 (the advisory mask is
  bypassed when a non-moving SELECT is interleaved between the two moves);
  10/189 any short-period (3–8) cycle ≥ 4. The frozen navigation metric's
  oscillation count is 0.
- Confidence, correct vs incorrect (pooled): mean 0.886 vs 0.806 —
  directionally calibrated but the two seed-2 errors are
  near-maximally confident (≥ 0.995); ECE 0.126.

## 7. Systems (TEST cohort, CPU-only, cached-embedding setting)

Source: `results/v2_final/latency_test.json` (10 warmup + 30 measured
runs; the Phase-6 deviation to 30 runs is carried and re-stated).

| Method | Latency/volume (ms) | p95 (ms) |
|---|---|---|
| full_volume | 1.03 | 1.17 |
| central_k (K matched to pooled DRL n_selected) | 0.63 | 0.93 |
| DRL R12-S0 / S1 / S2 | 35.68 / 33.93 / 31.69 | 38.27 / 38.64 / 38.78 |

In the measured cached-embedding setting the DRL pipeline is **net slower**
than dense pooling; latency is never a motivation claim. **DERIVED
ESTIMATE (labeled, not a TEST measurement):** encode-on-demand deployment
would save ≈ **15.59 ms per skipped scan** (mean; median 14.64; p95 20.69;
n = 1000 batch-1 CPU forwards; Phase-6 microbenchmark,
`reports/system_evaluation/computational_cost.md:194-197`) — at ≈ 508
skipped scans/volume this would dwarf the ≈ 34 ms navigation cost, but
that trade cannot be realized on the present host.

## 8. Uncertainty

- n = 21 → Wilson 95% half-widths ≈ ±13–20pp (protocol §7). All statements
  above are interval statements; no point-estimate, equivalence, or
  superiority claims.
- CIs are case-key-clustered bootstrap (10000 draws, seed 44; resampling
  unit = case key/eye) with the §2 fellow-eye caveat; descriptive only —
  no TEST pass/fail gate, equivalence margin, or significance threshold is
  created by a CI (protocol §5.5).

## 9. Final scientific interpretation

> "On the leakage-corrected 21-volume held-out TEST cohort, the frozen
> Reward-V3 (R12) DRL policy ended the V1 degeneracy: it selected ≈ 3.7
> B-scans per volume (vs 1.06 in V1), stopped deliberately in 60.8% of
> episodes (premature STOPs 6.3% vs 84% in V1), and preserved diagnostic
> performance at ≈ 4% inspection — two of three replicates at 19/21, above
> the 18/21 dense pooled reference, with all intervals wide at n = 21.
> Selected scans carried lesion relevance above selection-matched random
> sampling on all three replicates, but the advantage is small in
> magnitude. Attention-MIL (validation 15–16/18; TEST unevaluable — its
> frozen weights were never persisted) and fixed Uniform-K grids remain at
> or above the DRL operating point. The evidence supports a learned,
> content-sensitive sequential policy with efficient inspection — not
> superior diagnosis, not clinical utility, and not formally proven
> adaptive acquisition."

Explicitly **not** claimed (protocol §9): diagnostic superiority over any
baseline or the dense ceiling; clinical utility or deployability; formally
proven adaptive acquisition (V1 §14A negative; §14A was not rerun on V2 —
future work); patient-level cleanliness beyond the eye-level disclosure.

## 10. Validity and limitations

- n = 21 TEST volumes (1 volume ≈ 4.8 accuracy points); DME cell n = 8.
- Probe-limited DME recall (dense probe DME recall was 1/7 on validation).
- Absolute selected-lesion coverage ≈ 0.01 of annotated burden.
- 87.1% duplicate-SELECT budget burning; STOPs are late (mean 85.4% of
  budget); 39.2% truncation.
- Eye-level grouping caveat (~120 true patients; ~8 unidentifiable
  fellow-eye straddle pairs).
- Attention-MIL TEST cell null (weights never persisted) — pipeline lesson.
- Latency claims valid only for the recorded CPU-only cached-embedding
  host; the encode-on-demand figure is a derived estimate.
- No external validation on another dataset/cohort.

## 11. One-time TEST lock

**V2 FINAL TEST IS CLOSED.** No future TEST rerun, checkpoint evaluation,
seed dropping, coefficient change, TEST-based retraining, TEST-based
threshold tuning, or alternative-configuration evaluation is scientifically
authorized for this experiment (decision freeze, protocol §7). Any future
experiment — including a MIL rerun with persisted weights — must be clearly
labeled a NEW experiment and may not replace the frozen held-out TEST
result reported here.

## 12. Process attestations

- TEST was read exactly once, on 2026-10-25T14:31:21Z, under the frozen
  protocol, after all frozen identity checks passed (checkpoint paths +
  SHA-256 ×3, probe MD5 — all verified `true` in
  `results/v2_final/test_diagnostics.json:integrity`); the access is
  recorded in `data/splits/v2/TEST_ACCESS_LOG.md` entry 1.
- All three frozen replicates are reported regardless of outcome; the
  mixed result stands as the final result.
- This document and its siblings (`results/v2_final/MASTER_RESULTS.csv`,
  `MASTER_RESULTS.md`, `FINAL_SCIENTIFIC_CONCLUSION.md`) only re-quote
  frozen artifacts; nothing was recomputed and no prior artifact was
  modified.
