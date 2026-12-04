# Phase 5C-C10 — Final TEST Results and Scientific Conclusions

**Status: FROZEN, 2026-10-23 — FINAL TEST IS CLOSED.**

This document records the frozen outcome of the one-time final TEST
evaluation. It changes no artifact, no methodology, and no source code.

## 1. Provenance

| Item | Value |
|---|---|
| Final protocol commit | `d97dae3` |
| TEST infrastructure commit | `3e8ec5a` |
| Final configuration | **C4_step_high** (w_lesion 2.0, step_cost 0.02, revisit_pen 0.05) |
| Classifier MD5 | `76b468f6c7690f2669bb39de64f77fcd` |
| TEST unseal (first and only authorized read) | 2026-10-23T17:47:02Z |

Frozen TEST models (three independent training replicates of the final
configuration; no seed was selected or dropped):

| Model | Seed | Episode | SHA-256 |
|---|---|---|---|
| C4-S1 | 1 | 3000 | `7dd9c56958226430500f59d3efbb5c7498146a22a3754097f4b883ef9f5b7609` |
| C4-S2 | 2 | 4500 | `cdd7844517dbfaf9603e8dc8745a347a86cc059af2d05305ce32c0bb70c28d00` |
| C4-S3 | 3 | 4000 | `b4bc1724324a4f9e29519eb201d156763c291d2d705193223e8203677e0479ef` |

Methodological chain: `3243079` (B1 gates) → `09a9f3e` (B2 infrastructure) →
`12ac099` (matched-baseline addendum) → `d583f8a` (baseline implementation) →
`a2f3af0` (screening protocol) → `898fe98` (Level-6 protocol) → `d97dae3`
(final protocol) → `3e8ec5a` (TEST infrastructure). Official artifacts:
`results/final_test/`.

## 2. TEST cohort

- **21 volumes: 11 AMD, 10 DME** (label convention 0 = AMD, 1 = DME).
- 3 deterministic restarts per model × volume; `test_eval_seed = 0`.
- The OCT volume is the biological/statistical unit; model seeds are
  training replicates, never biological samples.
- All three models: **diagnostic_complete = True**.

## 3. Diagnostic results

Identical for C4-S1, C4-S2, C4-S3:

| Metric | Value |
|---|---|
| Accuracy | 1.000 (21/21) |
| Balanced accuracy | 1.000 |
| AMD recall | 11/11 = 1.000 |
| DME recall | 10/10 = 1.000 |
| Specificity | 1.000 |
| Macro F1 | 1.000 |
| ROC-AUC | 1.000 (21 scored volumes) |
| Confusion matrix | [[11, 0], [0, 10]] |

Across seeds (mean ± SD): accuracy 1.000 ± 0.000; balanced accuracy
1.000 ± 0.000; AMD recall 1.000 ± 0.000; DME recall 1.000 ± 0.000;
macro F1 1.000 ± 0.000; ROC-AUC 1.000 ± 0.000.

**NO diagnostic superiority claim is made.**

## 4. Efficiency results (across-seed mean ± population SD)

| Metric | Value |
|---|---|
| InspectionRatio | **0.00836 ± 0.00061** (≈ 0.84% of slices inspected) |
| SelectionRatio | **0.00207 ± 0.00004** (≈ 0.21% selected) |
| n_unique_visited | 4.28 ± 0.31 B-scans per volume |
| n_selected | 1.058 ± 0.020 B-scans per volume |
| Revisit fraction | 0.244 ± 0.151 |
| Lesion coverage (selected) | 0.00677 ± 0.00089 |
| Coverage advantage vs Random-K | +0.00469 ± 0.00092 |

In plain terms: the policy inspected on average **≈ 4.3 unique B-scans per
volume (less than 1% of each 512-slice volume)** and selected **≈ 1.06
B-scans per volume** for diagnosis. The absolute lesion-coverage magnitude is
small and is **not** described as comprehensive lesion capture.

## 5. Fixed baselines on TEST

- **Central-1** (deterministic central slice N//2): accuracy 1.000 (21/21).
- **Random-M** (inspection-matched, pools all M randomly inspected
  embeddings): accuracy 1.000, AMD recall 1.000, DME recall 1.000 at all
  three matched inspection budgets. Agent − Random-M diagnostic accuracy:
  **0.000** for every model.
- **A2 Random-K** (selection-matched):

| Model | Agent coverage | Random-K bar | Advantage |
|---|---|---|---|
| C4-S1 | 0.00609 | 0.00211 | +0.00397 |
| C4-S2 | 0.00802 | 0.00203 | +0.00599 |
| C4-S3 | 0.00619 | 0.00209 | +0.00410 |

All three coverage advantages are positive (descriptive paired bootstrap CIs
above zero; see §7 caution).

**The TEST cohort exhibits a diagnostic ceiling.** These results DO NOT
establish that learned navigation is necessary for diagnostic preservation at
this inspection budget — the simplest fixed reference (Central-1) and random
inspection at the matched budget (Random-M) both achieved perfect accuracy on
this cohort.

## 6. Behavioral limitations (reported transparently, not post-hoc gates)

- C4-S1 revisit fraction **0.454** — in the severe region under the
  historical validation warning convention (> 1/3; TEST random-action
  reference: 0.1732).
- C4-S2 revisit fraction 0.172; C4-S3 revisit fraction 0.107.
- C4-S3 invalid-STOP fraction **0.116**.

No new TEST rejection gates are introduced; these are limitations of the
final method, reported whether favorable or not.

## 7. Uncertainty (frozen bootstrap: seed 44, 10,000 resamples, volume unit)

- Accuracy / balanced accuracy CIs: **[1.00, 1.00]** for every model.
- **Caution:** because all 21 observed TEST volumes were classified
  correctly, the non-parametric percentile bootstrap is **degenerate at 1.0**
  and must NOT be interpreted as evidence that population accuracy is known
  with certainty.
- Efficiency/coverage intervals as recorded (descriptive only):
  InspectionRatio CIs [0.0065–0.0117] / [0.0059–0.0092] / [0.0064–0.0112]
  (S1/S2/S3); SelectionRatio [0.0019–0.0025] / [0.0019–0.0021] /
  [0.0019–0.0023]; coverage [0.0037–0.0088] / [0.0051–0.0115] /
  [0.0039–0.0090]; paired coverage advantage vs Random-K
  [0.00168–0.00663] / [0.00310–0.00942] / [0.00178–0.00686]; paired accuracy
  vs Random-M 0.0 [0.0, 0.0] (an exact tie at ceiling, not an equivalence
  proof).
- No new post-hoc uncertainty method was computed.

## 8. Final scientific interpretation

> "The frozen Reward-V2 policy preserved perfect diagnostic performance on
> the 21-volume held-out TEST cohort while inspecting less than 1% of each
> OCT volume and selecting approximately one B-scan per volume. Selected
> B-scans showed greater lesion relevance than selection-matched random
> sampling. However, Central-1 and inspection-matched Random-M also achieved
> perfect diagnostic performance, indicating a diagnostic ceiling on this
> cohort. Therefore the evidence supports efficient inspection and
> lesion-relevant selection, not superior diagnosis or proven adaptive
> acquisition."

Explicitly **not** claimed: improved diagnostic accuracy; superiority over
Central-1; superiority over Random-M diagnosis; adaptive acquisition policy;
comprehensive lesion localization.

## 9. Validity and limitations

- TEST cohort n = 21 is small (1 volume ≈ 4.8 accuracy points).
- Diagnostic ceiling on this cohort: every evaluated method reached 21/21.
- Central-1 is a strong fixed baseline here; Random-M at matched budgets is
  likewise at ceiling.
- Revisit behavior is unstable across seeds (0.107–0.454).
- C4-S3 shows elevated invalid-STOP behavior (0.116).
- Absolute selected-lesion coverage is small (~0.007 of total annotated
  burden), though above the matched random bar.
- The §14A controlled identical-start adaptivity analysis remains
  unfinished; no adaptivity claim is made.
- No external validation on another dataset/cohort is available in this
  experiment.

## 10. One-time TEST lock

**FINAL TEST IS CLOSED.** No future TEST rerun, checkpoint evaluation, seed
dropping, coefficient change, TEST-based retraining, TEST-based threshold
tuning, or alternative configuration evaluation is scientifically authorized
for this experiment. Any future experiment must be clearly labeled a NEW
experiment and may not replace the frozen held-out TEST result reported here.

## 11. Process attestations

- TEST was read exactly once, on 2026-10-23T17:47:02Z, only through the
  committed, audited infrastructure, after all frozen identity checks passed.
- Both independent post-execution audits returned **PASS** (protocol
  compliance; integrity/seal-process).
- A single disclosed bookkeeping correction filled five across-seed summary
  fields from already-recorded per-model artifacts; no re-evaluation, no new
  numbers, no artifact content change beyond that documented fill.
- Nothing in this document alters any artifact, source file, or earlier
  frozen protocol.
