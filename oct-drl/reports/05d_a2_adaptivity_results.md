# Phase 5D-A3 — Final §14A Adaptivity Results (Frozen)

**Status: FROZEN, 2026-10-24**
**Repository HEAD at freeze: f39fe1d**

This document freezes the results of the single official execution of the
controlled identical-start adaptivity analysis (§14A) for the frozen final
C4_step_high method. The analysis was executed exactly once, validation-only,
under the frozen protocol. No rerun, retraining, threshold change, or TEST
access occurred or is permitted.

---

## 1. Provenance

| Item | Value |
|---|---|
| Protocol | `reports/05d_a0_adaptivity_protocol.md`, commit **0bbc550** |
| Implementation | `src/evaluation/adaptivity_analysis.py`, commit **f39fe1d** |
| Official artifacts | `results/5d_adaptivity/` (per-model results + summary) |
| Validation cohort | **18 labeled volumes** (`data/splits/val.csv` labeled cohort, depth 512, all B_v > 0) |
| Controlled trajectories | **54 per model, 162 total** |
| Controlled start fractions | 0.25 / 0.50 / 0.75 |
| Start positions at N = 512 | 128 / 256 / 384 |
| Controlled reset seeds | 4501 / 4502 / 4503 |
| A2 permutation seed | 45 |
| N permutations | 1000 |
| B matched-random seed | 46 |
| N random draws | 1000 |
| Frozen models | C4-S1 (seed 1, ep3000), C4-S2 (seed 2, ep4500), C4-S3 (seed 3, ep4000), SHA-256-pinned |
| Classifier | `checkpoints/classifier.pt`, MD5 `76b468f6c7690f2669bb39de64f77fcd` |

All five post-execution auditors passed: protocol compliance (PASS WITH
NOTES, cosmetic only), statistical discipline (PASS), RNG/reproducibility
(PASS), independent arithmetic reproduction (REPRODUCED to full float
precision), TEST closure (TEST FULLY CLOSED).

---

## 2. A1 results — controlled trajectory diversity

| Model | R1 (0.25) | R2 (0.50) | R3 (0.75) | Pooled | Decision (≤ 0.50) |
|---|---|---|---|---|---|
| C4-S1 | 11/153 = 0.0719 | 66/153 = 0.4314 | 5/153 = 0.0327 | 82/459 = **0.1786** | **PASS** |
| C4-S2 | 19/153 = 0.1242 | 78/153 = 0.5098 | 11/153 = 0.0719 | 108/459 = **0.2353** | **PASS** |
| C4-S3 | 26/153 = 0.1699 | 105/153 = 0.6863 | 19/153 = 0.1242 | 150/459 = **0.3268** | **PASS** |

All three frozen policies demonstrated trajectory diversity under the
controlled identical-start protocol: with identical starting positions,
identical reset seeds per stratum, and greedy deterministic inference, the
full action sequences differed across volumes in the large majority of pair
comparisons.

However, **A1 alone is NOT sufficient for the frozen formal criterion A**
(A requires A1 AND A2, with no compensation).

Descriptive observation (no decision weight, per the frozen protocol): the
R2 (0.50) stratum alone exceeded 0.50 identical for C4-S2 (0.5098) and
C4-S3 (0.6863); the frozen A1 decision uses the overall pooled fraction,
which passes for all three models. Per-stratum fractions are reported here
transparently, as the protocol requires.

---

## 3. First-SELECT completeness

| Model | Trajectories with successful first SELECT | Missing |
|---|---|---|
| C4-S1 | 52/54 | AMD3702 R1, AMD3702 R2 |
| C4-S2 | 53/54 | AMD3702 R2 |
| C4-S3 | 51/54 | AMD2101 R2, AMD3702 R2, AMD3702 R3 |

No trajectory was removed or imputed. All 54 trajectories per model are
preserved in full in the official artifacts, including the failing ones.

---

## 4. A2 results — first SELECT vs lesion location

All three models:

- **A2 = NOT_EVALUABLE**
- **A2_pass = False**

Reason: at least one controlled trajectory lacked a successful SELECT, which
triggers the frozen completeness rule (§G/§P of the protocol). Therefore:

- observed_rho = undefined
- null_p95 = undefined
- p_empirical = undefined

The permutation decision was not computed because the frozen completeness
condition failed before that stage; the seed-45 permutation stream was never
consumed. No subset result was or may be fabricated or retrospectively
computed.

---

## 5. A final — per model

| Model | A1 | A2 | A |
|---|---|---|---|
| C4-S1 | PASS | FAIL | **FAIL** |
| C4-S2 | PASS | FAIL | **FAIL** |
| C4-S3 | PASS | FAIL | **FAIL** |

---

## 6. B results — selected-slice relevance

All three models:

- **B = NOT_EVALUABLE**
- **B_pass = False**

Reason: at least one controlled trajectory had K = 0 unique successful
selected B-scans (exactly the same trajectories that lacked a first SELECT).
agent_cohort_selected_percentile, random_cohort_selected_percentile, and
selected_relevance_advantage are all undefined (null).

Those trajectories were not dropped, and no complete-case subset result was
or may be computed.

---

## 7. Per-model labels

| Model | Label |
|---|---|
| C4-S1 | NO_DEMONSTRATED_ADAPTIVITY_OR_CONTENT_SENSITIVE_SELECTION |
| C4-S2 | NO_DEMONSTRATED_ADAPTIVITY_OR_CONTENT_SENSITIVE_SELECTION |
| C4-S3 | NO_DEMONSTRATED_ADAPTIVITY_OR_CONTENT_SENSITIVE_SELECTION |

---

## 8. Method-level result

- n_a_pass = **0/3**
- n_b_pass = **0/3**
- n_a_and_b_pass = **0/3** (stability required ≥ 2/3)

Frozen method-level label:

**ADAPTIVITY_EVIDENCE_UNSTABLE_ACROSS_SEEDS**

In plain scientific prose:

> Under the conservative pre-registered §14A protocol, adaptive acquisition
> was not demonstrated for the final C4 method.

This failure did not result from threshold tuning or from poor diagnostic
performance: all thresholds were frozen before execution, and the diagnostic
results of the frozen pipeline are unchanged (see §11).

---

## 9. Behavioral observations

The no-selection trajectories showed deterministic oscillatory behavior,
particularly:

- **AMD3702**: repeated +32 / −32 navigation leading to truncation at 64
  steps without a successful SELECT (affected in all three models).
- **AMD2101**: one controlled-stratum failure in C4-S3 (R2).

Aggregate behavioral context (all 54 trajectories per model):

| Quantity | C4-S1 | C4-S2 | C4-S3 |
|---|---|---|---|
| mean n_steps | 7.5 | 8.5 | 7.5 |
| mean n_selected | 1.09 | 1.06 | 0.98 |
| mean n_unique_visited | 4.0 | 4.0 | 3.4 |
| total revisits | 119 | 164 | 191 |
| invalid STOP count | 0 | 10 | 0 |
| truncations | 3 | 4 | 4 |

---

## 10. Interpretation

> The controlled identical-start analysis showed substantial trajectory
> diversity for all three frozen C4 policies. However, a small number of
> deterministic zero-selection trajectories caused the pre-registered
> first-SELECT completeness and selected-relevance criteria to become
> non-evaluable. Consequently, under the conservative frozen protocol,
> adaptive acquisition and stable content-sensitive selection were not
> demonstrated.

Explicitly **not** claimed:

- adaptive acquisition proved;
- content-sensitive selection proved by §14A;
- adaptive stopping;
- superior diagnosis;
- TEST adaptivity;
- external generalization.

---

## 11. Relation to the main project results

The negative §14A result does **NOT** change the already frozen main TEST
result (`reports/05c_c10_final_test_results.md`, commit fb31953).

The supported main findings remain:

- successful DRL sequential OCT navigation;
- explicit B-scan SELECT/STOP policy;
- preserved diagnosis on the 21-volume held-out TEST cohort (21/21 for all
  three frozen replicates);
- mean InspectionRatio ≈ 0.84% (0.00836 ± 0.00061);
- ≈ 4.3 unique B-scans inspected per volume;
- ≈ 1.06 B-scans selected per volume;
- positive lesion-relevance advantage over selection-matched Random-K in the
  frozen final evaluation (+0.00469 ± 0.00092).

Central-1 and Random-M also achieved ceiling diagnostic performance on that
cohort; therefore **no diagnostic-superiority claim is made**.

What §14A adds: the efficient, diagnosis-preserving behavior of the frozen
policy cannot be attributed to demonstrated content-dependent adaptive
acquisition under the frozen controlled protocol. The policy is a learned
sequential navigation/selection policy with fixed-pattern elements;
"adaptive acquisition policy" wording remains **unavailable** for this
method in this experiment.

---

## 12. Limitations and future work

Policy robustness under all controlled starting positions is identified as a
limitation: deterministic oscillation on particular volume/start combinations
produced zero-selection trajectories that made the relevance criteria
non-evaluable under the conservative frozen rules.

Future work (NOT performed here; new experiments only):

- improved anti-oscillation mechanisms;
- stronger STOP/SELECT robustness;
- hierarchical action policies;
- different RL algorithms;
- external validation on another dataset/cohort.

None of these were run, and none may retroactively alter the frozen result.

---

## 13. Experimental closure

**ALL PLANNED EXPERIMENTS ARE NOW CLOSED.**

- Final TEST remains **CLOSED**.
- §14A remains **CLOSED** after its single official execution.
- No future rerun may replace the frozen result.
- Any future experiment must be clearly identified as new work and may not
  reuse the sealed-then-unsealed TEST result as a development signal.

---

## 14. Binding references

- `reports/05d_a0_adaptivity_protocol.md` (commit 0bbc550) — frozen protocol
- `src/evaluation/adaptivity_analysis.py` (commit f39fe1d) — audited
  implementation
- `results/5d_adaptivity/` — official artifacts (per-model results +
  `adaptivity_summary.json`)
- `reports/05c_c10_final_test_results.md` (commit fb31953) — frozen final
  TEST results (closed)

**END OF REPORT — FROZEN 2026-10-24**
