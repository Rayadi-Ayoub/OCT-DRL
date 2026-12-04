# V2 (Patient-Clean Rebuild) — Final Method and One-Time TEST Evaluation Protocol

**Status: FROZEN, 2026-10-25**

This document freezes the final V2 method and the exact TEST evaluation
procedure **before** `data/splits/v2/test.csv` is read. **This protocol does
NOT authorize TEST access.** No TEST file (neither `data/splits/v2/test.csv`
nor the legacy `data/splits/test.csv`) was opened, parsed, counted, hashed,
summarized, or otherwise read during the writing of this document. No
training and no evaluation occurred in this phase. It mirrors the discipline
of the V1-era `reports/05c_c7_final_test_protocol.md` (whose TEST lifecycle
closed in `reports/05c_c10_final_test_results.md`); this is a **new, separate
experiment** on the rebuilt V2 cohort and does not alter any V1 artifact.

## 1. Binding documents

- `reports/v2_reward_design.md` — Reward V3 normative mathematics (§1),
  screening matrix (§3), pre-registered selection rules (§4), and the
  ratified Amendment A2 ceiling-relative gates and finalist set (§8).
- `reports/v2_provenance.md` — eye-level grouping verdict: the V2 split is
  **case/eye-level clean, not strictly patient-level clean** (§6 therein).
- `reports/v2_patient_split_audit.md` — V2 split construction and the V1→V2
  leakage correction.
- `results/v2_patient_clean/analysis/finalist_gates.json` — finalist
  multi-seed evidence and the γ-selection record.
- `results/v2_patient_clean/analysis/dqn_family_gates.json` — DQN-family
  ablation at frozen R12 coefficients.

None of these is modified by this protocol.

## 2. Frozen method identity

**Architecture:** Dueling Double DQN (dueling + double confirmed by the
DQN-family ablation; see `reports/v2_methodology.md` §g).

**Reward: Reward V3 = R12 coefficients** (exactly as recorded in
`results/v2_patient_clean/systems/failure_analysis_v2.json:metadata.frozen_system`
and `.../latency_v2.json:frozen_artifacts.env_kwargs`):

```
w_clinical  = 1.0     (anchor; per-scan signed evidence ℓ_i = log(C·p_true(z_i)))
w_lesion    = 5.0     (γ-exact PBRS on normalized burden coverage)
beta        = 0.05    (evidence-count bonus per novel SELECT)
step_cost   = 0.01    (per budget-consuming step)
revisit_pen = 0.05    (escalating: −μ·c_t, c_t = visit count)
w_term_q    = 1.0     (anchor; pooled terminal decision quality)
kappa       = 0.03    (terminal evidence cost per selected scan)
trunc_pen   = 2.0     (P_trunc; truncation = STOP-terminal at same evidence − 2.0)
invalid_pen = 0.05    (invalid STOP: no termination, budget consumed)
gamma       = 0.99    (learning targets only; returns reported undiscounted)
max_steps   = 64
```

**Mechanics:** immediate-reversal action masking (amendment 7) at train and
eval; **forced classification at truncation** (every truncated episode yields
a scored prediction; the A1 incomplete-cohort denominator rule is inherently
preserved); bootstrap-correct replay targets for truncated transitions
(Pardo et al. 2018 time-limit semantics).

## 3. Frozen TEST models — three equal replicates

No seed is selected post-hoc. Exactly these three checkpoints are frozen
(paths verified to exist when this protocol was written):

| Model | Seed | Checkpoint | Size (bytes) | SHA-256 |
|---|---|---|---|---|
| **R12-S0** | 0 | `runs/v2_patient_clean/R12_lesion5_ptrunc2_gamma099/seed0/checkpoints/agent_final.pt` | 5,376,675 | `38af8d8affa390d5883dd8a9d70ee2fc2f7dbd4078320219f65d2447f1d7d10d` |
| **R12-S1** | 1 | `runs/v2_patient_clean/R12_lesion5_ptrunc2_gamma099/seed1/checkpoints/agent_final.pt` | 5,376,675 | `c6253eb3a7c6f51115c241ccfb7789107bbfdb3eef6ded095c66a2608328d85e` |
| **R12-S2** | 2 | `runs/v2_patient_clean/R12_lesion5_ptrunc2_gamma099/seed2/checkpoints/agent_final.pt` | 5,376,675 | `e49c187b5c4aa60113f45ab212e3079559c10872aa8c368723263483c53b1a56` |

The hashes above were computed directly from the files on 2026-10-25 without
any TEST access, and match the values already recorded in
`results/v2_patient_clean/systems/latency_v2.json` and
`.../robustness_v2.json`. The future TEST evaluator must verify **expected
path and expected SHA-256** before loading each model; any mismatch:
**STOP BEFORE TEST EVALUATION.** The three models are not retrained, not
combined, not ensemble-voted; they are three independent replicated
realizations of the frozen configuration. The seed is a model-training
replicate, **NOT** a biological sample.

**Frozen probe classifier:** `checkpoints/v2/classifier.pt`, expected MD5
`9fd5392341f14204cb4a7b10e7047af9` (recomputed and confirmed on 2026-10-25;
identical to the hash recorded in every V2 artifact). Recompute before TEST
execution; **if it differs, STOP.** No probe retraining or recalibration.
**Frozen embeddings:** `data/embeddings_v2/` (verified present).

## 4. The sealed cohort

The final split is `data/splits/v2/test.csv` = **21 labeled volumes
(13 AMD / 8 DME)** — composition as recorded in
`reports/v2_patient_split_audit.md` (split table: 32 test volumes total,
21 labeled 13/8, 11 unlabeled), written from split identity columns only.
The cohort is **case/eye-level clean**: the split unit is the case key =
one eye; all same-eye repeat scans are co-split. **Provenance caveat
(binding disclosure, per `reports/v2_provenance.md` §6):** the ~135 case
keys correspond to ≈ 120 true patients; ~16 fellow-eye pairs exist in the
source dataset and cannot be identified from the release, so an expected
~8 unidentifiable fellow-eye pairs straddle the V2 splits. The TEST cohort
is therefore eye-level clean, not strictly patient-level clean, and every
downstream claim inherits this limitation.

The evaluator must use **ALL labeled rows** of the frozen test split: no
result-based exclusions, no subsampling, no TEST-derived tuning. Unlabeled
TEST volumes may be used at most for navigation-level evaluation, never for
coverage or diagnostic metrics (Reward V3 design §5-R4 carries to TEST).

## 5. What will be computed ONCE at unseal

For EACH of the three fixed models independently, then as a 3-seed
mean ± SD summary (volume = statistical unit; seed × volume is never a
biological sample):

1. **Diagnostic metrics:** accuracy, ROC-AUC (from volume-level
   probabilities where defined), macro F1, per-class recall (label 0 = AMD,
   label 1 = DME — convention preserved, never silently redefined),
   specificity, balanced accuracy, confusion matrix, calibration
   (ECE, 10-bin, and Brier — both full-vector and predicted-class forms as
   in `results/v2_patient_clean/systems/failure_analysis_v2.json`),
   `diagnostic_complete`. Undefined metrics are reported as **undefined** —
   no replacement is invented.
2. **Navigation metrics:** n_unique_visited, n_selected, InspectionRatio,
   SelectionRatio, n_revisits and revisit rate, truncation rate, valid-STOP
   rate, invalid-STOP rate, premature-STOP share (valid STOP with
   n_selected < 2), stop-step/stop-position normalization, duplicate-SELECT
   share, zero-selection episodes — per the frozen definitions in
   `results/v2_patient_clean/navigation/navigation_metrics.json`.
3. **Lesion coverage + matched Random-K reference:** selected burden-mass
   coverage per restart, with the selection-matched Random-K bar at
   K = actual n_selected per restart, `BASELINE_SEED = 42`,
   `N_BASELINE_DRAWS = 1000`; report coverage, bar, and advantage
   (agent − bar). No formula changes from the validation-time matched
   baseline mathematics.
4. **All budget-curve baselines** at K ∈ {1, 2, 5, 10, 20, 40}, recomputed
   on the TEST cohort with the frozen probe: `full_volume` (dense ceiling),
   `random_k` (1000 seeded draws), `uniform_k` (Uniform-1 == Central-1,
   asserted), `central_k` (contiguous block at N//2), `probe_topk` (and the
   p_AMD-ranked sensitivity variant), **`ORACLE_burden_topk` — labeled
   NEVER-DEPLOYABLE** (ground-truth burden ranking; an evaluation-only
   upper bound, never a deployable comparator), and **`attention_mil` top-K**
   (gated-attention MIL, Ilse et al. 2018; trained on V2 train only, fixed
   200-epoch budget, no val-based checkpoint selection — already frozen in
   `results/v2_patient_clean/baselines/attention_mil_summary.json`; TEST
   evaluation applies the frozen MIL weights, no retraining on any TEST
   signal). DRL prefix-at-K curves replay the frozen TEST trajectories with
   the validation-verified replay logic.
5. **Uncertainty:** case-key-clustered bootstrap 95% percentile CIs,
   10000 draws, `BOOTSTRAP_SEED = 44`, resampling unit = case key (eye) —
   never volume/restart/seed×volume — with the fellow-eye caveat of §4.
   Descriptive only: **no TEST pass/fail gate, no equivalence margin, no
   significance threshold is created by a CI.** Paired key-level bootstrap
   for same-cohort method comparisons.
6. **Failure-mode frequencies:** the frozen taxonomy of
   `results/v2_patient_clean/systems/failure_analysis_v2.json`
   (wrong-AMD / wrong-DME prediction, low-confidence, premature STOP,
   zero-selection, very-low-coverage, excessive navigation, repeated
   revisits, oscillation/short-period cycles) recomputed on TEST traces.
7. **Systems evaluation:** TEST-cohort latency, 10 warmup + 30 measured
   runs per (method, volume) as in `results/v2_patient_clean/systems/latency_v2.json`
   (the Phase-6 deviation to 30 runs is carried and re-stated at TEST time).

## 6. The audit log

At unseal time, before any TEST computation, the evaluator creates
**`data/splits/v2/TEST_ACCESS_LOG.md`** (verified absent on 2026-10-25)
recording: date/time of the single access, purpose (one-time frozen final
evaluation under this protocol), operator, and the identity checks that
passed (checkpoint paths + SHA-256 ×3, probe MD5). Every subsequent TEST
read, if any tooling requires one, appends to the same log. The log is the
authoritative record that TEST was unsealed **once**.

## 7. Decision freeze

Once TEST is unsealed: **no** coefficient changes; **no** checkpoint
changes; **no** seed dropping; **no** retraining in response to TEST; **no**
threshold adjustment (diagnostic, coverage, or gate); **no** rerunning of
alternative configurations (R11/R6, DQN-family variants) for model
selection; **no** additional hyperparameter search. **All three fixed R12
models are reported regardless of outcome. A negative or mixed TEST result
stands as the final result.**

**Power honesty (pre-registered):** the 21-volume TEST cohort yields Wilson
95% CI half-widths of roughly **±15 percentage points** (computed: ±0.133 at
p̂ = 0.9, ±0.164 at p̂ = 0.8, ±0.187 at p̂ = 2/3, ±0.197 at p̂ = 0.5;
consistent with the ±13–17pp range pre-registered in
`reports/v2_reward_design.md` §4). Accordingly **no point-estimate claims**
(e.g. "test accuracy is X") are permitted; all TEST diagnostic statements
are interval statements with the n = 21 power limitation stated alongside.

## 8. Validation-state summary (for honest val→test comparison)

So the reader can compare validation to the eventual TEST outcome without
narrative drift, the frozen validation state is recorded here (all numbers
validation-only; sources cited per row):

| Quantity | Value | Source artifact |
|---|---|---|
| R12 per-seed val accuracy | seed0 **12/18**, seed1 **16/18**, seed2 **13/18** | `results/v2_patient_clean/baselines/budget_curves_summary.json:verification.drl_full_accuracy_matches_frozen` |
| Dense pooled probe ceiling (val) | **12/18** (0.667) | same file, `verification.full_volume_acc` |
| Central-1 (val) | **11/18** (0.611) | same file, `verification.central1_acc` |
| Attention-MIL bag-level (val) | **15–16/18** (0.833 / 0.889 / 0.833 per seed) | `results/v2_patient_clean/baselines/attention_mil_summary.json:bag_level_val` |
| DRL coverage advantage over matched Random-K | **+0.0035 / +0.0045 / +0.0048** per seed | `results/v2_patient_clean/analysis/finalist_gates.json` |
| Premature-STOP share of episodes (pooled) | **6.8%** (0.0679) | `results/v2_patient_clean/navigation/navigation_metrics.json:pooled` |
| Truncation rate (pooled) | **31.5%** (0.3148) | same |
| ECE (10-bin, val volume predictions) | **0.162** | `results/v2_patient_clean/systems/failure_analysis_v2.json:calibration` |

## 9. Explicitly forbidden claims

Regardless of the TEST outcome, the following claims are **forbidden** in
any document derived from this experiment:

1. **Diagnostic superiority** — of the DRL policy over any baseline
   (Central-1, Random-K/M, uniform-K, probe-topK, MIL) or over the dense
   ceiling. Validation showed the MIL and even uniform/central references
   at or above the DRL operating point; the V1 TEST lesson (ceiling effect)
   stands as a warning.
2. **Clinical utility** — no statement that the method is clinically
   useful, deployable, or near deployment. n = 21 (test) / n = 18 (val)
   precludes it; ORACLE_burden_topk is never deployable and never evidence
   of deployability.
3. **"Adaptive acquisition" formally proven** — the controlled
   identical-start adaptivity analysis is not a completed formal proof;
   allowed terminology remains "learned sequential policy",
   "content-sensitive selection" (if TEST reproduces it), "efficient
   inspection", "selected-lesion relevance above matched random" (if
   reproduced).
4. **Patient-level cleanliness beyond the eye-level disclosure** — the
   cohort is case/eye-level clean with an expected ~8 unidentifiable
   fellow-eye straddle pairs (`reports/v2_provenance.md`); no "strictly
   patient-level" or "leakage-free" phrasing without that caveat attached.

## 10. Status

**FROZEN — V2 FINAL METHOD LOCKED.** TEST remains sealed; this document does
NOT authorize TEST access. Next steps, each on explicit approval only:
implement/audit the TEST evaluation path (reusing the frozen validation
semantics; TEST-split guard analogous to the V1 `test_evaluation.py` /
`test_baselines.py` pattern of `reports/05c_c7_final_test_protocol.md` §19),
then one-time unseal with `data/splits/v2/TEST_ACCESS_LOG.md` created at
first access.
