# Phase 5C-C7 — Final Method and One-Time TEST Evaluation Protocol

**Status: FROZEN, 2026-10-23**

This document freezes the final method and the exact TEST evaluation
procedure **before** `data/splits/test.csv` is read. **This protocol does NOT
authorize TEST access.** No TEST file was opened, parsed, counted, hashed,
summarized, or otherwise read during the writing of this document. No
training and no evaluation occurred in this phase.

## 1. Binding documents and commits

| Milestone | Commit |
|---|---|
| Phase 5C-B1 validation gates | `3243079` |
| Phase 5C-B2 reproducible infrastructure | `09a9f3e` |
| Phase 5C-B1 matched-baseline addendum | `12ac099` |
| Matched-baseline implementation | `d583f8a` |
| Phase 5C-C0 screening protocol | `a2f3af0` |
| Phase 5C-C4 Level-6 confirmation protocol | `898fe98` |

Binding documents: `reports/05c_b1_validation_gates.md`,
`reports/05c_b1_addendum_matched_baselines.md`,
`reports/05c_c0_reward_v2_screening_protocol.md`,
`reports/05c_c4_level6_confirmation_protocol.md`. None is modified by this
protocol.

## 2. Final configuration

The final Reward V2 configuration is frozen as **C4_step_high**:

```
reward_version = v2
w_clinical     = 1.0
w_lesion       = 2.0
step_cost      = 0.02
revisit_pen    = 0.05
w_terminal     = 1.0
invalid_pen    = 0.05
evidence_noise = 0.0
E_MIN          = 0.2   (fixed module constant)
max_steps      = 64
```

All RL hyperparameters remain those frozen in `a2f3af0` (lr 1e-4, gamma 0.99,
batch 64, buffer 50000, target sync 500, epsilon 1.0→0.05 ×0.9995, 5000
episodes, Double + Dueling DQN).

**Scientific basis:** C4_step_high has stable pairwise superiority over
C6_revisit_high (**3/3** fresh seeds) and C0_ref (**3/3** fresh seeds) under
the frozen Level-6 protocol; the decisive hierarchy level is **Level 4
InspectionRatio** on all fresh seeds. **No superior diagnostic accuracy is
claimed** — Level 6 showed no stable diagnostic-accuracy advantage.

## 3. Final TEST models — three fixed replicates

No single seed is chosen post-hoc. Exactly these three models are frozen:

| Model | Training seed | Checkpoint |
|---|---|---|
| **C4-S1** | 1 | `runs/5c_level6/C4_step_high/seed1/checkpoints/agent_ep3000.pt` |
| **C4-S2** | 2 | `runs/5c_level6/C4_step_high/seed2/checkpoints/agent_ep4500.pt` |
| **C4-S3** | 3 | `runs/5c_level6/C4_step_high/seed3/checkpoints/agent_ep4000.pt` |

All three files were verified to exist when this protocol was written. The
models are **not** retrained, **not** combined: no Q-network averaging, no
ensemble prediction, no majority voting. They are three independent
replicated realizations of the final frozen configuration.

### 3A. Binding model identities (frozen hashes)

Computed 2026-10-23 without any TEST access; these values are the binding
model identities:

| Model | Seed | Episode | Path | Size (bytes) | SHA-256 |
|---|---|---|---|---|---|
| C4-S1 | 1 | 3000 | `runs/5c_level6/C4_step_high/seed1/checkpoints/agent_ep3000.pt` | 5,376,401 | `7dd9c56958226430500f59d3efbb5c7498146a22a3754097f4b883ef9f5b7609` |
| C4-S2 | 2 | 4500 | `runs/5c_level6/C4_step_high/seed2/checkpoints/agent_ep4500.pt` | 5,376,401 | `cdd7844517dbfaf9603e8dc8745a347a86cc059af2d05305ce32c0bb70c28d00` |
| C4-S3 | 3 | 4000 | `runs/5c_level6/C4_step_high/seed3/checkpoints/agent_ep4000.pt` | 5,376,401 | `b4bc1724324a4f9e29519eb201d156763c291d2d705193223e8203677e0479ef` |

The future TEST evaluator must verify **expected path and expected SHA-256**
before loading each model. If any hash differs: **STOP BEFORE TEST
EVALUATION.** A checkpoint is never regenerated or replaced.

## 4. Why all three models go to TEST

Selecting one of seeds 1/2/3 after Level-6 validation would introduce another
unregistered model-selection decision. The final TEST evaluation therefore
preserves all three fresh confirmation replicates. Each model is evaluated
independently. Primary reporting includes per-seed metrics, the **mean**,
and the **standard deviation** across the three model seeds. The seed is a
model-training replicate, **NOT** an additional biological sample; TEST
volumes remain the biological/statistical units.

## 5. TEST split

The final split will be `data/splits/test.csv`. The eventual evaluator must
use **ALL rows** present in the frozen test split: no result-based
exclusions, no subsampling, no TEST-derived tuning.

## 6. TEST trajectory schedule

Frozen **before** TEST access, using the same evaluation semantics as the
frozen validation harness (`src/training/validation.py`):

- greedy policy (argmax Q), never mutating the agent's training epsilon;
- exactly **3 deterministic restarts per volume**;
- restart terminal probability vectors averaged within volume → **exactly
  one diagnostic prediction per model × volume**;
- continuous behavioral metrics aggregated restart → volume → cohort;
- the OCT **volume** is the statistical unit;
- zero-select invariant unchanged: an episode truncating with
  `n_selected == 0` produces no prediction and no fabricated diagnosis.

Frozen evaluation schedule seed: **test_eval_seed = 0**, independent of
training seeds 1/2/3. The implementation reuses the SAME
restart/start-position generation logic as validation
(`build_val_schedule`-equivalent), substituting only the explicitly
authorized TEST split. No new start-position semantics are invented.

## 7. No TEST checkpoint selection

The TEST evaluator loads ONLY C4-S1 ep3000, C4-S2 ep4500, C4-S3 ep4000. No
other C4 checkpoint may be evaluated for model selection; the 20-checkpoint
schedule is **not** run on TEST; no TEST-best checkpoint, no TEST-best seed,
no TEST-based alteration of coefficients, checkpoint, seed, reward, stopping
behavior, or thresholds.

## 8. Primary TEST diagnostic reporting

For EACH of the three fixed C4 models, as supported by the existing
classifier/evaluator:

- accuracy
- balanced accuracy
- AMD recall / sensitivity
- DME recall / sensitivity (per the existing label convention: label 0 = AMD,
  label 1 = DME — the convention is preserved, never silently redefined)
- specificity
- macro F1
- ROC-AUC from volume-level probabilities when mathematically defined
- confusion matrix
- diagnostic_complete

If a metric cannot be defined from the existing outputs, it is reported as
**undefined** — no replacement is invented. Across seeds: **mean ± SD** for
scalar model-level metrics. Seed × volume combinations are never treated as
independent biological samples.

## 9. Primary TEST efficiency reporting

Per fixed model, at volume level and cohort aggregate: n_unique_visited,
InspectionRatio, n_selected, SelectionRatio, n_steps, n_revisits, revisit
fraction, truncation fraction, invalid-STOP fraction, STOP behavior, and
lesion coverage where defined — with mean/median per the existing frozen
definitions. Across the three seeds: model-seed mean ± SD for scalar
summaries.

## 9A. TEST statistical uncertainty (pre-registered)

Frozen constants:

```
BOOTSTRAP_SEED = 44
N_BOOTSTRAP    = 10000
```

The resampling unit is the **TEST OCT VOLUME** — never restarts, never
seed × volume combinations. For each fixed C4 model separately, descriptive
**95% percentile bootstrap confidence intervals** are computed where
mathematically defined for primary volume-level scalar outcomes, including at
minimum:

- accuracy
- balanced accuracy
- InspectionRatio
- SelectionRatio

and lesion coverage / matched-baseline differences where defined. For
comparisons sharing the same TEST volumes (e.g. agent vs Random-M, agent vs
Central-1, agent vs Random-K bar), a **paired volume bootstrap** is used
where applicable. Across the three fixed model seeds, mean ± SD continues to
be reported as already frozen.

Bootstrap CIs are **descriptive uncertainty intervals**. They do NOT create
a new pass/fail gate, a new equivalence margin, or a new significance
threshold. A confidence interval containing zero is NOT proof of
equivalence. **No TEST-success criterion is invented.**

## 10. Central-1 fixed baseline

The already established deterministic Central-1 baseline is included on
TEST, using exactly the existing Phase-4 definition: **deterministic central
B-scan at index N//2** (`src/evaluation/single_scan_analysis.py:135-136`,
`central1()`). Central-1 is not redesigned after TEST access. Purpose:
diagnostic context, because Central-1 was the strong validation reference
(17/18 on validation).

## 11. A2 Random-K on TEST

For each fixed C4 model, the frozen selection-matched Random-K baseline is
computed with K = actual `n_selected` per restart, `BASELINE_SEED = 42`,
`N_BASELINE_DRAWS = 1000`, reproducing exactly the frozen A2 mathematics.
Report: agent selected-lesion coverage, Random-K coverage bar,
and coverage advantage = agent coverage − bar. No formula changes.

**Implementation safety (binding):** the committed validation
matched-baseline implementation (`d583f8a`, `src/training/baselines.py`) is
intentionally **VAL-only** and its `val.csv` safety guard must NOT be
weakened. The TEST A2/A3 computation therefore runs through a **dedicated
TEST baseline path**, preferably **`src/training/test_baselines.py`**, which:
explicitly requires basename `test.csv`; rejects `val.csv` and arbitrary
split filenames **before read**; reproduces exactly the frozen A2/A3
mathematics and aggregation; imports/reuses the frozen constants where safe
(`BASELINE_SEED = 42`, `RANDOM_POLICY_SEED = 43`, `N_BASELINE_DRAWS = 1000`);
does not change `src/training/baselines.py` or any A2/A3 formula; supports
only post-hoc analysis of explicitly supplied TEST traces; and never performs
checkpoint/model selection. Before real TEST access, synthetic tests must
demonstrate **numerical equivalence** between the VAL and TEST baseline
implementations on equivalent synthetic inputs, apart from split-name safety
behavior.

## 12. A3 Random-M on TEST

For each fixed C4 model, the frozen inspection-matched Random-M diagnostic
context is computed with M = actual `n_unique_visited` per restart, the same
frozen classifier, the same probability-mean aggregation,
`BASELINE_SEED = 42`, `N_BASELINE_DRAWS = 1000`, through the same dedicated
TEST baseline path (§11). Report: agent diagnostic
metrics, Random-M diagnostic accuracy/recalls as defined by the existing
tooling, and the agent − Random-M diagnostic difference. Because M is
matched by construction, **no InspectionRatio advantage over Random-M is
claimed**; the pool-all-inspected procedural asymmetry disclosure remains
binding.

## 13. Random-action reference on TEST

The TEST schedule has its own volumes and therefore its own
schedule-specific random-action reference, computed **ONCE** for the frozen
TEST schedule with `RANDOM_POLICY_SEED = 43` by the dedicated TEST baseline
path (§11) and reused for all three C4
models. It remains descriptive only and is never a gate.

## 14. Classifier

Exactly `checkpoints/classifier.pt`, expected MD5
`76b468f6c7690f2669bb39de64f77fcd`. Before TEST execution the actual MD5 is
recomputed; **if it differs, STOP**. No classifier retraining or fine-tuning.

## 15. TEST interpretation

The primary final scientific question is:

> Does the frozen C4 Reward-V2 procedure preserve useful diagnostic
> performance while inspecting/selecting a small fraction of the OCT volume
> on previously sealed TEST data?

The primary claim is NOT framed as "C4 improves diagnosis" — Level 6 showed
no stable diagnostic-accuracy advantage. The strongest validation-supported
hypothesis entering TEST is: **C4 preserves competitive diagnostic utility
with lower InspectionRatio.**

## 16. Revisit limitation (pre-registered)

Revisit behavior will be reported transparently, whether favorable or
unfavorable. Level-6 C4 representatives showed revisit warnings, including
severe warnings on some fresh seeds (pooled revisit fractions 0.333–0.568
vs the frozen random-action reference 0.1769). TEST revisit behavior must be
reported regardless of narrative impact. No new rejection threshold is
introduced.

## 17. Adaptivity claim

The controlled identical-start §14A adaptivity analysis has not been
completed. TEST evaluation under this protocol must NOT claim "adaptive
acquisition policy" unless a separately frozen and independently audited
§14A procedure is implemented first. Allowed terminology is limited to what
the frozen evidence supports: "learned sequential policy";
"content-sensitive selection" (if supported); "efficient inspection";
"selected-lesion relevance above matched random" (if reproduced on TEST).

## 18. One-time TEST principle

Once TEST is unsealed: no coefficient changes; no checkpoint changes; no
seed dropping; no retraining in response to TEST; no threshold adjustment;
no rerunning alternative configurations; no C0/C6 comparison for model
selection; no additional hyperparameter search. **All three fixed C4 models
are reported regardless of outcome. An unfavorable TEST result remains the
final result.**

## 19. TEST evaluator implementation requirement

Current validation tooling is intentionally val-only; that guard is not
weakened casually. After this protocol is reviewed and committed, a
dedicated, explicit TEST evaluation path is implemented as **two** modules:

- **`src/training/test_evaluation.py`** (trajectory evaluation), with
  dedicated tests;
- **`src/training/test_baselines.py`** (dedicated TEST matched-baseline
  path per §11) — the VAL-only guard of `src/training/baselines.py`
  (`d583f8a`) is **not** weakened or bypassed.

Requirements:

- each module explicitly requires basename `test.csv`; rejects `val.csv` and
  arbitrary split filenames **before reading**;
- reuses the frozen validation trajectory semantics (greedy, 3 restarts,
  volume-level aggregation, zero-select invariant);
- `test_baselines.py` reproduces exactly the frozen A2/A3 mathematics and
  aggregation and reuses the frozen constants (`BASELINE_SEED = 42`,
  `RANDOM_POLICY_SEED = 43`, `N_BASELINE_DRAWS = 1000`) where safe, without
  changing `src/training/baselines.py`;
- the TEST random-action reference is computed once for the frozen TEST
  schedule (§13);
- verifies each model's **expected path and SHA-256** (§3A) before loading;
  any mismatch stops evaluation before TEST access;
- evaluates one explicitly supplied checkpoint at a time;
- never performs checkpoint selection, never trains, never mutates epsilon;
- writes trace and summary artifacts;
- supports the three fixed C4 checkpoints only through explicit caller
  inputs;
- exposes enough output for A2/A3 matched baselines.

Neither module is implemented in the present protocol-writing task.

## 20. Pre-TEST implementation audit

Before TEST is read, **both** modules (`src/training/test_evaluation.py` and
`src/training/test_baselines.py`) must receive: unit tests, synthetic split
tests, rejection tests, synthetic numerical-equivalence tests between the VAL
and TEST baseline implementations on equivalent synthetic inputs (apart from
split-name safety behavior), **no real TEST execution**, and an
independent read-only compliance audit. Only after that audit passes may
TEST be unsealed — once.

## 21. Pre-registered TEST output structure

Eventual outputs under `results/final_test/` with separate, distinguishable
artifacts for `C4_seed1_ep3000`, `C4_seed2_ep4500`, `C4_seed3_ep4000`, plus
`central1/`, `matched_baselines/`, and `final_test_summary.json` (exact
filenames are implementation details; the three model seeds' artifacts must
remain distinguishable). No overwrite of validation/screening artifacts.

## 22. Final decision status

- **FINAL CONFIGURATION:** C4_step_high (w_lesion 2.0, step_cost 0.02,
  revisit_pen 0.05)
- **FINAL MODEL REPLICATES:** seed1 ep3000, seed2 ep4500, seed3 ep4000
- **FORMAL TEST REPORT:** all three models independently
- **PRIMARY ACROSS-SEED SUMMARY:** mean ± SD across the three fixed model
  replicates
- **NO TEST-BASED MODEL SELECTION.**

## 23. TEST remains sealed

This document does NOT authorize TEST access. `data/splits/test.csv` was not
read before, during, or after writing this protocol. The TEST evaluator is
not yet implemented. TEST has not been run.

## 24. Status

**FROZEN — FINAL METHOD LOCKED. NEXT: implement `test_evaluation.py` +
tests + independent audit, THEN one-time TEST unsealing — each step on
explicit approval only.**
