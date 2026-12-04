# Phase 5C-C0 — Reward V2 Screening Protocol

**Status: FROZEN, 2026-10-23**

Pre-registered coefficient-screening protocol for Reward V2. This document is
frozen **before** C0_ref or any other real Reward V2 training run. No real
Reward V2 screening result has been observed at freeze time.

## 1. Binding commits and documents

| Milestone | Commit |
|---|---|
| Phase 5C-B1 validation gates and selection protocol | `3243079` |
| Phase 5C-B2 reproducible training/validation infrastructure | `09a9f3e` |
| Phase 5C-B1 matched-baseline addendum (A1–A4) | `12ac099` |
| Matched validation baseline implementation | `d583f8a` |
| Reward V2 implementation | `5b2fdfd` |

Binding documents:

- `reports/05c_b1_validation_gates.md` (frozen B1 gates and Level 1–6
  hierarchy)
- `reports/05c_b1_addendum_matched_baselines.md` (frozen A1–A4)
- `reports/05c_b2_reproducible_training_infrastructure.md`

This protocol changes none of them. It freezes the screening matrix and
execution protocol only.

## 2. Scientific purpose

This is a **pre-registered coefficient-screening experiment** for Reward V2.
The scientific question is **not** simply classification accuracy. The
screening studies whether the Reward V2 coefficients produce a policy that
preserves useful diagnosis while encouraging clinically relevant selection
and efficient OCT inspection.

The matrix below is frozen **before results**. No configuration may be added,
removed, or changed after observing screening outcomes.

## 3. Frozen screening matrix (exactly 8 configurations)

| Config | w_lesion (β) | step_cost (λ) | revisit_pen (μ) |
|---|---|---|---|
| **C0_ref** | 2.0 | 0.01 | 0.05 |
| **C1_beta_low** | 1.0 | 0.01 | 0.05 |
| **C2_beta_high** | 5.0 | 0.01 | 0.05 |
| **C3_step_low** | 2.0 | 0.005 | 0.05 |
| **C4_step_high** | 2.0 | 0.02 | 0.05 |
| **C5_revisit_low** | 2.0 | 0.01 | 0.02 |
| **C6_revisit_high** | 2.0 | 0.01 | 0.10 |
| **C7_interaction** | 5.0 | 0.005 | 0.05 |

OFAT-style design around the design defaults (C0_ref): C1/C2 vary β only;
C3/C4 vary λ only; C5/C6 vary μ only.

**C7_interaction is the FINAL corrected interaction: strong lesion incentive
(β=5) × cheap exploration (λ=0.005).** The earlier pairing β=5 × λ=0.02 was
rejected during the pre-screening audit (break-even analysis placed it in a
noise-dominated regime where a null result would be uninterpretable) and must
NOT be restored.

## 4. Other Reward V2 values — frozen for all 8 configurations

```
reward_version = v2
w_clinical     = 1.0
w_terminal     = 1.0
invalid_pen    = 0.05
evidence_noise = 0.0
E_MIN          = 0.2   (fixed module constant, not tunable)
max_steps      = 64
```

Only `w_lesion`, `step_cost`, `revisit_pen` vary, per the matrix.

## 5. RL hyperparameters — frozen for all configurations

Historical/B2 values, not tuned during screening:

```
learning_rate   = 1e-4
gamma           = 0.99
batch_size      = 64
replay_buffer   = 50000
target_sync     = 500 gradient steps
epsilon_start   = 1.0
epsilon_min     = 0.05
epsilon_decay   = 0.9995 per gradient update
episodes        = 5000
Double DQN      = true
Dueling DQN     = true
```

## 6. Screening seeds

- **training seed = 0** for ALL 8 screening configurations. The screening
  comparison is therefore paired on the fixed exogenous seed.
- **val_seed = 0** for every screening configuration. The validation schedule
  (volumes × restarts × start positions) is identical between
  configurations and independent of the training seed.
- Multiple training seeds are NOT run during this screening stage. The later
  finalist stage uses multiple seeds according to frozen B1 (Level 6).

## 7. Device

Official Phase 5C-C screening runs are pinned to **`--device cpu`**.

Reason: the pre-screening technical audit identified a CUDA
feature/classifier device mismatch in the current implementation. The
methodology does NOT require GPU execution because the RL agent operates on
cached 512-D B-scan embeddings. The environment/classifier implementation is
NOT modified in this phase merely to enable GPU. CPU execution also avoids
introducing unregistered CUDA nondeterminism into the frozen screening.

## 8. Validation

Frozen for every run:

```
--validate
--val-split data/splits/val.csv
--val-seed 0
--val-every 250
```

Validation consists of **18 validation volumes × 3 deterministic restarts
per volume**, greedy policy, at episodes 250, 500, …, 5000 (the final
episode is not evaluated twice). The OCT **volume remains the statistical
unit**: the 54 restart episodes are NOT 54 biological samples; diagnostic
predictions and diagnostic gates operate at volume level (3 restart
probability vectors → mean → one prediction per volume).

## 9. A1 incomplete-cohort rule (binding addendum `12ac099`)

- `diagnostic_complete == False` → **automatic Level-1 failure**.
- Diagnostic gate denominators remain **accuracy /18, AMD recall /12,
  DME recall /6**.
- Unevaluable volumes never disappear from the denominator; a volume with no
  valid diagnostic restart counts as incorrect.
- No fabricated predictions; zero-select semantics unchanged.
- Subset accuracy, if reported, is descriptive and explicitly
  non-gate-bearing.

## 10. Matched baselines (methodology `12ac099`, implementation `d583f8a`)

Screening evaluation uses the frozen validation-only baseline tooling
(`src/training/baselines.py`):

- **A2 — selection-matched Random-K.** Matching primitive K = `n_selected`
  per restart; 1,000 draws, uniform without replacement from actual N_v;
  restart → volume → cohort aggregation. Result: `random_k_coverage_bar` —
  the **sole** selected-lesion §10/§12 coverage bar.
- **A3 — inspection-matched Random-M.** Matching primitive M =
  `n_unique_visited` per restart; 1,000 draws of M slices; ALL M inspected
  embeddings pooled for the frozen diagnostic probe; probability-mean
  aggregation (never majority vote); full /18, /12, /6 denominators. This is
  the inspection-budget reference. Lower InspectionRatio versus A3 is NOT an
  advantage (matched by construction). The rejected two-stage M→K sampler is
  NOT used or described as an option.
- **Random-action revisit reference:** uniform over all 8 environment actions
  {−32, −8, −1, +1, +8, +32, SELECT, STOP}, exact frozen validation schedule,
  descriptive only; does not alter the frozen revisit thresholds
  (> 0.20 warning, > 1/3 severe).

Frozen constants:

```
BASELINE_SEED      = 42
RANDOM_POLICY_SEED = 43
N_BASELINE_DRAWS   = 1000
```

## 11. Frozen B1 decision hierarchy (reference, not redefinition)

The binding hierarchy is `reports/05c_b1_validation_gates.md` §15, applied
lexicographically with no scalar weighted score:

- **Level 1 — validity / diagnostic acceptability (kill, no ranking):**
  accuracy ≥ 15/18 (§4); class-collapse constraints — AMD recall ≥ 6/12,
  DME recall ≥ 3/6, |recall gap| ≤ 0.50, predicted-class count ≥ 2/18 per
  class (§5); truncation ≤ 0.50 and invalid-STOP ≤ 5% (§8, heuristic);
  scripted-collapse rejection (§11); zero-coverage floor (§12); composite
  degeneracy rule (§10); **plus the A1 incomplete-cohort rule** (`12ac099`).
- **Level 2 — diagnostic competitiveness (rank):** ≥ 16/18, i.e. within one
  volume of Central-1 (17/18 = 0.944) (§6).
- **Level 3 — selected-lesion relevance (rank):** higher mean coverage within
  similarity classes; advantage counts only above the selection-matched
  Random-K bar (§12, A2).
- **Level 4 — inspection efficiency (rank):** lower mean InspectionRatio
  within similarity classes, contextualized by the inspection-matched
  Random-M baseline; §13 1-volume trade guard (never trade > 1/18 accuracy
  for inspection savings).
- **Level 5 — selection efficiency (rank):** lower n_selected /
  SelectionRatio / n_selected-per-max_steps; no hard threshold.
- **Level 6 — seed stability (confirm):** finalists on 3 seeds; an advantage
  present in < 2 of 3 seeds is reported as unstable, not selected.

This protocol invents no new gate and alters no B1 threshold.

## 12. Adaptivity-claim restriction (addendum A4)

§14A adaptivity claims remain **DISABLED** during this screening stage, until
the controlled identical-start evaluation schedule required by frozen B1 is
implemented and tested. Training and screening may proceed, but this stage
may NOT claim "adaptive acquisition policy" based only on ordinary
validation trajectories. §14B remains governed by its already frozen
matched-random protocol.

## 13. Screening budget

- Maximum screening configurations: **8** — exactly C0–C7. **No C8. No C9.**
- **No second manual coefficient-tuning round** after seeing outcomes.
- Maximum finalists after screening: **3**, later undergoing the frozen
  multi-seed confirmation protocol (Level 6).
- **"No valid configuration" is an acceptable scientific outcome.**
- **"Coefficient-insensitive" is an acceptable scientific outcome.**

## 14. Checkpoint selection — existing frozen rule (stated, not invented)

The frozen rule is B1 §16 (`reports/05c_b1_validation_gates.md:253-255`):

> "**Fixed validation schedule:** val evaluation every 250 training episodes
> + final; no ad-hoc val evals; checkpoint selection uses the same
> hierarchy and is counted in the val-touch budget."

Direct consequences:

- The decision-bearing checkpoint of a configuration is **not** restricted
  to the final episode-5000 checkpoint. Candidates are exactly the
  checkpoints at the **20 scheduled validation events** (episodes 250, 500,
  …, 5000; the final coincides with episode 5000 and is not duplicated).
  "No ad-hoc val evals" forbids evaluating any other checkpoint.
- Selection among candidate checkpoints is counted in the val-touch budget
  as the frozen clause states. (B1 defines this budget qualitatively — the
  fixed schedule plus checkpoint selection counted against it; no numeric
  cap is frozen, and none is invented here.)

**Phase applicability clarification (not a new gate):** during Phase 5C-C
screening, exactly one training seed (seed = 0) exists per configuration,
and the scheduled checkpoint candidates remain exactly episodes 250, 500,
…, 5000. Checkpoint selection within each screening run therefore uses the
applicable frozen hierarchy **Levels 1–5**. **Level 6 is NOT a
checkpoint-ranking criterion during single-seed screening**, because Level 6
requires the later 3-seed finalist confirmation; after screening chooses at
most 3 finalists, Level 6 evaluates cross-seed stability according to frozen
B1. No Level 1–5 threshold or rule is altered by this clarification.

## 15. Baseline-evaluation timing — entailed by the frozen rule

No frozen document fixes baseline timing in words, but the timing is
uniquely entailed by the frozen checkpoint-selection clause above:

- Level 3 requires the A2 Random-K bar and Level 4 requires the A3 Random-M
  context **for the checkpoint being compared**. Since every scheduled
  checkpoint may participate in selection (§14), A2 Random-K and A3 Random-M
  are evaluated **from the saved traces of every scheduled checkpoint that
  may participate in checkpoint selection**. They are checkpoint-specific
  because K = `n_selected` and M = `n_unique_visited` depend on the learned
  checkpoint trajectories.
- **Post-hoc, not online:** A2/A3 may be computed post-hoc from the saved
  validation traces after training. "Every scheduled event" means every
  candidate event must have its required baseline quantities **available
  before checkpoint/configuration selection** — not that baseline evaluation
  feeds back into training online.
- **The §9 uniform-random-action revisit reference is NOT
  checkpoint-specific.** It depends only on the frozen validation schedule,
  existing environment semantics, and RANDOM_POLICY_SEED = 43 — not on any
  trained checkpoint. Therefore it is computed **once** for the frozen
  validation schedule and that identical reference is **reused for all
  checkpoints and all C0–C7 configurations**; it is not rerun per checkpoint
  except to reproduce/verify the deterministic reference. Its role remains
  descriptive only.
- Computing baselines for a Level-1-failed checkpoint has **no effect** on
  any decision: A2/A3 are deterministic post-hoc functions of the saved
  traces plus the frozen constants, and the random-action reference involves
  no trained policy. Baseline computation adds **no agent validation
  episodes** beyond the frozen schedule.
- This is "another already-frozen rule" by entailment, not a new choice:
  the alternatives (final-checkpoint-only or finalist-only baselines) would
  make the frozen checkpoint-selection clause inexecutable at Levels 3–4.

## 16. Official command template

Verified against the current argparse of `src/training/train_rl.py`
(flags confirmed at lines 60–92). Exactly one run per configuration:

```
python -m src.training.train_rl \
    --reward-version v2 \
    --seed 0 \
    --device cpu \
    --w-lesion <BETA> \
    --step-cost <LAMBDA> \
    --revisit-pen <MU> \
    --validate \
    --val-split data/splits/val.csv \
    --val-seed 0 \
    --val-every 250 \
    --run-dir runs/5c_screening/<CONFIG_NAME>
```

with `<BETA> <LAMBDA> <MU>` from the §3 matrix and `<CONFIG_NAME>` from §17.
All other flags keep their B2 defaults (episodes 5000, max-steps 64, double,
dueling, w-clinical 1.0, w-terminal 1.0, invalid-pen 0.05,
evidence-noise 0.0).

## 17. Run-directory mapping and safety

Each configuration uses a distinct run directory:

```
runs/5c_screening/C0_ref
runs/5c_screening/C1_beta_low
runs/5c_screening/C2_beta_high
runs/5c_screening/C3_step_low
runs/5c_screening/C4_step_high
runs/5c_screening/C5_revisit_low
runs/5c_screening/C6_revisit_high
runs/5c_screening/C7_interaction
```

- No two configurations may reuse the same run directory.
- **No existing official run directory may be silently reused or
  overwritten.** The current implementation creates run directories with
  `exist_ok=True` and appends to `val_history.jsonl`
  (`src/training/train_rl.py:137,201`), so there is no code-level collision
  guard; the frozen procedural rule is therefore: **verify the run directory
  does not exist before launch.** If it exists, STOP — do not launch.
  (No code modification is made in this phase.)
- Numbered per-run checkpoints keep historical `checkpoints/agent.pt` and
  `checkpoints/agent_noisy.pt` untouched.

## 18. C0-first technical sanity check

Frozen execution order: **C0_ref runs FIRST, alone.** After C0 completes, a
technical sanity check must pass before launching C1–C7.

This check is NOT permission to tune coefficients. It verifies only:

- expected artifacts exist (`run_config.json`, `val_history.jsonl`,
  `val_traces_epXXXX.jsonl`, `checkpoints/agent_epXXXX.pt`,
  `checkpoints/agent_final.pt`);
- expected validation events exist (episodes 250, 500, …, 5000; no duplicate
  final validation);
- metrics are finite (no NaN/Inf); reward components logged;
- validation covered all 18 volumes × 3 restarts;
- `diagnostic_complete` behavior correct;
- baseline tooling runs correctly on the saved traces; Random-K / Random-M /
  random-action outputs produced per the frozen schema;
- classifier path + computed MD5 recorded correctly;
- `run_config.json` coefficients match the C0 matrix row;
- checkpoint metadata correct (seed, val_seed, reward_version, episode);
- no TEST access occurred; no file/output corruption.

If C0 reveals an **implementation bug**: STOP; fix and re-audit the
implementation before continuing.

If C0 merely performs poorly scientifically: **do NOT alter the matrix** —
continue per this frozen protocol. C0 results must NOT be used to invent
C8/C9 or to change C1–C7.

## 19. C1–C7 execution

Only after the C0 technical sanity check passes, run C1–C7 unchanged. Do not
alter coefficients, training seed, validation seed, episodes, RL
hyperparameters, frozen Reward V2 values, validation cadence, baseline
constants, or gate thresholds based on C0 performance.

## 20. TEST sealing

TEST remains completely sealed throughout Phase 5C-C. Forbidden:
`data/splits/test.csv`, test predictions, test metrics, test-derived
summaries, mixed artifacts exposing test values. No configuration selection,
checkpoint selection, or finalist selection may use TEST.

## 21. Statement of pre-registration

**No real Reward V2 screening has occurred yet.** This document freezes the
screening matrix and execution protocol before any C0–C7 run. No
configuration may be added, removed, or changed after observing screening
outcomes.

## 22. Status

**FROZEN — READY FOR C0_ref ON EXPLICIT APPROVAL ONLY.**

This protocol authorizes no training by itself. It does not claim Reward V2
efficacy, adaptive acquisition, or any clinical result.
