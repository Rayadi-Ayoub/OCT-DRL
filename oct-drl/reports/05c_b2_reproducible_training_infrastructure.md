# Phase 5C-B2 — Reproducible Training Infrastructure (2026-10-22)

## 1. Status and scope

Phase 5C-B2 implements the **reproducible training/validation
infrastructure** required for Phase 5C Reward V2 experiments. It is
infrastructure only:

- **no real Reward V2 training or tuning was performed**;
- **no finalist or model selection was performed**;
- **the TEST split remained completely sealed** (never read, never
  referenced, never evaluated);
- the **Phase 5C-B1 validation-gate protocol remains frozen and unchanged**
  (freeze commit `3243079` — "Phase 5C-B1: freeze validation gates and
  selection protocol"; no gate, threshold, or rule was touched);
- Reward V2 itself (Phase 5A design / 5B implementation) was not modified.

## 2. Files changed

| file | change | role |
|---|---|---|
| `src/agents/dqn_agent.py` | modified | independent seeded RNG streams; extended checkpoint save; backward-compatible checkpoint load |
| `src/env/oct_navigation_env.py` | modified | optional `options["start_pos"]` explicit episode start (additive) |
| `src/training/validation.py` | **new** | deterministic validation-only harness (val.csv only, volume-level statistics) |
| `src/training/train_rl.py` | modified | CLI for reward version/seeds/run-dir/validation; seeding; scheduled validation; run artifacts |
| `tests/test_training_infrastructure.py` | **new** | 21 hermetic tests for all of the above |
| `reports/05c_b2_reproducible_training_infrastructure.md` | **new** | this document |

No other files were changed. The five pre-existing unrelated untracked paths
(dataset staging dir, download manifest, requirements-lock, two results
backups) are not part of B2 and are not included.

## 3. DQN agent reproducibility

`src/agents/dqn_agent.py`:

- `DQNAgent(..., seed=None)` (the default) preserves the **legacy unseeded
  design path**: epsilon-greedy exploration and replay sampling draw from
  the global `random` module exactly as the historical V1 code did. Legacy
  behavior is preserved by design and regression-tested.
- With `seed=<int>`, two **independent** RNG streams are created:
  `rng_eps = random.Random(seed + 1)` for epsilon-greedy action sampling,
  and a separate `random.Random(seed + 2)` injected into the replay buffer
  for sampling — exploration and replay sampling are not coupled to one
  shared stream (tested: consuming one stream never alters the other).
- Historical RL defaults are unchanged: lr 1e-4, gamma 0.99, batch 64,
  buffer 50 000, target sync every 500 gradient steps, epsilon 1.0 → 0.05
  with decay 0.9995 per gradient step.
- Checkpoint schema extended while **preserving top-level `q`** (a plain
  state_dict) plus `eps` and `steps`. New saves contain:
  `q, target, opt, eps, steps` always; `episode, meta` when provided.
- New `load()` accepts a path or dict; historical `{q, eps, steps}`
  checkpoints (e.g. `agent.pt`, `agent_noisy.pt`) load unchanged — missing
  `target` is synced from `q`, missing `opt`/`episode`/`meta` are tolerated,
  and `meta` returns `{}`.

## 4. Environment explicit start position

`src/env/oct_navigation_env.py` (one additive branch in `reset()`):

- `options={"volume_idx": i, "start_pos": p}` initializes the navigation
  position exactly to B-scan `p` of volume `i`.
- `start_pos` is validated against the **actual volume depth**:
  `0 <= start_pos < N_volume`; invalid type or out-of-bounds raises
  `ValueError` — never silently clipped. Variable depths (305/350/512 and
  any other) are supported; no hardcoded depth assumption.
- An explicit `start_pos` takes precedence over `random_start` and consumes
  **no RNG draw** for start selection, leaving the reset seed stream for all
  other environment randomness.
- When `start_pos` is absent, the historical branch runs unchanged
  (`random_start=True` → seeded `np_random` draw; `False` → center `n // 2`).
- The existing `volume_idx` mechanism itself was intentionally **not**
  rewritten in B2.

## 5. Validation-only harness

`src/training/validation.py` (new):

**Split safety.** The harness accepts a split whose filename is exactly
`val.csv`; any other filename (train.csv, a test split, anything else) is
rejected with `ValueError` **before any file is read** (verified: a
nonexistent synthetic `test.csv` path raises `ValueError`, not
`FileNotFoundError`). The repository's real TEST split is never inspected
or referenced.

**Statistical unit.** The OCT volume is the biological/statistical unit.
Every validation volume is enumerated explicitly (fixed order, no random
sampling); each volume receives exactly **3 fixed restarts** by default.
Restarts are never treated as independent biological observations.

**Diagnostic aggregation.** Per restart, a terminal class-probability
vector is collected when a valid diagnostic representation exists. Per
volume: the valid restart probability vectors are **averaged within the
volume**, then argmaxed → exactly **ONE volume-level prediction**. The real
validation cohort therefore yields **18 volume-level predictions** when
fully evaluable, and the frozen B1 thresholds (15/18 acceptability, 16/18
competitiveness) keep their exact meaning.

**Continuous metrics** aggregate restart → volume mean → across-volume
summary (mean/median).

## 6. Zero-select invariant

If a restart ends in truncation with `n_selected == 0`:

- no zero pooled vector is ever classified;
- `terminal_probs = None`, `terminal_pred = None`;
- no implicit SELECT occurs;
- no terminal diagnostic is fabricated.

Volume-level: only genuinely available restart probability vectors are
averaged and `n_valid_diagnostic_restarts` is recorded; a volume with zero
valid diagnostic restarts gets `volume_pred = None`, the cohort is marked
`diagnostic_complete = False`, and summary accuracy is `None` (never
invented). This enforces existing Phase 1.5 / Reward V2 semantics — it is
**not a new B1 gate**.

## 7. Validation randomness

- Training master seed: `--seed` (default `None` = legacy unseeded).
- Validation master seed: `--val-seed` (default `0`, the historical
  evaluation-seed convention).
- The two are **independent**: `validate_agent` accepts no training seed,
  and the training seed appears nowhere in the validation path.
- The validation schedule (per-restart `reset_seed` and `start_pos`)
  depends only on `val_seed`, the fixed validation volume order, actual
  volume depths, and the restart index — identical across reward
  configurations, training seeds, and candidate agents. The schedule is
  returned in every result for exact reconstruction. No hardcoded 512.

## 8. Validation traces and metrics

Each restart trace contains: `volume_id`, `true_label`, `disease`,
`volume_idx`, `volume_depth`, `restart_id`, `reset_seed`, `start_pos`,
`action_sequence`, `visited_indices`, `selected_indices`,
`first_select_position`, `stop_step`, `termination_type`, `terminal_probs`
(or None), `terminal_pred` (or None), `n_steps`, `n_unique_visited`,
`n_selected`, `n_revisits`, `inspection_ratio`, `selection_ratio`,
`n_selected_per_max_steps`, `invalid_stop_count`,
`reward_component_totals` (canonical Phase-5B keys: r_clinical, r_lesion,
r_step, r_revisit, r_terminal, r_invalid), `lesion_coverage` (or None),
`reward_version`.

`selected_indices`, action sequences, and first-select positions are
preserved specifically to support the frozen B1 adaptivity A/B analyses
(trajectory non-identity and content linkage). Lesion burden is used only
for reward/coverage bookkeeping — it never enters the observation/state.

## 9. Frozen-rate denominators

- `invalid_stop_rate` = total invalid STOP attempts / total steps, pooled
  across restart episodes (the frozen B1 denominator).
- `truncation_rate` = truncated restart episodes / total restart episodes
  (restart-level, as frozen).
- A supplementary `volume_truncation_fraction_mean` is reported alongside
  but never substitutes for the frozen restart-level rate.
- Restart episodes are never reinterpreted as biological samples.

## 10. Training CLI

New options on `src/training/train_rl.py`:

| option | default | meaning |
|---|---|---|
| `--reward-version {v1,v2}` | **v1** | reward semantics (v1 = historical) |
| `--seed INT` | **None** | training master seed (None = legacy unseeded) |
| `--invalid-pen FLOAT` | 0.05 | invalid-STOP penalty (env kwarg passthrough) |
| `--run-dir PATH` | None | structured run directory; None = legacy `--out` mode |
| `--val-split PATH` | None | validation split CSV; filename must be val.csv |
| `--val-seed INT` | **0** | validation master seed (independent of --seed) |
| `--val-every INT` | **250** | validation/checkpoint cadence in episodes |
| `--validate / --no-validate` | **OFF** | `BooleanOptionalAction`; scheduled validation |

Historical defaults unchanged: episodes 5000, max_steps 64, double/dueling
True, w_clinical 1.0, w_lesion 2.0, step_cost 0.01, revisit_pen 0.05,
w_terminal 1.0, evidence_noise 0.0, `--out checkpoints/agent.pt`.

**Official Phase 5C runs must explicitly pass** `--validate --val-split
.../val.csv --run-dir ...`; `--validate` without either fails immediately
with a clear argparse error (exit 2) before any file is read.
`--no-validate` (default) exists for legacy/debug compatibility only and is
not permitted for official screening/finalist runs. A legacy invocation
never requires val.csv and never runs validation.

## 11. Reward configuration

Passed through to `OCTNavigationEnv` with frozen Phase 5A/5B defaults:

| coefficient | env kwarg | default |
|---|---|---|
| α | `w_clinical` | 1.0 |
| β | `w_lesion` | 2.0 |
| λ | `step_cost` | 0.01 |
| μ | `revisit_pen` | 0.05 |
| ν | `w_terminal` | 1.0 |
| ι | `invalid_pen` | 0.05 |
| σ | `evidence_noise` | 0.0 |
| — | `max_steps` | 64 |
| — | `reward_version` | v1 |

`E_MIN = 0.2` remains a fixed **module-level constant** of the environment.
It is recorded in run/checkpoint metadata but is **not** exposed as a
tunable B2 CLI coefficient (verified: no `--e-min` flag; no `e_min`
constructor parameter).

## 12. Scheduled validation

When `--validate` is enabled: greedy validation runs **every `--val-every`
episodes (default 250)** plus at the **final episode only if it was not
already evaluated** — with episodes=5000 and val-every=250 the events are
250, 500, …, 5000 and the final summary is reused, never duplicated.
Validation uses only the frozen harness (`src/training/validation.py`) with
`--val-seed`, independent of the training seed. No B1 threshold and no
model-selection logic is implemented in `train_rl.py`.

## 13. Run artifacts

With `--run-dir <dir>`:

```
<dir>/
    run_config.json            # fully resolved config, written before training
    val_history.jsonl          # one record per validation event
    val_traces_epXXXX.jsonl    # raw restart traces per validation event
    checkpoints/
        agent_epXXXX.pt        # numbered per cadence event
        agent_final.pt         # final, with latest validation summary in meta
```

Numbered per-run checkpoints mean the historical artifacts
`checkpoints/agent.pt` and `checkpoints/agent_noisy.pt` are never
overwritten. Legacy mode (`--run-dir` omitted) keeps the existing `--out`
overwrite behavior.

## 14. Checkpoint metadata

New run-dir checkpoints (via the Step-1 `DQNAgent.save(path, episode=,
meta=)`) carry `meta` with: reward_version; reward coefficients (α, β, λ,
μ, ν); invalid_pen; evidence_noise; `e_min: 0.2` (fixed, recorded only);
RL hyperparameters (lr, gamma, batch, buffer, target_sync, epsilon
schedule); max_steps; configured total episodes; training seed; val_seed;
episode; global gradient-step count (top-level `steps`); latest validation
summary; git commit hash (best-effort `git rev-parse HEAD`); train/val
split filenames. Top-level `q`/`eps`/`steps` compatibility preserved, so
existing consumers (`scripts/eval_agent.py`) keep working on new
checkpoints and historical ones alike.

## 15. Reproducibility claim and limitation

**Claim:** "A complete run can be reproduced prospectively from its frozen
configuration, code version, and master seed, subject to platform/runtime
determinism."

**Explicit limitation:** exact bit-for-bit interrupted-training resume is
**not** claimed and not supported — replay-buffer contents and complete RNG
states are not serialized. Cross-platform bitwise determinism is likewise
not claimed (PyTorch/CUDA nondeterminism).

## 16. Tests

`tests/test_training_infrastructure.py` — **21 passed** (hermetic:
synthetic embeddings/CSVs, scripted fake policies, no real dataset).

Full suite: **112 passed, 5 failed**, where the 5 failures are exactly the
known intentional historical V1 pins in `tests/test_env_semantics.py`:

- `test_left_boundary_charges_false_revisit`
- `test_right_boundary_charges_false_revisit`
- `test_stop_with_zero_selected_uses_zero_vector`
- `test_stop_does_not_implicitly_select`
- `test_stop_without_classifier`

**Unexpected failures: 0.** The five pins intentionally preserve
documentation of historical V1 semantics/flaws and were not altered by B2
(no existing test was modified; the one mid-step conflict — the static
Test-13 substring scan vs the validation harness's rejection docstring —
was resolved by a one-line documentation rewording in `validation.py`,
approved separately; Test-13 logic unchanged).

No real TEST access occurred anywhere in B2 (only synthetic tmp files named
`test.csv` were used to verify rejection-before-read). No real training
occurred; the only execution of the training entry point is a **2-episode
synthetic micro-run** verifying wiring/artifact creation
(infrastructure verification only, not model quality).

## 17. Backward compatibility

- `reward_version` defaults to **v1** (historical reward; V1 semantics were
  not rewritten);
- validation defaults **OFF**; a legacy invocation requires nothing new;
- `--seed` defaults to `None` → legacy unseeded design path;
- legacy `--out` checkpoint behavior retained when `--run-dir` is omitted;
- historical `{q, eps, steps}` checkpoints load under the new loader; new
  checkpoints keep top-level `q`, so old consumers keep working;
- all Phase 1.5 / Phase 2 / Phase 5B env semantics untouched (the only env
  change is the additive optional `start_pos`).

## 18. Scientific safeguards

- TEST remained completely sealed (never read, referenced, or evaluated);
- validation harness accepts val.csv only, rejects everything else before
  reading;
- the OCT volume remains the statistical unit; restarts are averaged within
  volumes — no pseudoreplication from restarts;
- no zero-vector diagnostic shortcut; no implicit SELECT on STOP or
  truncation (zero-select invariant enforced by the harness);
- lesion burden remains excluded from observations;
- B1 thresholds/protocol unchanged (frozen at `3243079`);
- no Reward V2 coefficient tuning occurred.

## 19. Known limitations

- Deterministic reproduction is subject to runtime/platform/PyTorch
  behavior; cross-platform bitwise identity is not claimed.
- Exact mid-run resume is unsupported (replay buffer and full RNG states
  are not serialized).
- The validation cohort remains small (n=18); 3 fixed restarts reduce
  start-position dependence but do not eliminate validation uncertainty.
- No real Phase 5C training has yet exercised this infrastructure at scale;
  the 2-episode micro-run verifies wiring only.
- B2 establishes infrastructure, not scientific efficacy: nothing here
  demonstrates that Reward V2 works or that adaptive acquisition succeeds.

## 20. B2 verdict

**Phase 5C-B2 infrastructure implementation: PASS**

Deterministic seeding, Reward V1/V2 configuration, a validation-only
harness implementing the frozen B1 metric machinery (volume-level
statistics, zero-select invariant, frozen rate denominators, full
trajectory traces), scheduled validation, run directories, and
reproducibility metadata are implemented and covered by 21 passing
hermetic tests; the full suite shows 112 passed + the 5 known intentional
V1 pins; backward compatibility with V1 defaults and historical
checkpoints is preserved.

This verdict says nothing about Reward V2's scientific success, adaptive
acquisition, or any clinical/journal claim. Ready for review before commit.
