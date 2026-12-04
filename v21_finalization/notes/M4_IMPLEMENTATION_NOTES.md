# M4 Implementation Notes (v21_finalization)

Scope: the bounded STOP-economics experiment M4, sealed pre-registration
`reports/V21_FINALIZATION_PREREGISTRATION.md` (2026-10-27, before any M4
training). This file documents implementation choices that the sealed
document leaves open; it relaxes nothing.

## 1. Code provenance

All Phase-1 code was COPIED from the read-only `v21_research` tree @
`a046f819b279d83eddf74c3cdcf9c0a8e424888f` into `v21_finalization` with a
provenance header on every copied file: `src/` (env, agents, models,
datasets, probes, `eval_v21.py`), `scripts/` (`train_campaign.py` reference
copy, `evaluate_v21.py`, `timing_pilot.py`, `smoke_train_v21.py`), `tests/`,
`configs/m0..m3`, `data/cv_folds_v21.csv` (+ audit JSON), `data/folds/*.csv`,
`data/build_cv_folds_v21.py`. Path constants are self-locating
(`Path(__file__).parents[N]`), so the copies resolve to
`v21_finalization` without edits, except:

- **Data reads** (`src/eval_v21.py`, `scripts/train_m4.py`): the large fold
  data — `data/embeddings_folds/fold{0..4}/`, `data/probes/fold{0..4}/`,
  fold split CSVs — is NOT copied; it is read READ-ONLY from
  `RESEARCH_DATA = <Drlkimi>/v21_research` (pre-registration §9). In
  `src/eval_v21.py`, `load_fold_classifier`/`build_fold_env` default to
  `RESEARCH_DATA`; `evaluate_run` gains a `data_root` parameter
  (git/provenance `root` stays `V21_ROOT` = v21_finalization).
- **Protection guard** (`tests/conftest.py`, `tests/test_z_protected_paths.py`):
  `v21_research` was ADDED to `PROTECTED_TREES` (the M4 workspace rules
  declare it read-only); the `_guard_out` spot check now uses the
  v21_finalization root as the allowed root.
- `scripts/train_campaign.py` and `scripts/timing_pilot.py` are reference
  copies; docstring notes warn that their data paths resolve to
  v21_finalization (no embeddings here) and that `train_m4.py` is the M4
  driver.

## 2. M4 configuration

`configs/m4_kappa.json`: M2 base flags (`fractional`, `full_mask`,
`state_sel`) with the R12.1 correction kept (`phi_terminal_zero=true`; the
PBRS lesion-shaping channel is untouched, Phi(terminal)=0 stays). Only the
terminal acquisition-cost coefficient `kappa` (env kwarg name verified in
`src/env/oct_navigation_env_v21.py`) is varied via `reward_grid.kappa =
[0.1, 0.3, 1.0]`; `trunc_pen (P_trunc) = 2.0`, `w_lesion = 5.0`,
`step_cost = 0.01`; all other coefficients frozen at R12.1 defaults
(`w_clinical=1.0, beta=0.05, revisit_pen=0.05, w_term_q=1.0,
invalid_pen=0.05, gamma=0.99, max_steps=64`); agent hyperparameters
identical to M2/M3.

## 3. M4 driver (`scripts/train_m4.py`)

Adapted from `scripts/train_campaign.py` with the M4 matrix hardcoded per
the sealed pre-registration; same manifest/trace/RUN_LOG conventions
(single-writer `results/RUN_LOG.md`), same worker mechanics (deterministic
3-stream seeding, divergence/infrastructure failure rules with at most one
infrastructure retry, checkpoint selection = best mean validation reward,
ties -> earlier episode), same bounded parallelism (<=6 workers x 2 torch
threads).

Additions required by the sealed selection rule:

- `validate_held_out` also returns the **premature-STOP rate** (stopped
  with k < 2 — the frozen definition used by the evaluation harness) and
  mean n_selected; both are recorded per validation in `val_history.csv`,
  and the premature rate at the best checkpoint is stored in
  `run_manifest.json:best_val.premature_stop_rate` for the selection
  tie-break.
- `select_m4` implements the gate-aware rule EXACTLY (§5): (i) discard
  kappa points with mean screen-fold validation truncation > 0.25; (ii)
  among the rest, highest mean held-out validation reward; (iii) ties ->
  lower premature-STOP rate -> smaller kappa. If none passes (i):
  `status = "screen_failed"`, no final matrix, fallback = M1 (§7). The full
  rule trace (table, discarded points, criterion text) is written to
  `results/runs/m4_selection.json`.

Budget enforcement (§8): planned budget 93k episodes (18k screen + 75k
final), hard stop 120k episodes / 4 h wall; descope = drop to seeds {0,1},
logged in RUN_LOG if triggered.

## 4. Test suite

78/78 green in v21_finalization: the 77 Phase-1 tests (none excluded —
none legitimately reference v21_research-only artifacts; the fold-isolation
tests read the copied `data/cv_folds_v21.csv`, identical bytes) plus one new
parametrized instance of `test_config_instantiates_env` for
`configs/m4_kappa.json`.

## 5. Smoke runs (infrastructure verification, not part of the sealed matrix)

- 60-episode worker smoke (`m4_kappa_k0.3`, seed 0, fold 0) into
  `results/smoke_m4/` — verified manifest completeness, checkpoint
  verification, RUN_LOG conventions.
- Evaluation-harness smoke on that checkpoint via
  `scripts/evaluate_v21.py --single ... --synthetic` into
  `results/eval/_smoke_m4_k0.3_fold0/` — marked `synthetic: true` in its
  eval manifest, so `_collect_run_metrics` can never pool it into campaign
  aggregates. Verified: 16 fold-0 val volumes, dup-SELECT = 0,
  invalid-STOP = 0.

## 6. Evaluation

Final-matrix runs are evaluated with the copied harness
(`scripts/evaluate_v21.py` campaign mode over `results/runs`, output
`results/eval/`), which is resumable and refuses overwrite; pooled OOF
aggregation (83 volumes) per seed and 3-seed mean±SD is written to
`results/eval/aggregate/aggregate_oof.json`. Gates G1–G5 are computed from
the sealed definitions by `scripts/m4_report.py` into
`reports/M4_RESULTS.md`.
