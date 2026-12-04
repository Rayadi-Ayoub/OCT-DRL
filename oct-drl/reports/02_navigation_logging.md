# Phase 2 — Complete Navigation Logging (2026-10-17)

> Status banner: **RECONSTRUCTED IMPLEMENTATION — PROVISIONAL (pending
> verification against the original source). FINAL EXPERIMENTS — BLOCKED
> until full data/artifacts are recovered.** See `reports/TRANSFER_STATUS.md`.

Scope: instrumentation/logging ONLY. No reward change, no retraining, no
methodology change. All Phase 1.5 semantics untouched (suite still passes).

## 1. Code changes

### `src/env/oct_navigation_env.py` (instrumentation only)

- New per-episode trace state (reset every episode): `disease`,
  `start_pos`, `action_history`, `reward_history` (per-step dicts with
  reward components), `stop_pos`, `pred`, `prob_pred`, `prob_correct`,
  `correct`, `terminated_flag`, `truncated_flag`.
- New `_trace(action, reward, components, note=None)` helper; every step
  (move / select / duplicate select / boundary clip / invalid STOP / valid
  STOP) appends one entry with its reward decomposition:
  - move: `{step_cost, revisit_penalty}`; boundary clip: `{step_cost}` +
    `note="boundary_clip"`
  - select: `{clinical_gain, lesion}`; duplicate: `{duplicate_select_penalty}`
  - invalid STOP: `{invalid_stop_penalty}` + `note="invalid_stop_empty_selection"`
  - valid STOP: `{terminal}` + `efficiency_factor` on the entry
- `_terminal_prediction` now also returns `prob_pred` and `prob_correct`
  (softmax probabilities at the valid terminal STOP; None without a
  classifier). Still asserts `n_selected >= 1`.
- New `episode_log()` returning the complete per-episode record (schema in
  §2). No existing method's reward/termination behavior changed.

### `src/evaluation/navigation_log.py` (new)

- `run_episode(env, policy, seed, volume_idx)` → episode log dict.
- `run_episodes(env, policy, n, seed)` → list of logs.
- `write_jsonl` / `read_jsonl` — JSONL serialization (one episode per line).
- `random_policy(rng)`; CLI: `python -m src.evaluation.navigation_log
  --emb-dir ... --split ... --policy random --episodes N --out ...`.

## 2. Navigation-log schema (`episode_log()`)

| field | meaning |
|---|---|
| `volume_id`, `disease`, `label`, `n_slices` | episode identity |
| `starting_position` | initial B-scan index |
| `actions`, `action_names` | complete action sequence, in order |
| `steps` | per-step: t, action, pos, reward, components, note |
| `visited_indices` | every landing position, in order (VISITED) |
| `unique_visited_indices` | sorted set of distinct visited indices |
| `selected_indices` | explicit SELECTs, in order (SELECTED) |
| `n_steps`, `n_visited`, `n_unique_visited`, `n_selected`, `n_revisits` | counters |
| `inspection_ratio` | `n_unique_visited / n_slices` — primary efficiency measure |
| `selection_ratio` | `n_selected / n_slices` — compactness of retained subset |
| `termination_type` | `"stop"` / `"truncated"` / None (ongoing) |
| `stop_position` | position at valid STOP, else None |
| `prediction`, `prob_pred`, `prob_correct`, `correct` | only at valid STOP with classifier; else None |
| `reward_components` | components summed over the episode |
| `total_reward`, `terminated`, `truncated` | episode outcome |

VISITED and SELECTED are strictly separate throughout.

## 3. Tests

New suite `tests/test_navigation_logging.py` — **8/8 PASS**:

1. complete scripted-episode trace (every field vs ground truth, per-step
   and summed reward-component bookkeeping)
2. revisits + unique-visited counts in the log
3. boundary clip logged without false revisit (`note="boundary_clip"`)
4. truncation log distinguishable from STOP (no prediction fields, no
   terminal reward component)
5. variable episode lengths
6. empty-selection STOP spam → truncated, no prediction, classifier never
   invoked (instrumented), invalid penalties logged — **the Phase-1 shortcut
   does not return**
7. JSONL round-trip (exact), key presence, ratios recomputable from logged
   indices, no stop-with-empty-selection in any logged episode
8. random-start episodes record the true start position

Full suite: `python -m pytest tests/` → **41 passed, 5 failed**; the 5
failures are the historical `test_env_semantics.py` pins of the V1 flaws
deliberately removed in Phase 1.5 (documented in
`reports/01_5_environment_correction.md` §4). Phase-1.5 suite: 20/20.

## 4. Pilot smoke run (PRELIMINARY / PILOT — not a thesis result)

`python -m src.evaluation.navigation_log --emb-dir data/embeddings --split
results/val_labeled_pilot.csv --policy random --episodes 10 --seed 0 --out
results/pilot_nav_log_PRELIMINARY.jsonl`

- 10 random-policy episodes over the 18 labeled validation volumes whose
  embeddings are present (512 B-scans each).
- mean InspectionRatio 0.017, mean SelectionRatio 0.004; all episodes ended
  with a valid `stop` (random policy hits SELECT then STOP early).
- Purpose was runner/JSONL validation only. The 44-volume upload subset and
  any numbers from it are PRELIMINARY / PILOT.

## 5. Problems found

- None in the env. Two test-authoring slips during development (a metadata
  field miscounted as a reward component; an arithmetic slip in a length
  assertion) were fixed in the tests, not the env.
- Git housekeeping: the reconstruction-era commit had tracked the 1 GB
  `data/embeddings/`; bulk data is now untracked (`.gitignore`), files
  remain on disk, splits stay tracked.

## 6. Backup

`../backups/oct-drl_phase1-5_backup_2026-10-17.tar.gz` (24 KB: src, tests,
reports, splits, README, RESULTS, requirements.txt) +
`oct-drl-history-patches_2026-10-17.tar.gz` (44 KB text-only git
format-patch series). No caches, no bulk data.

## 7. Verdict

**Phase 2: PASS.** Logging is complete, tested, and end-to-end validated on
real embeddings (pilot). Phase 3 (lesion-mask alignment verification on the
available annotated volumes, labeled preliminary) may be prepared next.
Reward V2, retraining, and DQN-family comparisons remain BLOCKED until the
full dataset and V1 artifacts are recovered.
