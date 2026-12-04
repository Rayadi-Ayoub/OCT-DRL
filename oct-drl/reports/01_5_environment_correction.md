# Phase 1.5 — Environment Semantics Correction (2026-10-16)

Scope: correct the OCT navigation environment semantics per the Phase-1
SELECT/STOP audit, before any retraining. No reward redesign, no retraining,
no new experiments. V1 artifacts remain frozen and untouched.

## 0. Upload state and reconstruction disclaimer (read first)

The project upload for this session was **incomplete**. Present: `README.md`,
`RESULTS.md`, `tests/test_env_semantics.py`, `data/splits/`, `data/embeddings/`
(104 files), 44 of 192 `data/processed/*.npz`, session memory notes, and the
project specification document. **Absent:** the entire `src/` tree,
`reports/` (incl. `01_select_stop_audit.md` and `audit_raw.json`),
`scripts/`, `checkpoints/`, `results/`, `backups/`, and the git history
(commits `71f4c94`, `44922ba`, `9882e60`, `8691175` could not be verified).

Consequences and how they were handled:

1. **Splits verified intact.** MD5s match the Phase-0 records exactly
   (train `10c7ed26ea34`, val `a851e8165f72`, test `90f79a49bfde`);
   124/29/39 volumes; labeled 65/18/21; zero patient-eye overlap
   re-verified independently (`case_id_eye_id` key, all pairwise
   intersections empty).
2. **Embeddings verified:** 104 files = the lesion-labeled subset
   (62 AMD / 42 DME).
3. **`src/` reconstructed, not fabricated anew.** `src/env/oct_navigation_env.py`
   and `src/models/classifier.py` were reconstructed from the behavioral
   contract pinned by the surviving Phase-1 test suite
   (`tests/test_env_semantics.py`, 18 tests) plus the audit notes in
   `memory/2026-10-15.md` and `RESULTS.md`. Fidelity check: the historical
   suite passes **18/18 on the reconstruction before correction** (baseline
   commit `5129515`), so the reconstruction reproduces every V1 behavior the
   tests pin — including the audited flaws. Behavior not pinned by the tests
   (state-feature normalization details, classifier hidden width) is marked
   with `unpinned` comments and is irrelevant to the corrected semantics.
4. **New git repo initialized** (`git init`) since the original `.git` was
   not uploaded. Baseline reconstruction = commit `5129515`; Phase 1.5 is a
   separate commit. Historical commit hashes remain unverifiable.
5. **Runtime:** this session's machine had no Python. A standalone CPython
   3.12.10 (NuGet distribution, no admin/system change) was installed under
   `~/Desktop/Drlkimi/tools/` with numpy 2.5.4, pandas 3.0.6,
   torch 2.14.1+cpu (same torch build as the original run), pytest 9.1.1
   (same as the Phase-1 pycache). All tests below were actually executed.

## 1. Files inspected

- `tests/test_env_semantics.py` — Phase-1 audit suite (18 tests), surviving
  pin of V1 semantics.
- `RESULTS.md`, `README.md` — V1 results, pipeline, dataset discrepancy note.
- `memory/2026-10-12.md`, `2026-10-13.md`, `2026-10-15.md` — session logs
  corroborating Phase 0 / Ablation 3 / Phase 1 history.
- `data/splits/{train,val,test}.csv` — split integrity (see §0.1).
- `data/embeddings/` — 104 labeled embedding files.
- `downloads/…_OCT_DRL_Project_Complete_Specification.md` — project spec.

The handoff description matched the uploaded files in all verifiable points
(split sizes/md5s, zero patient-eye overlap, labeled counts, embedding count,
test-suite contents, audit findings). The only conflicts are the **missing**
files listed above.

## 2. Exact code changes (Phase 1.5)

All changes are in `src/env/oct_navigation_env.py`
(baseline `5129515` → Phase-1.5 commit). `src/models/classifier.py`,
`tests/test_env_semantics.py`, and all V1 data/result files are unchanged.

### Fix A — zero-selection STOP is invalid

- `_step_stop`: if `len(self.selected) == 0`, the action is invalid:
  `terminated=False`, reward `-invalid_pen` (new constructor parameter,
  default `0.05` = `revisit_pen`), `info["invalid_stop"]=True`, **no
  classifier call**, and one step of budget is consumed (`t += 1`) so that
  truncation backstops repeated invalid STOPs. A successful voluntary STOP
  now requires `n_selected >= 1`.
- `_step_select`: the clinical-gain baseline for the **first** selection is
  now the uniform prior `log(0.5)` instead of `cls(zeros(512))`. In V1 the
  first-selection reward compared against the zero-vector prediction, which
  still routed an out-of-distribution zero vector through the classifier and
  imported its class bias (zero → DME) into the reward. After this change
  the classifier is never called on an empty pool anywhere in the env.
- `_terminal_prediction`: asserts `n_selected >= 1`; reachable only via a
  valid STOP.

### Fix B — STOP stays explicit

Unchanged from V1 and now pinned by the new tests: STOP never adds the
current position to `selected`; downstream classification uses only
explicitly selected B-scans.

### Fix C — boundary semantics

- `_step_move`: if `np.clip` leaves the position unchanged **and** the raw
  target was outside `[0, n_slices-1]` (a boundary-clipped non-move), the
  step costs only `step_cost`; it is **not** counted as a revisit, no
  revisit penalty is charged, and no phantom entry is appended to
  `visited_positions`. Documented rule: *standing at the wall costs the
  ordinary step cost.* Genuine revisits (landing on a previously visited
  slice via a real move) still cost `step_cost + revisit_pen`.

### Fix D — truncation semantics

- Any step that exhausts `max_steps` returns `truncated=True` with
  `termination_type="truncated"`; no terminal reward, no prediction inside
  the env (unchanged from V1), and it is now explicitly distinguishable from
  a learned STOP (`termination_type="stop"`). If downstream classification
  from explicitly selected scans is wanted for analysis of truncated
  episodes, it must be done eval-side and reported separately; the env never
  classifies an empty selection.

### Fix E — visited vs selected tracking

- New per-episode state: `unique_visited` (set), `n_revisits` (counter),
  `termination_type`.
- Every step's `info` now exposes: `n_steps`, `n_visited`,
  `n_unique_visited`, `n_selected`, `n_revisits`,
  `inspection_ratio = n_unique_visited / n_slices` (primary efficiency
  measure: how much of the volume the agent examined),
  `selection_ratio = n_selected / n_slices` (compactness of the retained
  diagnostic subset), `termination_type`, plus the previous fields.

## 3. Before → after behavior

| Situation | V1 (audited) | Phase 1.5 |
|---|---|---|
| STOP with `selected=[]` | terminates; classifier gets zero vector (maps to DME); terminal reward ±1 → free reward on ~40% DME base rate | invalid action: no termination, no prediction, `-invalid_pen`, budget consumed |
| First-SELECT clinical baseline | `cls(zeros)` logprob | uniform prior `log(0.5)`; classifier never sees empty pool |
| Move clipped at boundary | charged `step_cost + revisit_pen` (false revisit) | `step_cost` only; not a revisit |
| `max_steps` reached | `truncated=True`, no terminal reward (implicit) | same, plus `termination_type="truncated"`; never counts as learned STOP |
| STOP implicit SELECT | none (correct) | none (pinned by test) |
| Visited vs selected | conflated in logs | separate counters + InspectionRatio / SelectionRatio in every `info` |

## 4. Test results (actually executed)

Command:
`cd oct-drl && python -m pytest tests/ -v`
(Python 3.12.10 standalone, torch 2.14.1+cpu, pytest 9.1.1)

- **New suite `tests/test_env_semantics_phase1_5.py`: 20/20 PASSED**
  covering all 24 required test items (mapping: 1 reset, 23 state
  dimensions → `test_reset_state_and_dimensions`; 24 action-space →
  `test_action_space_behavior`; 2-4 empty-STOP invalidity/shortcut
  impossibility → tests 1-3; 5, 7 SELECT→STOP and MOVE→SELECT→STOP →
  `test_select_then_stop_succeeds` + `test_action_space_behavior`; 6 →
  `test_stop_does_not_implicitly_select`; 8-9 repeated SELECT →
  `test_repeated_select_behavior`; 10-12 boundaries → tests 7-9; 13 revisit
  → `test_revisit_count` + `test_move_revisit_penalty` (historical);
  14-15 truncation → tests 10-11; 16-19 counters → tests 12-15;
  20-21 ratios → tests 16-17; 22 empty-pool-at-STOP → test 18).
- **Historical suite `tests/test_env_semantics.py`: 13/18 pass.** The 5
  failures are exactly the behaviors Phase 1.5 deliberately changed — the
  old file is kept unmodified as the record of audited V1 semantics:
  1. `test_left_boundary_charges_false_revisit` — pinned fix-C bug
  2. `test_right_boundary_charges_false_revisit` — pinned fix-C bug
  3. `test_stop_with_zero_selected_uses_zero_vector` — pinned fix-A bug
  4. `test_stop_without_classifier` — STOP with empty selection no longer
     terminates (fix A)
  5. `test_stop_does_not_implicitly_select` — its `selected == []` assertion
     still holds; it fails only on `env.t == 1` because an invalid empty
     STOP now consumes one step of budget (fix-A backstop). The core
     "no implicit SELECT" property is re-pinned by the new suite.

## 5. Remaining known issues / notes

1. **Reconstruction boundary:** env/classifier behavior is guaranteed only
   where the historical tests pin it. The V1 *checkpoints*
   (classifier.pt/agent.pt) and training scripts were not uploaded, so V1
   cannot be re-executed here; V1 numbers remain historical records.
2. **`invalid_pen = 0.05` default** (equals `revisit_pen`) is a documented
   choice, not tuned; it is a Reward-V2 decision whether to re-tune it
   (validation data only).
3. **Eval-side scoring of truncated episodes** (eval_agent scoring pooled
   `g` at truncation) is an eval-script behavior; the eval scripts were not
   uploaded. Any rebuilt evaluation must respect fix D: truncated ≠ STOP,
   and never classify an empty selection.
4. Cosmetic: `visited_positions` remains an unbounded list (audit issue #4);
   kept for traceability — Phase 2 logging will consume it.

## 6. Does any no-information shortcut remain?

No. The zero-selection STOP path is closed at both ends: (a) empty STOP
cannot terminate and pays a penalty, and (b) the classifier is never invoked
on an empty pool — terminal classification requires ≥1 explicitly selected
B-scan (asserted in code; pinned by tests 1–3 and 18 of the new suite). The
V1 free-reward mechanism (zero vector → constant DME → +1 on the DME base
rate) is structurally impossible in the corrected env. Whether the corrected
env still admits other degenerate policies is a question for the Phase-2
logging and the eventual retraining — not asserted here.

## 7. Preservation

- V1 test suite (`tests/test_env_semantics.py`): unchanged.
- V1 results/README/splits/embeddings: unchanged.
- Baseline reconstruction commit `5129515` preserves the V1-faithful env.
- Phase 1.5 landed as a separate commit.
- The missing V1 checkpoints/reports/scripts were NOT recreated from memory;
  they must be restored from the user's backup if re-execution of V1 is ever
  needed.

**Status: Phase 1.5 complete. Stopping here as instructed — no retraining,
no Reward V2, no further phases without explicit approval.**

## 8. Environment / dependency versions (this machine)

- Python 3.12.10 standalone (NuGet distribution), path
  `C:\Users\you\Desktop\Drlkimi\tools\tools\python.exe`, pip 25.0.1.
  No system Python was modified; nothing required admin rights.
- numpy 2.5.4 · pandas 3.0.6 · torch 2.14.1+cpu (CPU-only, same build as
  the original run) · pytest 9.1.1.
- `gymnasium` and `scikit-learn` are NOT installed: neither is imported by
  `src/` or `tests/` (the env is a plain Gymnasium-style class without the
  dependency). Installed-on-demand rule respected.
- No `requirements.txt` / `pyproject.toml` existed in the transfer.
- Import smoke test (`torch`, `numpy`, `pytest`, `pandas`): all OK.

## 9. Verdict

- **Phase 1.5: PASS.** All corrections implemented; new suite 20/20;
  historical failures are exactly the intended behavioral diff.
- **Zero-information shortcut: CLOSED** (see §6).
- **Ready for Phase 2 (navigation logging): YES for code work.** The
  corrected env exposes all counters/ratios Phase 2 needs.
- **Future training/evaluation: BLOCKED on data + checkpoints.** Only 44 of
  192 processed volumes and none of the V1 checkpoints/training/eval scripts
  are present. Semantic/unit work can proceed on synthetic data and the 104
  embeddings; any retraining or final evaluation must wait until the full
  processed dataset (192 npz) and, if V1 comparisons are wanted, the V1
  checkpoints (`classifier.pt`, `agent.pt`) and original `src/training`,
  `src/agents`, `src/evaluation`, `scripts/` are uploaded. Do not run final
  training/evaluation on the incomplete data.
