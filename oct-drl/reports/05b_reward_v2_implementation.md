# Phase 5B — Reward V2 Implementation + Testing (2026-10-19)

> **Implementation + verification only.** No training, no coefficient
> tuning, no test-split use, no checkpoint/dataset/split changes. Binding
> specification: `reports/05_reward_v2_design.md` (commit `b667afe`).

## 1. Files changed

| file | change |
|---|---|
| `src/env/oct_navigation_env.py` | Reward V2 implemented behind `reward_version="v2"`; canonical per-step component logging; `budget_ratio` + `lesion_coverage` in `_info()`/`episode_log()`; docstring documents both reward versions |
| `tests/test_reward_v2.py` | **new** — 27 tests: 15 anti-reward-hacking pins + component-level numerics (hermetic: synthetic volumes + deterministic probe) |
| `scripts/phase5b_smoke.py` | **new** — scripted A–G smoke scenarios, V1-vs-V2 semantic comparison, one genuine-classifier train-volume check (read-only) |
| `tests/test_navigation_logging.py` | 4 assertions updated to the canonical component key names (`step_cost`→`r_step`, `revisit_penalty`→`r_revisit`, `invalid_stop_penalty`→`r_invalid`, `"terminal" not in`→`r_terminal == 0.0`). Rename only — logged quantities, counts, and semantics unchanged |

No other files touched. No configs, no checkpoints, no data, no splits.

## 2. Exact implemented Reward V2 equation

```
r_t = α·r_clinical·1[novel SELECT] + β·r_lesion·1[novel SELECT]
    − λ·1[budget-consuming step]  − μ·1[genuine revisit ∨ duplicate SELECT]
    + ν·r_terminal·1[valid STOP]  − ι·1[invalid STOP]

r_clinical = logp_true(g_after) − logp_true(g_before);  first SELECT baseline = log(0.5)
r_lesion   = Coverage_after − Coverage_before
             Coverage_t = clip( Σ_{i∈selected} burden_i / B_v, 0, 1 ),  B_v = Σ_j burden_j
             B_v = 0  ⇒  r_lesion ≡ 0, coverage = None (undefined, never fabricated)
r_terminal = (±1 correct/wrong) · max(E_MIN, 1 − n_unique_visited / N_volume)
```

`N_volume` = actual per-volume B-scan count (512/350/305); `max_steps = 64`
is the interaction budget only. All Phase 1.5 semantics preserved (valid
STOP ⟺ ≥1 explicit SELECT; STOP never implicitly SELECTs; boundary clip ≠
revisit; truncation ≠ learned STOP; visited ≠ selected).

## 3. Coefficient defaults (unchanged from the approved design; not tuned)

α = `w_clinical` = 1.0 · β = `w_lesion` = 2.0 · λ = `step_cost` = 0.01 ·
μ = `revisit_pen` = 0.05 · ν = `w_terminal` = 1.0 · ι = `invalid_pen` = 0.05 ·
E_MIN = 0.2. These are the existing env kwargs — V1 and V2 share the same
defaults; no values were chosen based on any performance measurement.

## 4. Clinical reward implementation

Delta true-class log-probability through the frozen classifier on the
pooled selected vector `g` (`_logprob_true()` via `probe_feats()`;
`torch.no_grad`, log-softmax's internal log-sum-exp stabilization — no
extra clamping needed or applied; verified finite at logits scale 1e4).
First-SELECT baseline `log(0.5)` (binary uniform prior) — **new V2
decision**; V1 keeps `prev_logp = 0.0`. `cls(zeros)` is never queried
(classifier called only after ≥1 SELECT). With `classifier=None` the
clinical channel is exactly 0 (lesion-only training mode preserved).
Burden never enters the classifier input.

## 5. Lesion-coverage implementation

`Coverage_t = Σ(selected burdens)/B_v`, clipped to [0,1]. `selected` holds
unique positions (duplicate SELECT is blocked before any reward), so
coverage is novel-only and monotone non-decreasing by construction; zero-
burden slices add exactly 0. `r_lesion = β·ΔCoverage` — total lifetime
lesion reward ≤ β = 2.0; no arbitrary scaling.

## 6. B_v = 0 safeguard

`b_total = float(burden.sum())` at reset. If `B_v == 0`: every SELECT
yields `r_lesion = 0.0`, `coverage` stays `None` and is logged as `null`
("no positive annotated lesion burden") — never 0.0/1.0, no NaN/Inf
(test 14). The 88 unlabeled volumes never reach this logic: episodes are
drawn from `df[df.labeled]` only (test 8).

## 7. Step cost

−λ on **every budget-consuming step** in V2: moves, SELECTs (novel and
duplicate), and invalid STOPs (design §5C). V1 behavior (moves only) is
preserved under `reward_version="v1"`. Episode-budget usage
(`budget_ratio = n_steps/max_steps`) is logged separately from
InspectionRatio.

## 8. Revisit cost

−μ when a move lands on an already-visited slice, and on duplicate SELECT
(V1 semantics). Boundary-clipped non-moves charge −λ only, `n_revisits`
unchanged (Phase 1.5 fix C preserved; test 5).

## 9. Terminal efficiency

V2: `max(E_MIN=0.2, 1 − InspectionRatio)` with
`InspectionRatio = n_unique_visited / N_volume` (actual volume depth).
V1: `max(0.2, 1 − n_selected/max_steps)` — historical, preserved. Verified
numerically for N = 512/350/305 (test 15) and end-to-end on AMD0101
(factor 1 − 1/512 = 0.99805).

## 10. Invalid STOP handling

STOP with empty selection: no termination, no classifier call, budget
consumed; V2 penalty −(λ+ι), V1 penalty −ι (historical). Logged as
`r_invalid` with note `invalid_stop_empty_selection`; zero-select STOP can
never yield a terminal reward (tests 1, 10).

## 11. Logging additions

Every traced step now carries the canonical component vector
`{r_clinical, r_lesion, r_step, r_revisit, r_terminal, r_invalid}`
(missing = exactly 0.0); `sum(components) == step reward` enforced by
construction and pinned by tests. `_info()` and `episode_log()` add
`budget_ratio`, `lesion_coverage` (null when undefined/V1), and
`reward_version`. Phase 2 fields (n_steps, n_visited, n_unique_visited,
n_selected, n_revisits, inspection_ratio, selection_ratio,
termination_type) unchanged.

## 12. V1 preservation mechanism

Explicit `reward_version` kwarg on `OCTNavigationEnv` (`"v1"` default,
`"v2"` for Reward V2; anything else raises `ValueError`). `"v1"`
reproduces the historical reconciled reward exactly — pinned by
`test_v1_baseline_preserved_zero`, `test_v1_terminal_efficiency_uses_n_selected`,
`test_v1_lesion_running_max_preserved`, and the unchanged Phase 1/1.5/2
suites. The version is recorded in every `episode_log()`. Historical V1
results are never redefined: train_rl/eval scripts default to V1 unless
explicitly constructed with `reward_version="v2"`.

## 13. Anti-reward-hacking tests (`tests/test_reward_v2.py`, 27 total)

All 15 design pins implemented and passing, hermetic (synthetic embeddings
+ deterministic LinearProbe, p_true = 0.8 exactly; no dataset, no
checkpoints):

1. STOP before SELECT → invalid, −(λ+ι), no termination, budget consumed ✓
2. STOP does not implicitly SELECT ✓
3. Duplicate SELECT → no repeated lesion/clinical reward, coverage unchanged ✓
4. Repeated visits → strictly negative cumulative reward ✓
5. Boundary clip → −λ only, not a revisit ✓
6. Coverage monotone non-decreasing ✓
7. Coverage ≤ 1 (reaches exactly 1.0 at full coverage, clipped after) ✓
8. Unlabeled volumes unreachable as episodes (no fake lesion reward) ✓
9. Observation identical for burden 0.0 vs 0.5 (no leakage into state) ✓
10. Truncation ≠ learned STOP (no terminal component, no prediction) ✓
11. Wandering accumulates ≈ −N·λ ✓
12. Zero-burden DME slice earns clinical reward (+ln 1.6), r_lesion = 0 ✓
13. Training entry uses train.csv; no source file hard-codes test.csv ✓
14. B_v = 0 → r_lesion = 0, finite, coverage null ✓
15. InspectionRatio = n_unique/N_volume for N = 512/350/305, not max_steps ✓

Plus 12 numeric tests: first-SELECT baseline = log(0.5) exactly; V1
baseline/terminal/lesion semantics preserved; exact coverage deltas;
components-sum == step reward (mixed-action scripted episode); canonical
key set on every step; finite rewards + component ranges over random
actions; log-softmax stability at scale 1e4; `reward_version` validation
and default/logging.

## 14. Smoke-test results (`scripts/phase5b_smoke.py`, synthetic + 1 train volume)

A–G all as designed:

```
A. 5 moves, no SELECT            -> -0.0500 (pure exploration cost)
B. SELECT                        -> +0.4600 (clinical +0.4700 = ln1.6, step -0.01)
C. SELECT burden-0.3 slice       -> +1.0600 (lesion +0.6000 = 2.0x0.3/1.0), coverage 0.300
D. duplicate SELECT              -> -0.0600 (step+revisit, no lesion, coverage unchanged)
E. STOP after 1 SELECT           -> +0.9375 terminal (= 1 - 1/16), type=stop
F. STOP with 0 SELECT            -> -0.0600 invalid, terminated=False, pred=None
G. move -1 at pos 0 (clip)       -> -0.0100, n_revisits=0, note=boundary_clip
```

Genuine-classifier path (read-only): `classifier.pt` md5 re-verified
against the Phase-0 record; AMD0101 (train, n=512), SELECT center → STOP:
correct, prob_correct 0.581, terminal +0.9980 (= 1 − 1/512), clinical
+0.1501 (= log 0.581 − log 0.5). No training, no metrics computed.

## 15. V1 vs V2 semantic comparison (same scripted actions, synthetic)

| scenario | V1 | V2 |
|---|---|---|
| first SELECT clinical baseline | −0.2231 (logp − 0.0) | +0.4700 (logp − log 0.5) |
| lesion reward (burden 0.3, B_v=1.0) | +0.6000 (running max) | +0.6000 (coverage Δ) |
| repeated SELECT (2nd) | −0.0500 | −0.0600 |
| exploration: one move | −0.0100 | −0.0100 |
| exploration: SELECT step cost | 0.0000 | −0.0100 |
| terminal (correct, 1 sel/1 visited, n=16) | +0.9844 (1 − 1/64) | +0.9375 (1 − 1/16) |
| empty STOP (invalid) | −0.0500 | −0.0600 |
| revisit move | −0.0600 | −0.0600 |
| boundary clip | −0.0100 | −0.0100 |
| truncation (4 moves, max_steps=4) | truncated, r_terminal = 0 | truncated, r_terminal = 0 |

Differences are exactly the four intended semantic changes (baseline,
coverage, SELECT/invalid step cost, InspectionRatio terminal); everything
else identical. Semantic comparison only — not a performance comparison.

## 16. Complete pytest results

`python -m pytest tests/ -q` → **91 passed, 5 failed** (52 s).

| suite | file | count | result |
|---|---|---|---|
| historical V1 pins | `test_env_semantics.py` | 18 | 13 pass + **5 intentional failures** (V1-flaw pins, failing by design since Phase 1.5: false boundary revisit ×2, zero-select STOP ×3) |
| Phase 1.5 | `test_env_semantics_phase1_5.py` | 20 | 20/20 pass |
| Phase 2 | `test_navigation_logging.py` | 8 | 8/8 pass (after canonical-key rename) |
| Phase 3 | `test_lesion_metadata.py` | 12 | 12/12 pass |
| Phase 4 | `test_phase4.py` | 11 | 11/11 pass |
| Phase 5B | `test_reward_v2.py` | 27 | 27/27 pass |

The 5 failures are the documented historical V1-flaw pins — unchanged,
not hidden, no new failures introduced.

## 17. Known limitations

- Component key rename in the per-step trace (`step_cost`→`r_step` etc.)
  is a Phase-2 logging-surface change; downstream notebooks reading old
  key names would need the new names (only the in-repo Phase 2 test used
  them; updated).
- V2 charges −λ on SELECTs and invalid STOPs (design §5C); scripted V1-era
  episode replays will therefore differ by −0.01 per such step — intended,
  documented above.
- Under the 64-step budget on 512-slice volumes the terminal efficiency
  factor spans [0.875, 1.0]; the design accepted this modest spread
  (inspection cost is primarily linear via −λ).
- Tests are hermetic/synthetic by design; real-data behavior is verified
  by the single train-volume smoke check, not by any dataset-wide run
  (that belongs to post-training evaluation).
- `train_rl.py` does not yet expose a `--reward-version` CLI flag; V2
  training will construct the env with `reward_version="v2"` explicitly
  (one-line change at training-design time, deliberately not made now).

## 18. Is training now safe to begin?

Reward V2 is implemented exactly per the committed design, all 15
anti-hacking pins and 12 numeric tests pass, V1 is preserved behind an
explicit version switch, logging exposes every component, and the genuine
frozen-classifier path is verified end-to-end. **Implementation-wise the
env is ready for the training-design phase** (coefficient selection on
train+val, ablations A–E). Training itself was not performed and remains
subject to your explicit go-ahead.

## Verdict

**PHASE 5B PASS — READY FOR TRAINING DESIGN**
