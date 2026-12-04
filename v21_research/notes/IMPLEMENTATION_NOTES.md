# V2.1 Phase 1 — Implementation Notes

Interpretation decisions and suspected spec defects found while implementing
the sealed protocol (`reports/V21_PHASE01_PROTOCOL.md`). The sealed protocol
and the three audit reports were NOT modified (per instructions); everything
is recorded here instead.

## 1. Fractional-jump rounding rule (interpretation, documented)

The task spec says `jump = round(frac*(N-1))`. Python's `round()` is
banker's rounding (round-half-even), which would make the conversion table
platform/parity-dependent at exact `.5` values (e.g. N=25: 1/16*24 = 1.5;
N=73: 1/16*72 = 4.5). The env uses **round-half-away-from-zero**
(`math.floor(abs(x)+0.5)` with sign), and `tests/test_actions_v21.py` pins
the full conversion table at N in {17,19,25,31,61,73,305,350,512} with an
independent re-derivation. Zero-rounding fractional actions are MASKED at
that N (never clamped to magnitude 1), per the protocol's explicit "NO".

## 2. Phi(terminal)=0 implementation (C7 interpretation)

R12.1 pays a PBRS **closing term** on the transition INTO the terminal
state, on BOTH the valid-STOP path and the truncation forced-terminal path:

    F_close = gamma*Phi(terminal) - Phi(S_final) = -w_lesion * Cov(S_final)

(gamma-independent, since Phi(terminal)=0). At gamma=1 the lesion-coverage
channel then telescopes to EXACTLY 0 over an episode (strict PBRS policy
invariance, Ng et al. 1999 + C7); at gamma<1 the gamma-exact per-step form
is unchanged. Pinned by `test_phi_terminal_zero_on_stop` /
`test_phi_terminal_zero_on_truncation`. Note: frozen R12 did NOT include
this closing term, so with the correction the truncation-vs-STOP margin
remains exactly P_trunc (both paths close identically) — verified by
`test_truncation_equals_stop_terminal_minus_ptrunc`.

OFAT attribution: protocol section 5 assigns "cleaned penalties +
Phi(terminal)=0 + re-screened coefficients" to F3, so configs M0/M1/M2 set
`phi_terminal_zero=false` (pure R12) and only M3 enables it. The env default
is `true` (R12.1 semantics per the build spec). Under enforced masking the
"cleaned penalties" part of F3 is behaviorally a no-op relative to M2 (the
duplicate-SELECT/invalid-STOP branches are unreachable either way), so the
M2->M3 delta isolates Phi-zeroing + the coefficient grid.

## 3. Mask wording: "covers reversal" (loose wording, implemented as enumerated)

The build spec says "movement masked iff its clipped landing equals current
position (covers reversal + boundary no-ops)". Implemented literally: only
landings equal to the CURRENT position are masked. This covers clamped
no-op moves (incl. zero-rounding fractional actions and boundary clips) but
NOT moves-only A->B->A reversals (landing != current position). That matches
the protocol's C3 stance (moves-only A->B->A patterns are measured by
predeclared detectors, and the escalating revisit penalty prices them) —
but the parenthetical "covers reversal" in the task text is only true for
no-op reversals, not for A->B->A. Flagged as wording, not changed.

## 4. Enforced masking is stronger than V2's advisory mask

With `full_mask=True`, `step()` raises `MaskedActionError` on any masked
action — duplicate SELECTs and invalid STOPs are structurally impossible,
not penalized (the R12 penalty branches are deleted in this mode). The
frozen V2 mask was advisory; M0/M1 legacy mode (`full_mask=False,
legacy_penalties=True`) reproduces the advisory mask + penalty branches
faithfully. A constructor guard refuses `full_mask=False` without
`legacy_penalties=True` (otherwise invalid STOP would be unmasked with no
defined semantics).

## 5. Reward defaults = pinned R12, not R0_ref

Env coefficient defaults are the pinned R12 values from the frozen repo's
`results/v2_final/test_diagnostics.json -> provenance.env`: w_clinical=1.0,
w_lesion=5.0, beta=0.05, step_cost=0.01, revisit_pen=0.05, w_term_q=1.0,
kappa=0.03, trunc_pen (P_trunc)=2.0, invalid_pen=0.05, gamma=0.99,
max_steps=64. This matches the build spec ("defaults = R12 values"),
protocol section 7's gamma=0.99, and the F3 grid anchors (w_lesion {2,5},
P_trunc {1,2} bracket the R12 values 5 and 2). The R0_ref screening defaults
in the frozen env source (w_lesion=2.0, trunc_pen=1.0, gamma=1.0) are NOT
the R12 values.

## 6. Fold-internal validation split (predeclared here, per build spec)

The frozen V2 probe procedure selects the best epoch on val.csv; a fold
probe may not touch the held-out fold, so `src/probes/fold_probe.py` carves
an internal val split from the fold != f pool: within each (disease,
labeled) stratum, sorted grouping keys with stratum index % 5 == 0 form the
internal val set (whole keys — no case-key straddle; ~20% of the pool).
Deterministic; pinned by `test_fold_probe_training_excludes_held_out_fold`.
Probe-refit seed: the frozen V2 master seed 20261024 is reused verbatim
(procedural fidelity; fold differences enter through the data only).

## 7. Legacy-mode fractional zero-jump

In legacy (advisory-mask) mode, a fractional action whose jump rounds to 0
is a priced no-op (step cost only, trace note "zero_rounding_noop",
analogous to V2's boundary_clip), not masked — V2's reversal-only masking
never masked no-ops. This only affects the M1 arm.

## 8. Not a defect but worth noting

`data/splits/v2/test.csv` is never read anywhere in v21_research; the fold
builder reads only `data/cv_folds_v21.csv` + the frozen `data/processed/*.npz`
(read-only). The protected-path write guard
(`tests/test_z_protected_paths.py`) snapshots the frozen repo,
neh_external_validation and v21_planning at session start and asserts
stat-equality at the end.

## 9. Campaign runner implementation choices (scripts/train_campaign.py)

The sealed protocol/addendum pin the run matrix, hyperparameters, checkpoint
selection rule, screen selection rule, failure rules, and the parallelism
bound; the following mechanics were left open and are fixed here:

- **Training-time validation protocol**: every 100 episodes, greedy masked
  rollouts (`agent.greedy_action`; ε untouched) over ALL held-out-fold
  volumes in fixed order with `env.reset(seed=i, options={"volume_idx": i})`
  — deterministic across validations, so the validation-reward series is
  comparable episode-to-episode. Each validation entry records mean/std/min/
  max reward, truncation rate, stop rate, and max|Q|.
- **Checkpoint selection**: strictly-greater update on mean validation reward
  implements "best-validation-reward, ties → earlier episode" (protocol §7).
  `ckpt_best.pt` and `ckpt_last.pt` are both saved per run.
- **M3 screen selection (addendum A1 §2 reading)**: a grid point's score is
  the mean over screen folds {0,1} of each run's *best-checkpoint* validation
  reward; tie-breaks: lower mean truncation rate at the best checkpoint, then
  smaller coefficients ascending in the documented order (w_lesion,
  step_cost, P_trunc). Ties are exact float equality. Full table in
  `results/runs/m3_selection.json`.
- **Run-id collision avoidance**: M3 screen runs get a `__screen` suffix
  (`m3_reward_wl2_sc0.005_pt1__seed0__fold0__screen`) so they never collide
  with the 5000-episode final runs at the same grid point/seed/fold.
- **Divergence heuristic**: a run is marked failed (failure_class=
  "divergence", never retried) on non-finite loss/reward/validation reward,
  or max|Q| > 1e4 on the sanity state at any validation point (rewards are
  O(10); 1e4 is orders of magnitude above any healthy value). Infrastructure
  faults (worker crash, OS error) get at most one retry, logged in RUN_LOG.
- **Scheduling order**: M2 → M1 → M0 main matrices, then the M3 screen, then
  the M3 final (executor directive prioritizing the H1/H2 arms; run order is
  not pinned by the sealed protocol).
- **Concurrency**: workers are separate processes (≤6, addendum A1 §1), each
  with `torch.set_num_threads(2)` to avoid 6-way thread thrash on 16 logical
  CPUs. Only the driver writes `results/RUN_LOG.md` (single writer).
- **git hash under a shared repo**: the parallel evaluation workstream
  commits during the campaign; each manifest records `git_head` AND a
  `git_dirty` flag at run start rather than pretending the tree is clean.
