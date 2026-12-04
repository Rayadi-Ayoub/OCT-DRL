# V2.1 Phase 1 — Independent Review

Reviewer: independent subagent audit (did not produce the results under review).
Date: post-campaign. Scope: `v21_research/` Phase-1 outputs vs sealed protocol
`reports/V21_PHASE01_PROTOCOL.md` v1.0 + Addendum A1. Method: all headline
numbers recomputed independently from per-run `run_metrics.json` and raw
`traces.jsonl` (60 campaign runs + 1 synthetic smoke run correctly excluded);
gate evaluation against the sealed §8 text verbatim; protection re-verified
against `reports/PROTECTION_EVIDENCE.md`.

Tools: `tools/tools/python.exe`, direct JSON/JSONL parsing; CI recomputation
via the shipped `src/eval_v21.py:clustered_boot_ci` (same seed 44, 10000
draws) and by-hand where noted.

---

## Task 1 — Pooled OOF accuracy recomputed — VERIFIED

Recomputed from raw `traces.jsonl`: for every one of the 60 runs, terminal
probs of the 3 restarts per volume were re-averaged and re-argmaxed and
compared to `run_metrics.json` per-volume `volume_pred`/`correct`.
**0 mismatches across all 4980 volume-rows** (60 runs × 83 fold-volumes).
Pooled per-seed accuracy (n=83 volumes per seed, 5 folds present, 16/17/17/17/16):

| arm | seed0 | seed1 | seed2 | 3-seed mean±SD (recomputed) | headline | verdict |
|---|---|---|---|---|---|---|
| M0 | 0.9277 (77/83) | 0.9157 (76/83) | 0.9277 (77/83) | 0.9237±0.0070 | 0.924±0.007 | MATCH |
| M1 | 0.9157 | 0.8916 | 0.9518 | 0.9197±0.0303 | 0.920±0.030 | MATCH |
| M2 | 0.9277 | 0.9398 | 0.9036 | 0.9237±0.0184 | 0.924±0.018 | MATCH |
| M3 | 0.9398 | 0.9036 | 0.9157 | 0.9197±0.0184 | 0.920±0.018 | MATCH |

Unit of analysis = volume (n=83), restart-meaning convention = argmax of
restart-meaned terminal probs (C5) — both confirmed from traces, not from the
aggregate. Aggregate file `results/eval/aggregate/aggregate_oof.json` matches
the recomputation exactly (incl. n_runs_included=60, synthetic smoke run
listed under `runs_skipped_synthetic`).

## Task 2 — Baselines and greedy-evidence-K — VERIFIED, with one mandated caveat

Pooled per-volume baseline rows (n=83 each, fold-specific probes):

| baseline | recomputed pooled acc | headline | verdict |
|---|---|---|---|
| central-1 | 0.9036 | 0.904 | MATCH |
| dense reference | 0.8675 | 0.867 | MATCH |
| random-K8 | 0.8248 | 0.825 | MATCH |
| matched-K random, M0 | 0.7107 (seeds 0.697/0.724/0.711) | ~0.71 | MATCH |
| matched-K random, M2 | 0.8408 (0.830/0.838/0.855) | ~0.84 | MATCH |
| greedy-evidence-K (per seed, all arms) | 0.9759–1.000 | 0.976–1.000 | MATCH |

Code inspection (`src/eval_v21.py:1047` `eval_greedy_evidence_k` +
`:880` `per_scan_evidence`): the selector ranks scans by
`logp(y_true | z_i) − log(0.5)`. **It reads the ground-truth label** to orient
the evidence and scores **all scans** of the volume with no navigation cost;
K is matched per volume per restart to the DRL arm's selections. This is
exactly what the code's own provenance block and protocol §6 disclose
("non-deployable reference"). VERDICT: the headline statement
"greedy-evidence-K beats all DRL arms" is numerically true but is a
comparison against a **label-leaking oracle by design**; it must never be
read as evidence that a deployable trivial selector beats the DRL arms. The
disclosure is present in code and protocol; it must be carried verbatim into
any results report.

## Task 3 — Navigation counts from raw traces — VERIFIED

Recomputed directly from `traces.jsonl` over all 60 runs (249 episodes per
arm-seed; duplicate SELECT = SELECT actions − |unique selected|, invalid STOP
= trace `invalid_stop_count`):

- M2 and M3: **duplicate_select_total = 0 and invalid_stop_total = 0 in every
  one of the 30 runs** (structural; enforced masking raises on violation,
  `oct_navigation_env_v21.py:443`). Matches aggregate and claim.
- M0: dup 4864/4494/4552, invalid STOP 1046/517/1346 (seeds 0/1/2) — nonzero
  as expected under advisory legacy masking. M1: dup 4666/5228/4649, invalid
  658/833/409. Consistent with the aggregate's per-seed totals.

Truncation (trace-pooled episode rates; aggregate uses mean-of-run-rates,
differences ≤0.002): M0 0.278/0.2796, M1 0.248/0.2467, M2 0.667/0.6654,
M3 0.734/0.7309 (mine/aggregate 3-seed means) — MATCH headline
(0.279/0.247/0.665/0.731). Premature-STOP share of episodes: M0 0.048,
M1 0.068, M2 0.014 (per-seed max 0.0241), M3 0.009 (max 0.0241) — MATCH
"M2/M3 ≤ 0.024" (0.0241; rounding).

## Task 4 — Coverage paired differences and CIs — VERIFIED

Recomputed pooled per-volume paired diffs from `coverage_vs_matched_k_random`
rows (n=83 volumes per arm-seed, clustered bootstrap seed 44, 10000 draws):

- M0: +0.0101/+0.0089/+0.0118, CIs e.g. [0.0077, 0.0126] — all exclude 0. MATCH "~+0.010".
- M1: +0.0102/+0.0101/+0.0107, CIs exclude 0. MATCH.
- M2: +0.1123/+0.1281/+0.1161 (CI [0.088, 0.153] range). MATCH "+0.11–0.13".
- M3: +0.1084/+0.1108/+0.1065 (CI [0.082, 0.137] range). MATCH.

Fold-level spot-checks (2 folds × 2 arms, as tasked, plus 2 extra):
`m0/s0/f0`, `m2/s0/f3`, `m3/s1/f1`, `m1/s2/f4` — stored mean diffs and
cluster-bootstrap CIs reproduce **bit-for-bit** (e.g. M0 f0: 0.01095617,
[0.00577882, 0.01668244] both stored and recomputed).

## Task 5 — Gate evaluation vs sealed protocol §8 (no relaxation)

Gate text verbatim from `V21_PHASE01_PROTOCOL.md` §8:

- **G1 (correctness)**: "full test suite green, including: N=512 jump
  identity {∓32,∓8,∓1}; zero executed duplicate SELECTs and invalid STOPs in
  masked rollouts; masked Double-DQN target test; terminated≠truncated;
  Φ(terminal)=0 check; fold-isolation test (no patient key crosses folds;
  probe refits see only their 4 folds)."
- **G2 (structure)**: "H1 clamp check on short synthetic volumes; state-dim
  and schema conformance."
- **G3 (diagnostic validity, CV)**: "M3 per-fold accuracy within predeclared
  margin of fold dense reference (margin set from fold probe variance BEFORE
  runs: absolute gap ≤ 0.10 pooled), DME recall ≥ AMD recall − 0.25 floor
  (guard against class collapse), per-class recall reported."
- **G4 (behavior)**: "truncation ≤ 0.25 on CV; premature STOP ≤ 0.10;
  per-seed spread reported."
- **G5 (value)**: "M3 beats matched-K Random on lesion coverage (paired
  per-volume, clustered bootstrap CI excludes 0) AND beats/matches Central-1
  on the coverage axis; accuracy parity with Central-1 alone is NOT a pass."

Test suite re-run by this reviewer: **77/77 passed** (includes
`test_jump_identity_n512`, `test_masked_double_dqn_target_uses_masked_argmax`,
`test_terminated_vs_truncated_at_max_steps`, `test_phi_terminal_zero_on_stop`,
`test_phi_terminal_zero_on_truncation`, `test_cv_folds_zero_key_overlap`,
`test_fold_probe_training_excludes_held_out_fold`,
`test_no_duplicate_select_or_invalid_stop_in_200_masked_rollouts`,
`test_zero_rounding_masked_at_short_n`, `test_state_dim_1059/legacy_1042`).
RUN_LOG's "56 passed" entries predate commit 432c7bb, which added 21 eval
tests before the campaign — consistent, no post-hoc test tampering evident in
git history.

| gate | M0 | M1 | M2 | M3 (gated arm) |
|---|---|---|---|---|
| G1 | PASS (suite green; legacy arm exempt from structural-zero but G1 items all covered) | PASS | PASS | PASS |
| G2 | PASS | PASS | PASS | PASS |
| G3 | PASS (gap 0.060 vs dense; DME≥AMD−0.25 all seeds) | PASS (gap 0.048) | PASS (gap 0.060) | **PASS** (3-seed gap 0.052, per-seed ≤0.072 ≤0.10; DME recall 0.882–0.912 ≥ AMD−0.25 all seeds) |
| G4 | **FAIL** (trunc 0.2796 > 0.25; prem 0.048 PASS) | PASS (trunc 0.2467 ≤ 0.25 — margin 0.003; prem 0.068 PASS) | **FAIL** (trunc 0.6654; prem 0.014 PASS) | **FAIL** (trunc 0.7309 > 0.25; prem 0.009 PASS) |
| G5 | PASS (+0.0103, CI excl 0; cov 0.0178 > central-1 0.0082) | PASS (+0.0103, CI excl 0) | PASS (+0.1188, CI excl 0) | **PASS** (+0.1086 mean, all seeds' CIs exclude 0; coverage 0.153 ≫ central-1 0.0082; accuracy 0.920 > central-1 0.904) |

**Per protocol §8 ("No valid configuration is an acceptable, reportable
outcome" does not apply here because gates are lexicographic and M3 fails
G4): M3 FAILS the Phase-1 acceptance gates (G4). M0 also fails G4; M2 fails
G4. Only M1 passes all five gates.** H3 (truncation ≤ 0.25 after reward
correction) is falsified in the strongest direction: the reward-corrected,
masked arms truncate 2.7–3.0× MORE than M0/M1. The masking/reward arms buy
lesion coverage (G5) at the price of episode termination failures, and the
DRL arms' accuracy parity with central-1 is explicitly NOT a pass per G5's
last clause — the value case rests entirely on coverage.

## Task 6 — Selection-rule compliance — VERIFIED

- `results/runs/m3_selection.json`: all 8 grid points present
  (w_lesion {2,5} × step_cost {0.005,0.01} × P_trunc {1,2}), 1 seed × folds
  {0,1} × 3000 eps each. Selected `wl5_sc0.01_pt1` has the max mean
  held-out val reward (13.1663); tie-breaks not invoked. Every table entry's
  `best_val_reward`/`best_val_episode` reproduces exactly from the screen
  runs' `val_history.csv` (16/16 checked). Rule compliance: EXACT.
- All 60 evaluated runs used `ckpt_best.pt` (best-validation-reward
  checkpoint) per the predeclared §7 rule; `checkpoint_meta.val.mean_reward`
  matches the max of each run's `val_history.csv` (60/60 checked).
- Headlines are 3-seed mean±SD over seeds {0,1,2}; aggregate carries all
  per-seed values; no best-seed picking found.
- All 76 runs are attempt 1, status completed; no silent restarts. Budget
  348k episodes = A1 §3 predeclared budget; no descope triggered.

**Design-level observation (not a violation):** the sealed screen rule uses
truncation only as a tie-break. It selected the grid point with the WORST
screen truncation (0.96875 mean; fold-1 truncation 1.0) because it had the
highest val reward. The final M3 G4 failure was therefore selected into by
the sealed rule itself. This was rule-compliant but foreseeable — worth a
protocol-lessons entry for Phase 2 (screen criteria should gate on G4
metrics, not merely tie-break on them).

## Task 7 — Protection re-verification — VERIFIED (one evidence limitation)

- Frozen repo `workspace/workspace/oct-drl`: HEAD ==
  `c7527318af37c6a2b029e8989b71a6a2c4e03807`, branch `v2/final-snapshot`;
  `git status --porcelain` shows exactly the 9 known untracked paths and zero
  tracked modifications. MATCH.
- `checkpoints/v2/classifier.pt` MD5 == `9fd5392341f14204cb4a7b10e7047af9`. MATCH.
- R12 agents SHA-256 (`runs/v2_patient_clean/R12_lesion5_ptrunc2_gamma099/seed{0,1,2}/checkpoints/agent_final.pt`):
  `38af8d8a…1d7d10d`, `c6253eb3…08328d85e`, `e49c187b…3c53b1a56`. ALL MATCH.
- `neh_external_validation`: 5151 files (excl. caches); newest mtime
  2026-10-26 (pre-campaign). 5 spread files spot-hashed (SHA-256 recorded
  below for the record). `v21_planning`: 12 files; newest mtime 2026-10-26;
  5 files spot-hashed. No evidence of modification.
  LIMITATION: `PROTECTION_EVIDENCE.md` recorded no baseline hashes or file
  counts for these two trees, so verification here is mtime+count based
  (weaker than the frozen repo's git-verified status). Recorded now:
  NEH a8c0e11aa4bfc751 / 61f463c1b24405aa / cbb8137580426027 /
  b291560524a45a6f / dce7b771b46ac7d8; planning ef7369d98e099e81 /
  efbd7418b759eb64 / d74647ca36636fc0 / f39c735b8f6abfae (plus
  V21_FINAL_SCIENTIFIC_RECOMMENDATION.md).
- `v21_research` git history is sequential and pre-registered in order:
  seal (0bac75f) → implementation+56 tests (37ac4b9) → fold-0 probe → pilot →
  addendum A1 (dc1b98f) → campaign driver → eval harness +21 tests (432c7bb)
  → campaign+eval (3592069) → report draft (a5f24d9). No post-result changes
  to protocol, tests, or eval code.

## Task 8 — Suspicious items / flags

1. **greedy-evidence-K is a label-leaking oracle** (uses y_true; sees all
   scans). Disclosed in code and protocol, but any report table placing it
   next to deployable arms must carry the "non-deployable reference" label
   verbatim. Not an error; a framing risk.
2. **G4 failure is the central scientific finding and is confirmed real.**
   Truncation M2 0.665 / M3 0.731 (and M0 0.280 > 0.25) are reproduced from
   raw traces; H3 is falsified. Any Phase-1 report that headlines G5 coverage
   wins without the G4 failure would be misleading.
3. **Screen-rule foreseeable failure** (Task 6): the sealed rule selected the
   highest-truncation grid point. Rule-compliant; flag as protocol design
   lesson, not misconduct.
4. **M1's G4 pass is razor-thin** (0.2467 vs 0.25). With seed spread
   (0.213–0.273 trace-pooled), the pass is not robust; report honestly.
5. **Protection-evidence gap** for `neh_external_validation`/`v21_planning`
   (no baseline hashes recorded pre-work). Mtimes/counts are consistent with
   unmodified; recommend appending recorded hashes to the protection evidence.
6. No leakage paths found in the DRL pipeline: fold probes per fold, env
   observations independent of burden (`test_observation_independent_of_burden`),
   lesion annotations only in rewards/eval, OOF unit = volume (n=83), frozen
   conventions preserved (Wilson n=volumes, seed-42 baseline streams, A2/A3
   matched-K discipline verified in tests and by CI reproduction).
7. Minor: premature-STOP headline "M2/M3 ≤ 0.024" is 0.0241 at per-seed max;
   fine at reported precision. Aggregate truncation convention
   (mean-of-run-rates) differs from trace-pooled episode rates by ≤0.002;
   both documented in code.

## Overall verdict

All headline numbers reproduce independently (Tasks 1–4: VERIFIED).
Protocol/selection compliance and protection: VERIFIED. Gate outcome per the
sealed, unrelaxed §8: **G1/G2/G3/G5 PASS for all arms; G4 FAILS for M0, M2,
M3; only M1 passes all gates.** The Phase-1 campaign is therefore a valid
negative/partial result: masking+state deliver the structural zeros and large
coverage gains, the reward screen was executed exactly as sealed, but the
behavior gate fails decisively for the M3 configuration and H3 is falsified.
