# V2.1 Phase 0/1 Protocol — SEALED v1.0

Sealed: 2026-10-26, after completion of three independent audits
(`reports/V21_EVIDENCE_AUDIT.md`, `reports/V21_DATASET_GROUPING_AUDIT.md`,
`reports/V21_PHASE1_CITATION_VERIFICATION.md`) and before any V2.1 training.
Workspace: `v21_research\` (independent git repo). Frozen V2 repo, NEH
package, and `v21_planning\` are read-only.

Versioning rule: any post-seal change requires a new protocol version with
an explicit interpretation-impact statement. Gates are never relaxed after
observing results.

---

## 1. Research questions and falsifiable hypotheses (Phase 1)

RQ1: Does a **fractional (depth-relative) action space** produce a policy
whose behavior transfers across native volume depths (17–512) better than
the frozen V2 absolute-jump policy — judged on *validation/CV* behavior
metrics, not on NEH accuracy?
- H1 (falsifiable): the fractional-action policy shows no clamped-jump
  degeneracy on short volumes (<5% of episodes contain clamped moves, vs
  96–99% for V2-native) AND matches V2 semantic behavior at N=512 (jump set
  identity is a unit test; policy behavior is compared, not assumed).

RQ2: Does **full validity masking + selected-set state awareness** eliminate
duplicate-SELECT and invalid-STOP waste without degrading diagnostic
performance on development data?
- H2: executed duplicate SELECTs = 0 and invalid STOPs = 0 (hard structural
  property, enforced) AND CV diagnostic accuracy is within the predeclared
  margin of the unmasked fractional baseline.

RQ3: Does the **reward correction** (reachable-penalty cleanup + terminal
  potential zeroing + coefficient re-screen under PBRS discipline) reduce
  truncation below V2's 39.2% inheritance on development data?
- H3: truncation rate on CV ≤ 0.25 (gate G-trunc).

Non-goal for Phase 1: improving external diagnostic accuracy (encoder-side
domain shift is a Phase-2 question; see §9).

## 2. Corrections carried into this protocol (from the audits)

C1. "Dense probe = upper bound" is REFUTED (4 counterexamples incl. in-domain
    TEST DRL 19/21 > dense 18/21). All gate language uses "dense **reference**",
    never "ceiling/upper bound".
C2. "Encoder is the largest external-failure contributor" is DOWNGRADED to
    "front-end stack (encoder+probe+preprocessing) shift is confirmed;
    encoder-isolation unproven". The encoder-isolating experiment (frozen-
    encoder head-refit / k-NN readout on an NEH dev split + MMD/CKA feature
    metrics) is registered as Phase-2 preparatory analysis, not Phase 1.
C3. "Oscillation = 0" was by-construction of the reversal mask; moves-only
    A→B→A patterns exist (66/189 V2 TEST episodes). Phase 1 metric:
    moves-only revisit/cycle detectors, detector definition predeclared.
C4. Coverage headline must not mix TEST/VAL min/max; report per-split.
C5. Headline accuracy convention: per-volume argmax of restart-meaned
    probabilities; per-episode accuracy reported alongside (they differ,
    e.g. 0.663 vs 0.605); per-seed truncation spread reported, not only pooled.
C6. Citation corrections: Alansary MedIA 2019 DOI 10.1016/j.media.2019.02.007;
    Alansary benchmarks DQN-family only (no PPO); Ghesu stepping is
    per-pyramid-level ±1 voxel (scale-dependent), NOT fraction-of-volume —
    the fractional action space rests on first-principles MDP design +
    fractional-budget practice (Pineda 2020; Shen 2022), not on a direct
    navigation precedent; Huang & Ontañón masking evidence is
    policy-gradient-only — DQN-target masking is pinned by our unit tests.
C7. PBRS policy-invariance (Ng et al. 1999) requires Φ(terminal)=0 in
    episodic tasks; the truncation forced-terminal must zero the potential,
    else invariance is void. Wiewiora 2003 limits noted.
C8. RETOUCH role corrected (see §9).

## 3. Eligible development data and exposure history

- Development pool: V2 train+val pooled = 160 volumes (83 lesion-labeled),
  case-key grouped (135 keys ≈ eyes; ≈120 patients; ~8 unidentifiable
  fellow-eye straddle pairs — standing limitation, worst-case sensitivity
  bound disclosed).
- The frozen V2 probe was trained on all 130 train + selected on all 30 val
  ⇒ it contaminates every CV fold. **Fold-specific probe refits with
  fold-specific embedding re-extraction are mandatory** (~25 min CPU/fold,
  ~2.1 h total). The frozen probe may be used ONLY for V2-reference
  reproduction checks, never for CV model selection.
- V2 TEST split and §14A artifacts: CLOSED. No V2.1 use, no unseal.
- NEH: development-informed. Any future NEH numbers are labeled
  "development-aware external", never confirmatory.

## 4. Fold design

`data/cv_folds_v21.csv` (sealed): 5 folds, case-key grouped, disease×labeled
stratified, seed 202610244, 32 vols/fold, 16–17 labeled/fold, zero key
overlap, byte-identical generator `data/build_cv_folds_v21.py`.
Per fold: probe refit on 4 folds (train), evaluated on the held-out fold;
RL training on the same 4 folds; RL validation/checkpoint-selection on the
held-out fold. All comparison arms within a fold share that fold's probe.

## 5. Phase 1 configuration space (bounded)

Factors (OFAT + 2 predeclared interactions; from the sealed experimental
design, adjusted to Phase-1 scope):
- F0 REFERENCE: V2-semantics replication arm (absolute actions, V2 masking,
  R12 reward) on fold probes — establishes harness fidelity vs the frozen
  V2 reference.
- F1 ACTIONS: fractional {±1/16, ±1/64, ±1 scan, SELECT, STOP}.
- F2 MASK+STATE: full validity masking + H_sel + a_sel.
- F3 REWARD: cleaned penalties + Φ(terminal)=0 + re-screened coefficients
  (small fixed grid: w_lesion ∈ {2,5}, step_cost ∈ {0.005,0.01},
  P_trunc ∈ {1,2}; all others frozen at R12 values).
- Predeclared main configurations (each 3 seeds: 0,1,2):
  M0 = F0 reference; M1 = F1 only; M2 = F1+F2; M3 = F1+F2+F3.
  (F1-only isolates actions; F2 delta isolates masking/state; F3 delta
  isolates reward. No other combinations in Phase 1.)
- Budget: 5000 episodes/config max; early-stop rule per §7.

## 6. Baselines (per fold, on held-out fold volumes)

Central-1, Uniform-K (K∈{1,2,4,8}), Random-K (seed 42, 1000 draws),
matched-K Random, greedy-evidence-K (non-RL selector ranking scans by the
probe's per-scan evidence signal; K matched per volume), dense reference
(mean-pool all scans) — labeled "dense reference", never "ceiling".
Budget convention: comparisons are matched on UNIQUE SELECTED scans (the
diagnostic input); inspected-scan and compute costs reported separately.
Dense and evidence-scoring baselines see all scans — stated explicitly
whenever they appear.

## 7. Training governance

- Seeds 0,1,2 all reported; headline = 3-seed mean±SD; no best-seed picks.
- Checkpoint selection: last-episode + best-CV-validation-reward checkpoint
  both saved; selection rule predeclared: best-validation-reward, ties →
  earlier episode.
- Hyperparameters frozen from V2: lr 1e-4, batch 64, buffer 50k, target
  sync 500, ε 1.0→0.05 (0.9995/update), γ=0.99, max_steps=64, CPU.
- Failure/stopping rules: divergence (NaN/Q-explosion) → run marked failed
  and reported; no silent restarts; each config may be attempted at most
  twice (second attempt only for infrastructure faults, documented).
- Timing pilot: ONE 200-episode train-only pilot (M2 config, seed 0, fold 0)
  to measure wall-time/episode; pilot policy is discarded and never
  evaluated. Budget predeclared after pilot; descope ladder: (a) drop M0
  seeds 1-2, (b) reduce F3 grid, (c) 2 seeds — in that order, documented.

## 8. Acceptance gates (lexicographic; never relaxed post-hoc)

G1 (correctness): full test suite green, including: N=512 jump identity
{∓32,∓8,∓1}; zero executed duplicate SELECTs and invalid STOPs in masked
rollouts; masked Double-DQN target test; terminated≠truncated; Φ(terminal)
=0 check; fold-isolation test (no patient key crosses folds; probe refits
see only their 4 folds).
G2 (structure): H1 clamp check on short synthetic volumes; state-dim and
schema conformance.
G3 (diagnostic validity, CV): M3 per-fold accuracy within predeclared
margin of fold dense reference (margin set from fold probe variance BEFORE
runs: absolute gap ≤ 0.10 pooled), DME recall ≥ AMD recall − 0.25 floor
(guard against class collapse), per-class recall reported.
G4 (behavior): truncation ≤ 0.25 on CV; premature STOP ≤ 0.10; per-seed
spread reported.
G5 (value): M3 beats matched-K Random on lesion coverage (paired per-volume,
clustered bootstrap CI excludes 0) AND beats/matches Central-1 on the
coverage axis; accuracy parity with Central-1 alone is NOT a pass.
No valid configuration is an acceptable, reportable outcome.

## 9. External evaluation rules

- NEH: development-aware only; any V2.1-on-NEH run is exploratory and
  labeled as such; it is NOT a Phase-1 deliverable.
- RETOUCH: verified correction — RETOUCH is an AMD/DME/RVO *segmentation*
  benchmark (pixel masks: IRF/SRF/PED); its 70 labeled volumes are the
  original TRAINING subset; it is NOT an AMD-vs-DME classification cohort.
  It may serve a future external endpoint for lesion selection/coverage and
  cross-device behavior only, subject to annotation-compatibility review.
  No candidate model is evaluated on RETOUCH in this phase; any future
  confirmatory endpoint and its protocol must be locked BEFORE first use.
- No third-cohort acquisition occurs in Phase 1.

## 10. Reward-objective statement (replacing loose CMDP language)

The task objective: maximize terminal diagnostic evidence of the selected
set subject to a soft acquisition budget, implemented as a penalized
undiscounted-terminal + discounted-dense-shaping objective. We do NOT claim
a constrained MDP with enforced constraints; constraints enter as gates at
selection time (§8), not as Lagrangian optimization. PBRS is used only for
the lesion-coverage shaping channel with Φ(terminal)=0 (C7); the clinical
evidence channel is non-telescoping per-scan signed evidence (V2 §2.2
construction, re-verified for the new reachability graph). Ground-truth
lesion annotations appear ONLY in training rewards and offline evaluation —
never in observations or action masks (tested in G1).

## 11. Deliverables and reproducibility

All artifacts inside `v21_research\`: sealed protocol (this file),
implementation + configs, test results, run manifests (config, seed, fold,
git hash, wall time), machine-readable results (CSV/JSON), comparison
tables, figures, final scientific report separating findings from
hypotheses, post-work protection evidence. Every run command recorded in
`results/RUN_LOG.md`.
