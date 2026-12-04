# Literature Scout B — Degenerate Policy, Reward Shaping, Oscillation (Phases B2/B3/B4)

Prepared for the V2 rebuild audit of "Deep Reinforcement Learning for Adaptive OCT Scan
Analysis". Every external claim carries a full citation; every repo claim carries a file:line
anchor. Preprints are marked. Nothing in this report required touching frozen artifacts.

---

## 0. Repo-anchored problem statement (evidence, not re-derived)

| Failure mode | Repo evidence |
|---|---|
| Premature STOP (<2 selections) in 136/162 = 84.0% of §14A trajectories (45/46/45 per seed); 85.8% counting variants | `reports/system_evaluation/security_safety_audit.md:241`, `:269` |
| Zero-selection episodes 5/162 = 3.1% (1/1/3 per seed) | `reports/system_evaluation/security_safety_audit.md:242` |
| AMD3702: "repeated +32 / −32 navigation leading to truncation at 64"; truncations 3/4/4 across seeds | `reports/05d_a2_adaptivity_results.md:162`, `:175` |
| Zero-selection trajectories made the pre-registered A2/B adaptivity criteria non-evaluable | `reports/05d_a2_adaptivity_results.md:183`, `:232–233` |
| V1 lesion novelty term = `w_lesion · max(0, burden[pos] − covered_burden)` with running-max; "numerically negligible": max slice burden 0.1255, term ≈0.02/episode | `reports/05_reward_v2_design.md:38`, `:51` |
| Raw per-scan burden tiny; top-burden slice holds median 1.8% of volume burden → per-SELECT coverage gains O(0.01–0.03) | `reports/05_reward_v2_design.md:91–94` |
| Normalized coverage already specified for V2: `Coverage_t = (Σ burden_i)/B_v` clipped to [0,1], β·r_lesion capped at ≈2/episode | `reports/05_reward_v2_design.md:129–130`, `:178–186`, `:292` |
| AMD zero-burden accuracy 0.327 vs lesion+ 0.908; Spearman(burden, confidence) ≈ 0.69/0.70 | `reports/05_reward_v2_design.md:84–88` |
| Final config C4_step_high: w_clinical 1.0, w_lesion 2.0, step_cost 0.02, revisit_pen 0.05, w_terminal 1.0 | established known state (Phase 5c) |
| DRL net slower than full_volume in cached-embedding setting (−2.33 ms; decision overhead 1.385 ms/volume); encode-on-demand ≈15.6 ms/skipped scan | `reports/system_evaluation/latency.md:196`, `:224–226` |
| Zero-selection STOP "free positive reward" loophole previously found and closed (6/6 DME val volumes) | `reports/RECOVERY_VERIFICATION.md:136`; `reports/01_5_environment_correction.md:67` |
| Min-selection guard already exists somewhere in the pipeline: "premature-STOP min selections 2" | `reports/system_evaluation/security_safety_audit.md:75` |
| State vector is 1042-dim (layout documented) — whether it contains a visited-position mask and action history must be verified by the codebase specialist | `reports/system_evaluation/security_safety_audit.md:141` |

All of the above was produced under the EYE-level split (13 case_ids span splits), so all V1
predictive/degenerate-policy numbers are PRELIMINARY and must be re-established on the V2
patient-clean split before any V2 design decision is finalized.

---

## B2 — Adaptive / optimal stopping, information-gain rewards, budget-aware acquisition

### B2.1 Hartvigsen, Sen, Kong, Rundensteiner — "Adaptive-Halting Policy Network for Early Classification" (EARLIEST)
*Proc. 25th ACM SIGKDD, 2019, pp. 101–110. doi:10.1145/3292500.3330974.* Peer-reviewed.

The closest published analogue of this project's SELECT/STOP design: an RL halting policy
decides at each timestep whether to emit a classification from evidence seen so far or to wait,
jointly optimizing accuracy and earliness through a tunable trade-off parameter. EARLIEST is
the canonical demonstration that "stop when confident" RL is learnable, and its framework makes
the accuracy–earliness trade-off an explicit, user-controlled scalar rather than an accidental
emergent of reward weights.

Relevance: the OCT agent's degenerate immediate-STOP is exactly EARLIEST's failure mode when
the earliness pressure dominates. EARLIEST's published countermeasure pattern — terminal
accuracy reward computed from *all evidence collected so far*, plus an explicit per-step time
penalty whose weight is a design knob, plus joint training of halting policy and classifier —
maps 1:1 onto this project (frozen probe classifier + step_cost 0.02). It also legitimizes the
pre-registered InspectionRatio-style metric (earliness) as a first-class objective.

**Transferability verdict: HIGH.** Use as the framing citation for the V2 SELECT/STOP MDP and
for justifying a tunable earliness/accuracy weight instead of a fixed terminal reward.

### B2.2 Maicas, Carneiro, Bradley, Nascimento, Reid — "Deep Reinforcement Learning for Active Breast Lesion Detection from DCE-MRI"
*MICCAI 2017, LNCS, pp. 665–673. doi:10.1007/978-3-319-66179-7_76.* Peer-reviewed.

An RL agent navigates a 3D breast DCE-MRI volume and learns an explicit detection/termination
action, with a step penalty to encourage short trajectories and a terminal reward keyed to
localization quality. This is the canonical "active medical-image acquisition/navigation with
a learned stop" paper and establishes the standard action-set + step-cost + terminal-reward
template this project already follows.

Relevance: demonstrates (a) that a learned STOP in volumetric medical imaging is publishable
and standard, (b) that the step penalty is the accepted mechanism for trajectory-length
control, and (c) — important for V2 — that these papers evaluate against exhaustive-scan and
fixed-budget baselines, exactly the Central-1/Random-K frontier the Phase-5 report demands
(`reports/05_reward_v2_design.md:80–81`).

**Transferability verdict: HIGH** as design precedent and as required related work; LOW for
specific hyperparameters (different anatomy, distance-based terminal reward not applicable).

### B2.3 Ghesu, Georgescu, Mansi, Neumann, Hornegger, Comaniciu — "An Artificial Agent for Anatomical Landmark Detection in Medical Images"
*MICCAI 2016, pp. 229–237.* Peer-reviewed. Extended as Ghesu et al., "Multi-scale deep reinforcement learning for real-time 3D-landmark detection in CT scans", *IEEE TPAMI 41(1):176–189, 2019*. doi:10.1109/TPAMI.2017.2782687.

The foundational DQN-in-3D-medical-volumes line: dense distance-based shaping reward
(r = d_before − d_after), multi-scale/coarse-to-fine search in the TPAMI extension, and
oscillation-based termination (see B4). Essentially all subsequent medical-image navigation RL
(including this project) descends from this design.

Relevance: the dense distance shaping here is the prototype of "incremental progress toward a
target" rewards — the same family as the V2 incremental-coverage candidate (see B3 analysis,
where the PBRS formalization decides whether this is principled). TPAMI's multi-scale action
space is the published coarse-to-fine fix for slow/oscillatory fine search.

**Transferability verdict: HIGH** (design lineage + the oscillation/termination machinery, B4).

### B2.4 Efroni, Dalal, Scherrer, Mannor — "Confidence-Budget Matching for Sequential Budgeted Learning"
*ICML 2021, PMLR v139.* Peer-reviewed.

Formalizes sequential decision-making under an explicit resource budget with confidence
targets; provides regret-style guarantees for matching confidence requirements to budget.
Tabular/structured setting, far from deep RL on images.

Relevance: gives V2 the theoretical vocabulary for "inspection budget" claims and supports
framing InspectionRatio as a budget constraint rather than a reward term — an alternative to
the step_cost that is immune to reward-scale tuning.

**Transferability verdict: MEDIUM.** Cite for formalization; do not import the algorithm.

### B2.5 Graves — "Adaptive Computation Time for Recurrent Neural Networks"
*arXiv:1603.08983, 2016.* **Preprint.**

Learns, per input, how many computation steps to spend via a differentiable halting unit with a
ponder cost. Non-RL, but the canonical "learn when to stop" reference outside RL.

Relevance: conceptual support that halting depth is learnable and that the stopping budget
should be input-adaptive (relevant to §14A adaptivity: easy volumes should stop earlier — the
property V1 failed to show, `reports/05d_a2_adaptivity_results.md:232–238`).

**Transferability verdict: LOW–MEDIUM.** Background citation only.

### B2.6 Amodei et al. — "Concrete Problems in AI Safety"
*arXiv:1606.06565, 2016.* **Preprint** (canonical). Plus Krakovna et al., "Specification gaming: the flip side of AI ingenuity", DeepMind technical report/example catalogue, 2020.

Names reward hacking / specification gaming as first-class failure modes and catalogues
published cases where agents satisfy the letter of the reward (including ending episodes early
to avoid negative reward) while violating its intent.

Relevance: the V1 degenerate policy — STOP after ~1 scan while collecting the clinical terminal
reward 21/21 times — is textbook specification gaming of a terminal reward that does not
condition on evidence quantity. This literature reframes "the agent is broken" as "the reward
is misspecified", which is the correct V2 diagnosis given the Reward-V2 design history in
`reports/05_reward_v2_design.md:51–71` and the closed zero-selection loophole
(`reports/RECOVERY_VERIFICATION.md:136`).

**Transferability verdict: HIGH** as the interpretive frame; it dictates that the fix must
live in the extrinsic objective/constraints, not in exploration heuristics.

### B2.7 Negative finding — no direct precedent for RL B-scan selection in retinal OCT
Targeted searches found **no peer-reviewed work** where an RL agent sequentially selects
B-scans within an OCT volume for diagnosis. Closest neighbours: RL for OCT *acquisition*
control (defocus/motion correction; Xu et al. 2025, peer-reviewed, PMC12532345) and
transformer-based RL for *active k-space phase-encode selection* in MRI
(arXiv:2203.05756, 2022 — marked preprint/possibly MRM; verify before citing in a paper).

**Implication:** the project's core contribution is genuinely novel within OCT; the V2 paper
must position itself against the EARLIEST / Maicas / Ghesu lineage and state the OCT gap
explicitly. This is an asset, not a liability — but only if the degenerate policy is fixed,
because a novel-but-degenerate agent is not a contribution.

---

## B3 — Reward shaping: PBRS, coverage, normalization, the tiny-signal problem

### B3.1 Ng, Harada, Russell — "Policy Invariance under Reward Transformations: Theory and Application to Reward Shaping"
*ICML 1999.* Peer-reviewed. The foundational result: adding F(s,a,s′) = γΦ(s′) − Φ(s) leaves
the optimal policy set unchanged.

Relevance: this is the decision tool for the V2 reward debate. Two immediate consequences:

1. **Incremental coverage is (almost) PBRS.** Define the potential Φ(s_t) = Coverage_t
   (normalized, per `reports/05_reward_v2_design.md:129–130`). Then
   F = γ·Coverage_{t+1} − Coverage_t ≈ ΔCoverage (for γ≈1). So "incremental coverage gain" as a
   per-SELECT shaping term is the potential-based form of coverage and inherits the
   policy-invariance guarantee.
2. **PBRS cannot fix a degenerate optimum.** Policy invariance cuts both ways: if stopping
   after one scan is optimal under the extrinsic reward, no PBRS term will change that — PBRS
   only changes learning speed. The V1 evidence (84% premature STOP, security_safety_audit.md:241)
   is therefore an *objective misspecification*, and the fix must be in the extrinsic terminal
   reward (e.g., condition w_terminal on evidence quantity/coverage) or in constraints
   (min-selection gating, already partially present, security_safety_audit.md:75). Any V2
   proposal that offers shaping as the *sole* fix for premature STOP should be rejected on
   Ng et al. 1999 grounds.

Pitfalls of the PBRS form of incremental coverage (must be recorded in V2 design):
- **γ < 1 asymmetry:** with F = γΦ(s′) − Φ(s), equal coverage gains are worth γ^t as much at
  step t — the agent is biased toward early SELECTs. With 512 B-scans and typical
  trajectories ≪ 100 steps the effect is small at γ = 0.99 but non-zero; document γ.
- **Telescoping:** the episode sum of F is γ^T·Coverage_T − Coverage_0, i.e. only *final*
  coverage matters in total. That is exactly what you want, but it also means the shaping
  cannot reward "explored broadly then abandoned" — fine here.
- **Terminal bookkeeping:** if the episode can end by truncation (AMD3702 case,
  `reports/05d_a2_adaptivity_results.md:162`), bootstrap vs. terminal handling of Φ must be
  consistent or the telescoping sum leaks reward at truncation.
- **Non-potential variants are not protected.** V1's running-max novelty
  (`reports/05_reward_v2_design.md:38`) is order-dependent and NOT of PBRS form — it changes
  the optimal policy in uncontrolled ways. V2 must use ΔCoverage (PBRS) or terminal-only
  coverage, not running-max deltas.

**Transferability verdict: HIGH — binding design constraint for V2.**

### B3.2 Wiewiora — "Potential-Based Shaping and Q-Value Initialization are Equivalent"
*JAIR 19:205–208, 2003.* Peer-reviewed.

Shows PBRS is equivalent to initializing Q(s,a) with the potential. Relevance: explains why a
well-designed coverage potential can alternatively be folded into Q-initialization for the
Dueling DDQN — a cheap implementation trick that avoids per-step reward surgery, and a
sanity check that any PBRS term added to rewards has a predictable effect (biasing initial
value estimates, washed out asymptotically).

**Transferability verdict: MEDIUM.** Useful implementation note for the V2 DDQN agent.

### B3.3 van Hasselt, Guez, Hessel, Mnih, Silver — "Learning Values across Many Orders of Magnitude" (PopArt)
*NeurIPS 2016.* Peer-reviewed.

Adaptively normalizes value targets while preserving unnormalized outputs; explicitly
motivated by the harm of DQN-style reward clipping, which collapses reward magnitudes and
changes the objective (clipped rewards make all positive events equivalent).

Relevance — the tiny-signal problem (burden ≤0.009 raw; per-SELECT ΔCoverage O(0.01–0.03) per
`reports/05_reward_v2_design.md:91–94`):
- **Do not clip rewards** (Mnih et al. 2015 Atari convention) — it would quantize the lesion
  term to the same value as everything else or to zero.
- **Do not naive z-score the burden signal**: burden is heavy-tailed and mostly zero
  (zero-burden volumes exist, `reports/05_reward_v2_design.md:185–187`), so running std is
  tiny/unstable and normalization amplifies noise exactly where the signal is sparse.
- The chosen fix — divide by per-volume total B_v to get Coverage ∈ [0,1], with the
  B_v = 0 case defined as "undefined, r_lesion ≡ 0" (`reports/05_reward_v2_design.md:129–132`,
  `:185–187`) — is the *correct* published-style solution: bounded, scale-free, no running
  statistics. PopArt is the fallback if a single value head must learn the heterogeneous
  clinical/lesion/step scales jointly, but per-term normalization is simpler and already
  specified.

**Transferability verdict: MEDIUM–HIGH.** Confirms the V2 design choice; guards against two
attractive-but-wrong normalization shortcuts.

### B3.4 Bellemare, Srinivasan, Ostrovski, Schaul, Saxton, Munos — "Unifying Count-Based Exploration and Intrinsic Motivation"
*NeurIPS 2016.* Peer-reviewed.

Pseudo-counts generalize visit counts to large state spaces; reward ∝ 1/√N̂(s).

Relevance: the current flat `revisit_pen = 0.05` is an ad-hoc member of the count-based
family. Literature says the principled version is (a) **episodic** counts (reset each volume —
the position visited twice in one volume is redundant; a position visited in a *different*
volume is not), and (b) **count-escalating**, not flat: penalty ∝ visit count (or bonus ∝
1/√N). A flat 0.05 against a clinical reward of 1.0 is only 5% of one correct terminal and
clearly did not prevent ±32 ping-pong. Also note: within-episode count penalties are *not*
potential-based (they depend on history, i.e. on the augmented state) — they deliberately
change the optimal policy, which is acceptable here *if* the augmented state (visit counts /
visited mask) is in the observation, otherwise the MDP is non-Markovian and Q-learning has no
stationary target. This ties B3 to B4 fix #1.

**Transferability verdict: HIGH** for the revisit-penalty redesign (episodic + escalating).

### B3.5 Badia, Sprechmann, Vitvitskyi, Guo, Piot, Kapturowski, Tieleman, Arjovsky, Pritzel, Bolt, Blundell — "Never Give Up: Learning Directed Exploration Strategies"
*ICLR 2020.* Peer-reviewed.

Separates **episodic** novelty (resets each episode; implemented via episodic memory) from
lifelong novelty, and shows conflating the two causes pathologies.

Relevance: directly informs the revisit-penalty scope question — penalties for re-selecting an
already-selected B-scan must be episodic (per-volume), while cross-episode/lifelong novelty is
irrelevant to a finite fixed volume set (and would incorrectly discourage re-inspecting the
same anatomical position across different patients).

**Transferability verdict: MEDIUM–HIGH.** Cite for episodic-vs-lifelong penalty design.

### B3.6 Circularity warning — do not shape with probe-classifier confidence
Spearman(burden, confidence) ≈ 0.69 (`reports/05_reward_v2_design.md:88`) makes "confidence
gain" a tempting potential. This is a Goodhart/specification-gaming hazard (B2.6): the agent
would learn to seek states where the frozen probe *is* confident rather than states that are
informative, and since the probe is frozen the agent can only exploit its quirks — a learned
approximation of the AMD3702 pathology. The repo's own lesion-asymmetry evidence (AMD
zero-burden accuracy 0.327, `reports/05_reward_v2_design.md:84–87`) shows confidence and true
informativeness decouple in exactly the hard subgroup. **Recommendation: lesion coverage
(ground-truth-derived, training-time only, post-hoc at eval per
`reports/05_reward_v2_design.md:306–307`) is the only defensible dense signal; confidence-based
shaping should be explicitly excluded in V2.**

---

## B4 — Oscillation prevention in DRL navigation (ranked, simplest first)

Repo target: AMD3702 ±32/∓32 ping-pong → truncation at 64 steps → zero-selection → wrong
predictions (`reports/05d_a2_adaptivity_results.md:162`, `:175`; security_safety_audit.md:242).

The medical-imaging RL literature's standard: **oscillation detection is the most commonly
used termination criterion in RL navigation of medical volumes** — Alansary et al. ("Evaluating
Reinforcement Learning Agents for Anatomical Landmark Detection", *Medical Image Analysis
53:156–164, 2019*, peer-reviewed) state "we adopt the oscillation property to terminate the
search process"; Alansary et al. MICCAI 2018 (view planning, pp. 277–285) terminate "when
oscillation is detected"; Ghesu et al. TPAMI 2019 use the same; and the peer-reviewed review by
Hu et al. ("Reinforcement learning in medical image analysis: concepts, applications,
challenges and future directions", 2022/2023, PMC9924115; arXiv:2206.14302) notes "the most
commonly used criteria adopted now is the happening of oscillation". **Important inversion for
this project:** in landmark detection oscillation signals *convergence* (stop = success);
here oscillation signals *failure to commit* (stop = forced terminal decision or abstention).
The mechanism transfers; the semantics must be flipped.

### Ranked fixes (scientific justification + implementation cost)

1. **Make the state Markov: put visited-position mask and recent-action history into the
   observation.** Cost: state-vector change only. Justification: Mnih et al. 2015 (Nature)
   frame stacking as the standard Markov-ification trick; and a directly medical precedent —
   the stroke collateral-flow RL ROI detector feeds "the last four states visited by the agent
   to the network to prevent the agent from getting stuck in a loop" (Tetteh et al., 2022,
   peer-reviewed, PMC9990868, §2.1.2, quote verified). Root-cause argument: a deterministic
   policy over a state that doesn't record visits *cannot* avoid ±32 cycles — the oscillation
   is the expected fixed point, not an anomaly. ACTION for codebase specialist: verify what
   the 1042-dim state (security_safety_audit.md:141) currently contains; if no visited mask /
   action history exists, this is the single highest-leverage V2 change.
2. **Oscillation detector → forced terminal decision.** Cost: ~20 lines of env logic.
   Detect sign-alternating net displacement over a sliding window (e.g. |Σ actions| < ε over
   w steps); then force STOP (if ≥1 selection) or force SELECT-at-current-position (never emit
   a zero-selection trajectory). Published precedent: Alansary MedIA 2019; Ghesu TPAMI 2019;
   Alansary MICCAI 2018 (all above). This also structurally eliminates the 3.1% zero-selection
   failure mode and rescues A2/B evaluability.
3. **Escalating episodic revisit penalty.** Cost: reward-term change only. Flat 0.05 →
   penalty proportional to the visit count of the target position, reset per volume.
   Justification: Bellemare et al. 2016 (count-based, B3.4), Badia et al. 2020 (episodic
   scope, B3.5). Requires fix #1 (counts must be observable) to keep the MDP Markovian.
4. **Invalid-action masking at decision time.** Mask the exact reverse action (and optionally
   already-selected positions) from the ε-greedy/argmax choice. Justification: Huang &
   Ontañón, "A Closer Look at Invalid Action Masking in Policy Gradient Algorithms", *FLAIRS
   2022* (arXiv:2006.14171; peer-reviewed) — proves masked action distributions yield valid
   gradients; for value-based agents masking at action selection is the standard, cheaper
   analogue. Caveat: masking *navigation* directions risks walling the agent off from
   legitimate re-crossings of a 1-D index axis; mask SELECT-repeats and STOP-until-min-selection
   before masking movement.
5. **Temporal commitment / action repetition.** Force the chosen navigation action to persist
   for k steps (or learn k): Sharma, Lakshminarayanan, Ravindran, "Learning to Repeat: Fine
   Grained Action Repetition for Deep Reinforcement Learning" (FiGAR), *ICLR 2017*
   (peer-reviewed). A ±32 flip-flop becomes impossible within a commitment window; also
   reduces decision overhead (relevant to latency.md:208 finding that navigation is pure
   overhead). Cost: small env/wrapper change; risk: overshooting targets on a 1-D axis —
   mitigated because the axis is index-ordered and targets are broad.
6. **Policy Inertia Controller (PIC).** Chen, Tang, Hao, Liu, Meng, "Addressing Action
   Oscillations through Learning Policy Inertia", *AAAI 2021, 35(8):7020–7027* (peer-reviewed).
   Explicitly targets action oscillation in *discrete-action* DRL by learning when to repeat
   the previous action. The most on-point published algorithm for the exact AMD3702 symptom —
   but heavier machinery than #1–#5; use only if the simple fixes fail.
7. **DRQN.** Hausknecht & Stone, "Deep Recurrent Q-Learning for Partially Observable MDPs",
   arXiv:1507.06527, 2015 (**preprint**, widely cited). Replace history features with an LSTM
   over the decision stream. Superset of fix #1 with proper credit assignment over long
   horizons; significantly changes training (sequence replay, burn-in). Only if history
   features prove insufficient.
8. **Coarse-to-fine / multi-scale action space.** Ghesu et al. TPAMI 2019 (B2.3): navigate at
   coarse scale, refine locally. Elegant for 512 B-scans (e.g. ±64/±16/±4 or scale-selection
   actions) but is an environment redesign; last resort.

**Recommended V2 minimal package: #1 + #2 + #3** (Markov state, oscillation-forced terminal,
escalating episodic revisit penalty). All three are individually published, jointly cover
cause (#1), symptom (#2), and incentive (#3), and none requires retraining infrastructure
changes beyond the env/state.

---

## Critical flags for the other specialists and the user

1. **Shaping cannot fix premature STOP (Ng et al. 1999 invariance).** The terminal/extrinsic
   objective must condition reward on evidence quantity (min selections, or coverage-gated
   terminal bonus). Challenge any V2 proposal whose only anti-degeneracy mechanism is a
   shaping term or an exploration bonus.
2. **The oscillation literature's semantics are inverted vs. this project.** Landmark-detection
   papers terminate *successfully* on oscillation; here oscillation must force a terminal
   *decision*, never a free pass. Blindly copying "stop on oscillation" without the flip would
   re-introduce the zero-selection reward loophole that was already closed once
   (`reports/RECOVERY_VERIFICATION.md:136`).
3. **Truncated episodes currently have no defined terminal outcome** (AMD3702 pattern,
   `reports/05d_a2_adaptivity_results.md:162`). V2 must specify the reward/eval handling of
   truncation explicitly; otherwise PBRS telescoping leaks (B3.1 pitfalls) and zero-selection
   trajectories keep contaminating adaptivity metrics (`reports/05d_a2_adaptivity_results.md:183`).
4. **Speed is not the motivation.** The measured latency result (DRL slower than full-volume
   when embeddings are cached, `reports/system_evaluation/latency.md:224–226`) means the
   EARLIEST-style "earliness saves computation" story does not hold in this deployment
   setting. V2's scientific claim should be evidence-efficiency/adaptivity (coverage per scan,
   patient-adaptive inspection depth), matching the Phase-5 reframing
   (`reports/05_reward_v2_design.md:80–81`). Flag to whoever owns the V2 narrative.
5. **No OCT B-scan-selection precedent exists** (B2.7): claim the novelty, cite the
   EARLIEST/Maicas/Ghesu lineage, and expect reviewers to ask "why did V1 degenerate?" — the
   degenerate-policy analysis is now a mandatory part of the paper, not an embarrassment.
6. **All degenerate-policy numbers are from a leaked eye-level split.** The mechanisms
   (specification gaming of terminal reward; non-Markovian state; undersized flat revisit
   penalty) are structural and will persist on a patient-clean split, but the *magnitudes*
   (84%, 3.1%) must be re-measured on V2 splits before being quoted.
7. **Verify state-vector contents before B4 work.** If the 1042-dim state
   (security_safety_audit.md:141) already contains a visited mask and action history, fix #1
   is moot and the ranking above promotes #2/#3; this was not verifiable from reports alone.
