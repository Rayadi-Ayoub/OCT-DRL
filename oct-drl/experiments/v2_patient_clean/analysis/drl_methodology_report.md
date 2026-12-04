# DRL Methodology Analysis — Reward decomposition, STOP economics, state sufficiency, oscillation

Specialist: DRL Methodology Analyst (Problems 2/3/4). Read-only analysis of
existing artifacts. All scripts and outputs under
`experiments/v2_patient_clean/analysis/` (`a1..a4_*.py`, `out/*.json`).
No tracked files modified; no retraining; `data/splits/test.csv` untouched;
all design-relevant numbers computed on train+val only.

Frozen artifacts cited:
- Env: `src/env/oct_navigation_env.py` (Reward V2 lines 41–51, 286–308, 310–362)
- Config: `runs/5c_level6/C4_step_high/seed1/run_config.json`
  (v2; w_clinical 1.0, w_lesion 2.0, step_cost 0.02, revisit_pen 0.05,
  w_terminal 1.0, invalid_pen 0.05, γ=0.99, max_steps 64)
- Traces: `runs/5c_level6/C4_step_high/seed*/val_traces_ep*.jsonl`
  (frozen checkpoints: seed1 ep3000 / seed2 ep4500 / seed3 ep4000, per
  `results/final_test/final_test_summary.json` and §14A metadata)
- §14A: `results/5d_adaptivity/C4-S{1,2,3}/adaptivity_result.json`
- Phase 4: `results/phase4/slice_predictions.csv`, `reports/04_single_scan_informativeness.md`

---

## 1. Reward decomposition (Problem: reward structure)

Per-episode component means across the three frozen C4 policies
(162 val episodes, `out/a1_reward_decomposition.json`):

| component | mean | p95 | max | frac zero |
|---|---|---|---|---|
| r_clinical | **+0.489** | +0.693 | +0.693 (= bound) | 0.03 |
| r_lesion | **+0.017** | +0.059 | +0.089 | 0.22 |
| r_step | −0.214 | −0.020 | −0.020 | 0 |
| r_revisit | −0.264 | 0.000 | 0.000 | 0.87 |
| r_terminal | +0.839 | +0.998 | +0.998 | 0.08 |

- **The lesion term is negligible in practice: 3.4% of the clinical term**
  (0.0168 vs 0.489; `a1…json: _frozen_C4_lesion_vs_clinical`), mean coverage
  achieved = 0.84% of volume burden. Lesion exceeds clinical in only 7.4% of
  episodes. The V2 normalization (coverage = Σ selected burdens / B_v) is
  functioning as designed — the negligible magnitude is caused by the
  POLICY selecting ~1 scan, not by a coefficient bug: top-slice share of
  volume burden is a median 1.8% (verified from embeddings: train median
  1.77%, val 1.87%; matches `reports/05_reward_v2_design.md:91-92`), so one
  SELECT can only harvest ≈ 2.0 × 0.018 ≈ 0.036.
- **Correction to "known state"**: "raw per-scan burden ≈ ≤0.009" is an
  UNDERSTATEMENT. Measured from the embeddings: per-scan burden mean 0.004
  but p99 = 0.05–0.11 and max = 0.125 (val) / 0.083 (train). The design
  report's "max slice burden 0.1255" (05_reward_v2_design.md:51) is correct.
  The ≤0.009 figure should not be reused in V2 documents.
- r_revisit is the second-largest cost (−0.22…−0.32/episode): the frozen
  policy wastes 16–24% of its gross positive reward on revisits even in
  successful stop episodes (e.g. move past the target then step back).
- Evolution (`_evolution_C4_seed1`): by ep 1250 the policy had already
  collapsed to the 1-scan regime (frac_stop 0.89, mean n_selected 1.09);
  components are flat ep1250→ep5000. The degenerate policy is a stable
  attractor reached early, not a late-training artifact.
- Ablations: C0_ref (step 0.01) and C6_revisit_high (revisit 0.1) show the
  same lesion/clinical ratio (lesion ≈ +0.015–0.017 everywhere) and the same
  n_sel<2 collapse (0.57–1.00 across seeds) → the collapse is robust to ±2×
  perturbations of the cost coefficients.

## 2. STOP economics (Problem: premature STOP is reward-rational)

**The clinical channel telescopes** (env lines 315–321): Σ r_clinical over an
episode = w_clinical·(logp_true(final g) − log 0.5) ≤ **+0.6932 total, no
matter how many scans are selected**. Observed max = 0.69315 exactly; 67% of
frozen-policy episodes are within 0.02 of the bound — i.e., **one good scan
exhausts the entire clinical reward channel**.

Empirical returns by structure (frozen policies, `out/a2_stop_economics.json`):

| structure | n | mean return |
|---|---|---|
| stop, 1 selected | 136 | **+1.29** |
| stop, 2 selected | 11 | +1.46 |
| truncated (any) | 13 | **−3.6 … −4.9** |

Counterfactual value of a 2nd SELECT (frozen probe, val split, first scan =
Central-1): after the central scan, mean p_true = 0.938 (median 0.9997).
ORACLE second scan (best of all 511 positions — an upper bound no policy can
reach): median Δlogp = **0.0002**, mean 0.114; only **22% of val volumes**
have oracle Δlogp > step_cost 0.02 — and those are exactly the volumes where
the first scan failed (AMD3702-type). Full-volume pooling makes logp WORSE
than Central-1 on average (−0.041).

**The incentive, as an inequality.** After a first SELECT with pooled logp
L₁, an extra SELECT requiring one move to an unvisited scan is rational iff

  w_clinical·Δlogp  >  2·step_cost  +  revisit_pen·1{revisit}
                       + w_terminal·(1/N)·1{correct}
  Δlogp             >  0.04 + 0.002 ≈ 0.042   (frozen coefficients, N=512)

but Δlogp ≤ −L₁ ≈ 0 whenever the first scan is already correct (p≈1).
Meanwhile STOP pays w_terminal·max(0.2, 1−m/N) ≈ **+0.99 immediately**,
whose sensitivity to extra inspection is only 1/512 ≈ 0.002/scan — the
efficiency term differentiates episode lengths by ~0.1 across the whole
budget, i.e. it is not a real stopping pressure. Discounting (γ=0.99) adds a
second structural push: PV(+1 terminal) = 0.98 at t=2 vs 0.53 at t=64 — a
guaranteed ~0.45 present-value bonus for stopping early
(`a2…json: discounting`).

**Conclusion: the 1-scan degenerate policy is the RATIONAL optimum of the
frozen reward surface**, not an exploration failure. For ~78% of val volumes
no reachable second scan clears the 0.042 bar. Three compounding causes:
(i) clinical bonus is bounded (0.693) and capturable by a single scan;
(ii) terminal +1 is (nearly) length-insensitive and immediately collectible;
(iii) γ<1 discounts everything that requires navigation. The reward surface
pays for being right, not for gathering evidence.

## 3. State sufficiency (Problem: the task is too easy at the observation level)

From Phase-4 artifacts (`out/a3_state_sufficiency.json`, train+val rows of
`results/phase4/slice_predictions.csv`):

- Single-slice accuracy by position decile (AMD): 0.21–0.23 at the periphery
  → 0.87 at decile 5 (center). DME: 0.92–1.00 everywhere (flat).
- **A memoryless position-only rule** ("go to the central decile") needs no
  observation content at all: Central-1 = 0.938 train / 0.944 val / 1.000
  test (report 04 §1). The navigation MDP is solvable by an open-loop policy
  on the position scalar p_t alone.
- z_t content at a random reset position: slice acc 0.678; 50.4% of slices
  have p_true < 0.6 — the reset scan is usually uninformative for AMD, so
  the observation at reset does NOT trivialize per-volume decisions, but it
  doesn't need to: position does.
- z_t IS locally predictive: lag-8 autocorrelation of per-slice correctness
  = 0.55 (median 0.64) — short moves suffice for search; the ±1/±8/±32
  action set is well matched to the signal's spatial smoothness.
- Lesion-negative slices: AMD 0.338 acc (below base rate) vs lesion+ 0.893;
  DME 0.960 vs 0.994 (report 04 Q8: DME separable without annotated lesion —
  global morphology or dataset cue, unresolved). Spearman(burden, p_true):
  AMD 0.69, DME 0.70 (train+val recomputation matches report 04).
- **Verdict: classifier strength + position prior make multi-scan evidence
  unnecessary for diagnosis.** Combined with §2, the DRL problem as posed has
  a degenerate global optimum: navigate to center (or anywhere for DME),
  SELECT once, STOP. "Adaptive evidence acquisition" cannot be demonstrated
  on this task/reward combination — accuracy is saturated by Central-1 and
  the reward pays nothing extra for coverage. The only genuinely adaptive
  sub-problem is AMD lesion search (lesion+ slices 0.89 vs 0.34), which the
  lesion-coverage channel was designed to reward but at 3.4% of the clinical
  term it cannot shape behavior.

## 4. Oscillation mechanism (AMD3702 ±32 loop)

Reconstruction from `results/5d_adaptivity/C4-S*/adaptivity_result.json`
(9 AMD3702 trajectories; env-replay rewards match the analytic reconstruction
to 1e-9, `out/a4_oscillation.json`):

- The loop: e.g. C4-S1/R0 — 128→160→192→224→232→240, then 232↔200 for 58
  steps. Realized reward ≈ **−4.18** (64 × −0.02 step + 58 × −0.05 revisit;
  truncation pays no terminal). Per-cycle (2 moves): −0.14. All 5 move-only
  loops land at −3.98…−4.38 — the worst outcomes in the entire trace
  distribution (worse than an invalid-STOP cascade, far worse than a wrong
  terminal −0.99).
- **Why the revisit penalty doesn't break it**: the penalty IS charged every
  loop step, but the Q-network values the loop moves at **Q ≈ +1.2…+1.5**
  while Q(SELECT) ≈ +1.1 and Q(STOP) ≈ +1.2 at the same states (mean over
  the 64 states, all 9 trajectories; e.g. at pos 128: Q(+32)=1.435 vs
  Q(SELECT)=1.170). At 100% of loop states the taken move outranks SELECT.
  The Bellman fixed point of the loop would be −0.07/(1−0.99) = −7; Q≈+1.2
  means these state-action values were never trained — the loop states are
  off the training distribution (on train volumes the policy stops in ~7
  steps and never generates 58-revisit episodes), and bootstrapping
  (Q(s,+32) ← γ·maxₐQ(s',a) where s' is another never-seen loop state)
  sustains mutually inflated estimates. **This is value-function
  extrapolation failure, not a reward-design failure**: the reward signal at
  −4.2 is unambiguous, it just never reaches these weights.
- Volume context: AMD3702 is a pathological case for the probe — slice acc
  0.223, central slice WRONG (p_true 0.145), max burden only 0.0039 at slice
  365. The volume sits in the 22% where a 2nd scan IS worth >0.042 (oracle
  Δlogp up to 1.79) — precisely the volumes where adaptivity matters most
  are where the policy degenerates.
- **Immediate-reversal action masking** (mask any move landing on the
  position visited at t−1), tested with the frozen checkpoints, greedy
  rollouts on the 9 AMD3702 starts: breaks the ±32 loop in **9/9** cases and
  produces ≥1 SELECT in 8/9 (vs 4/9 unmasked); episode reward improves in
  9/9 (mean −3.39 → −1.84; 7/9 land at −1.1…−1.8, the exceptions being
  C4-S1/R0 at −3.28 and C4-S3/R2, which degrades into invalid-STOP
  spam: 40 consecutive invalid STOPs, −3.88). **All 9 still truncate** — the
  policy never STOPs on this volume even when the loop is gone. Masking is a
  mechanical guardrail (bounds worst-case reward), not a fix: the underlying
  Q-ranking pathology (moves > STOP > SELECT on this volume) is untouched.

## 5. Interventions (per problem, simplest first)

**P1 — reward decomposition / lesion term**
- I1: Reweight evidence gathering so coverage is worth collecting: raise
  effective lesion share (w_lesion 2→~10 at current coverage rates, or
  re-express r_lesion per-unit-coverage so a typical SELECT yields O(0.1)).
  Expected effect: multi-scan episodes become competitive with 1-scan STOP on
  AMD volumes. Risk: lesion reward is ground-truth-derived — over-weighting
  invites burden-chasing disconnected from diagnosis; keep ≤ clinical total.
- I2: Make the terminal efficiency gradient real: replace
  max(0.2, 1−m/N) (gradient 0.002/scan) with a per-selected-scan evidence
  cost, or scale terminal by selected-evidence quality. Expected effect:
  restores a price on redundant SELECTs without touching correctness payoff.
  Risk: changes the meaning of the headline InspectionRatio metric; all V1
  comparisons must be recomputed.

**P2 — premature STOP**
- I3: Un-bound the clinical channel: reward per-SELECT *confidence-weighted
  novelty* (e.g. Δlogp measured against a per-scan baseline instead of a
  telescoping pooled baseline), or add an explicit evidence-count bonus up
  to k scans. Expected effect: the Δlogp > 0.042 inequality becomes
  satisfiable after a correct first scan. Risk: reward hacking (SELECT
  spam); needs the step cost as counterweight and a cap.
- I4: Remove the discount push toward early STOP: γ 0.99→1.0 (episodic,
  ≤64 steps — discounting is not needed for stability at this horizon) or
  pay terminal undiscounted. Expected effect: eliminates the guaranteed
  ~0.45 PV bonus for stopping at t=2 vs t=64. Risk: minor optimization
  changes; with γ=1, loops accumulate unbounded negative return → training
  may actually fix oscillation Q-values faster (loop states become worth
  −∞-ish and get corrected IF visited — see P4 caveat).
- I5 (diagnosis-task fix, strongest): make the downstream task require
  multi-scan evidence — e.g. report lesion coverage/extent as a scored
  output, or use evidence_noise>0 (env line 113-115: probe noise σ/√k makes
  single-scan probe accuracy strictly worse than k-scan). Expected effect:
  1-scan episodes stop being accuracy-optimal by construction. Risk:
  changes the evaluation task; must be re-pre-registered; classifier head
  may need recalibration (allowed in V2 with patient-clean retraining).

**P3 — task too easy / state sufficiency**
- I6: Evaluate adaptivity ONLY on the hard subset (AMD, lesion-search
  framing; per report 04 Q9: accuracy claims must rest on
  efficiency/coverage, not accuracy). Expected effect: the V2 claim becomes
  falsifiable. Risk: smaller effective cohort; with eye-level leakage fixed
  the per-class counts shrink further — power analysis needed (flag to
  data-splitting specialist).
- I7: Randomize/hide the position prior in V2 (variable informative-slice
  location across cohorts, or remove p_t from the observation) so a
  position-only open-loop policy cannot saturate the task. Expected effect:
  forces z_t content to be used. Risk: may be clinically artificial
  (macula-centered scanning is realistic); document as an ablation instead
  if so.

**P4 — oscillation**
- I8: Immediate-reversal action mask at train AND eval time (mask moves
  landing on the t−1 position). Evidence: breaks 9/9 loops, ≥1 SELECT in
  8/9, mean episode reward −3.39 → −1.84 on the 9 AMD3702 starts. Expected effect: eliminates the
  zero-selection truncation mode mechanically. Risk: does NOT restore
  STOP/SELECT behavior (9/9 still truncated in the test) — treat as a
  safety floor, not a solution; masking at train time also changes the
  MDP support and must be declared in methods.
- I9: Truncation-aware training signal: on truncation with no valid STOP,
  bootstrap with a penalty terminal (−1) or mask loop states in the replay
  buffer; alternatively n-step returns to propagate the −4.2 realized cost
  into the loop states' Q-values. Expected effect: attacks the actual cause
  (untrained off-distribution Q-values inflated by bootstrapping). Risk:
  requires retraining (V2 scope); n-step targets are noisier.
- I10 (cheap, diagnostic): add invalid-STOP spam to the masked-rollout
  guardrails — the C4-S3/R2 masked run replaced the loop with 40 invalid
  STOPs, showing each guardrail displaces the degeneracy rather than curing
  it; any V2 guardrail needs a paired reward change from P2.

## 6. Challenges for other specialists / the user

1. The "burden ≤ 0.009" figure in the known state is wrong as a max (true
   per-scan max 0.125; ≤0.009 is closer to a mean). Check which quantity V2
   documents cite.
2. Data specialist: 22% of val volumes are the only ones where adaptivity
   has positive reward value; if V2's patient-clean split shrinks this hard
   subset, ALL adaptivity metrics lose power. Pre-compute the hard-subset
   size before freezing the V2 split.
3. The eye-level leakage (13 case_ids across splits) also inflates the
   Phase-4 single-scan numbers that ground P3 (Central-1 = 1.000 on a leaky
   test). Phase-4-style analysis should be rerun on the V2 split before
   reusing "task too easy" quantitatively — directionally it will hold
   (DME flatness is a cohort property) but the 1.000 will not survive.
4. Reward-V2's terminal sign convention pays +1·efficiency for a correct
   1-scan stop and −1·efficiency for wrong — combined with telescoping
   clinical, the agent's optimum is provably myopic. Any V2 reward review
   should start from the inequality in §2, not from coefficient tuning:
   C0/C4/C6 ablations show ±2× coefficient changes do NOT escape the
   attractor.
5. The frozen Q-networks overestimate by ~5.4 units on off-distribution
   states (Q≈+1.2 vs realized −4.2). Latency/system specialist: any
   deployment narrative must note the policy has unbounded-failure modes
   (zero predictions on truncation) that accuracy-at-stop metrics hide.
