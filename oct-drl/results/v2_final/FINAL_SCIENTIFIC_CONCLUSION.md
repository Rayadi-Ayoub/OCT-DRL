# V2 (Patient-Clean) — Final Scientific Conclusion

**Status: FINAL. Assembled after the one-time TEST unseal
(2026-10-25T14:31:21Z, `data/splits/v2/TEST_ACCESS_LOG.md` entry 1). The
decision freeze of `reports/v2_final_test_protocol.md` §7 is in force: all
three frozen R12 replicates are reported regardless of outcome, and a mixed
result stands as the final result.** Every number below is quoted from a
frozen artifact (cited inline); nothing was recomputed. Statistical frame:
n = 21 labeled TEST volumes (13 AMD / 8 DME) → Wilson 95% half-widths
≈ ±13–20pp; all TEST diagnostic statements are interval statements.

The contribution under evaluation is the **DRL agent** — a Dueling Double
DQN (Reward V3 / R12 coefficients) that navigates a 512-B-scan OCT volume,
SELECTs a small evidence set, and learns when to STOP. AMD/DME
classification by a frozen, hash-pinned probe is only the downstream
evaluation instrument.

## (1) Did the agent learn adaptive sequential exploration — informative selection, efficient stopping, diagnostic preservation?

**Largely yes on behavior; preservation yes at the operating point; "informative" only weakly.** The V1 degeneracy is ended: mean selections rose from 1.06 (V1) to **3.72** scans/volume, premature STOPs fell from 84% to **6.3%** of episodes, and STOP is genuinely learned — **60.8%** of the 189 TEST episodes end in a deliberate STOP (per seed 50.8/54.0/77.8%) with zero oscillation under the frozen navigation metric (`results/v2_final/test_diagnostics.json:navigation`). Diagnostic information is preserved at a tiny inspection budget: seeds 1 and 2 reach **19/21** [0.750, 1.000] — above the dense pooled ceiling of 18/21 on test (and 16/18 and 13/18 vs the 12/18 ceiling on validation) — at InspectionRatio ≈ **0.04**. The "identifies informative B-scans" sub-claim is only weakly supported: the lesion-coverage advantage over matched Random-K is positive on all three seeds (+0.00245/+0.00304/+0.00171) but tiny in absolute terms (~0.01 burden mass), and first-SELECT position does not correlate with max-burden position (Spearman ρ = 0.044, p = 0.56).

## (2) The honest headline is mixed

The learned policy works as designed behaviorally, but it is **not** the
best way to classify these volumes. **Attention-MIL is a strong non-RL
competitor** (validation bag-level 15–16/18, mean 0.852 [0.686, 1.000];
topK K=10 seed-mean 0.907) — and its TEST evaluation **could not be
performed because the frozen MIL weights were never persisted before the
unseal** (`attention_mil_v2.py` contains no `torch.save`; verified at
unseal). This is a pipeline lesson, stated plainly: an artifact intended
for a one-time terminal evaluation must be persisted and hash-pinned
*before* the seal, exactly as the DRL checkpoints and probe were.
**Uniform-K matches the weaker DRL seed** at low budgets (0.810/0.857 at
K=2/5 vs seed0 prefix 0.619). DME remains **probe-limited** (DME recall
0.75 on seeds 1/2, 0.625 on seed 0, vs AMD 1.0; pooled calibration ECE
0.126). Trajectories are inefficient: **87.1% of SELECT actions are
duplicate SELECTs**, stopped episodes stop late (mean 85.4% of the 64-step
budget), and 39.2% of episodes still truncate.

## (3) Leakage correction consequences

V1's 21/21 TEST result was **leakage-inflated** (the Tampu-effect class of
same-eye leakage): 29 of 135 case keys (21.5% of the cohort) spanned more
than one V1 split, so same-eye repeat scans sat on both sides of the
train/test boundary (`reports/v2_patient_split_audit.md`;
`reports/v2_methodology.md` §c). On the rebuilt case-key-clean split the
honest numbers are lower — the pinned V2 probe itself drops from val
0.966/AUC 1.000 (leaky) to **0.667/0.933** (clean) — and they now carry
**case-key-clustered bootstrap CIs** (10000 draws, seed 44). Binding
caveat: the ~135 case keys are eyes behind **≈ 120 true patients**; ~16
fellow-eye pairs are unidentifiable from the release, so an expected
**~8 straddle pairs** cross the V2 splits — the cohort is **eye-level
clean, not strictly patient-level clean**, and every claim inherits this
(`reports/v2_provenance.md` §6).

## (4) Claims discipline — what is NOT claimed

Per the forbidden-claims list (`reports/v2_final_test_protocol.md` §9):
**no diagnostic superiority** over any baseline or the dense ceiling (MIL
and uniform/central references sit at or above the DRL operating point on
validation; on test, Uniform-K matches the weaker seed); **no clinical
utility or deployability** (n = 21; ORACLE_burden_topk is NEVER-DEPLOYABLE
and never evidence of deployability); **no formal adaptive-acquisition
claim** — the V1 §14A controlled identical-start analysis was negative,
and §14A was **not rerun on V2**, so adaptivity analysis on V2 is future
work; the allowed terminology is "learned sequential policy",
"content-sensitive selection" (weakly supported), "efficient inspection",
and "selected-lesion relevance above matched random" (supported, small
magnitude). No claim extends beyond n = 21 with Wilson ±13–20pp.

## (5) What was fixed vs V1

- **Split:** patient/case-key-level split (all same-eye repeats co-split),
  replacing the leaky V1 split; sealed TEST with append-only access log.
- **Termination semantics:** truncation is a distinct, penalized outcome
  (P_trunc = 2.0) with bootstrap-correct replay targets (Pardo et al.
  2018), not a silent STOP-equivalent.
- **Truncation accountability:** forced classification at truncation —
  every episode, including zero-selection ones, enters the diagnostic
  denominator (V1 dropped them).
- **Reward de-telescoping:** the clinical channel pays each SELECT its own
  scan's signed evidence (unbounded, self-taxing) instead of the
  telescoping pooled-logp difference that made k = 1 the rational optimum
  (~78% of volumes); stop-economics argmax-k moved 1.8 → 13.5
  (`reports/v2_methodology.md` §f).
- **Oscillation guardrail:** immediate-reversal action masking (amendment
  7) at train and eval — zero oscillation episodes on TEST under the
  frozen metric (the post-hoc detector still finds 2/189 SELECT-bypassed
  period-2 cycles).
- **Pre-registered gates:** lexicographic screening gates, the ratified
  Amendment A2 ceiling-relative gates, frozen finalist selection (R12,
  γ = 0.99 by the amendment-4 rule, stable on 3/3 seeds), and a frozen
  one-time TEST protocol.

## (6) Limitations and future work

Limitations: n = 21 test / 18 val; probe-limited DME recall; small
absolute lesion coverage; 87% duplicate-SELECT budget burning; late STOPs;
39% truncation; eye-level (not patient-level) cleanliness; CPU-cached
latency setting where the agent is net slower than dense pooling (31.7–35.7
vs 1.03 ms/volume); the encode-on-demand ≈ 15.6 ms/skipped-scan figure is
a **derived estimate** from the Phase-6 microbenchmark, not a TEST
measurement; MIL test cell is null. Future work, in priority order:
(i) persist and hash-pin the MIL weights and rerun the terminal comparison
as a clearly-labeled NEW experiment; (ii) rerun the §14A-style controlled
identical-start adaptivity analysis on V2; (iii) duplicate-SELECT
suppression (e.g. masking or stronger revisit escalation) to recover the
wasted budget; (iv) DME-side probe improvement (the diagnostic bottleneck
is the probe, not navigation); (v) external validation on an independent
OCT cohort.

---

*Sources: `results/v2_final/{test_diagnostics.json,
test_budget_curves_summary.json, failure_analysis_test.json,
latency_test.json}`; `results/v2_patient_clean/{baselines,navigation,
systems,analysis,saturation}/`; `reports/{v2_final_test_protocol.md,
v2_methodology.md, v2_reward_design.md, v2_provenance.md,
v2_patient_split_audit.md, 05c_c10_final_test_results.md}`;
`reports/system_evaluation/computational_cost.md`.*
