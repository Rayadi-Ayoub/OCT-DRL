# V2 (Patient-Clean) — Final Summary

**Status: FINAL, frozen V2 build.** Condensed from
`results/v2_final/FINAL_SCIENTIFIC_CONCLUSION.md` and
`reports/v2_methodology.md`; every number is quoted from a frozen artifact
and was spot-verified during packaging. Nothing here contradicts or extends
those sources. Statistical frame (binding): n = 21 labeled TEST volumes
(13 AMD / 8 DME) → Wilson 95% half-widths ≈ ±13–20pp; all TEST diagnostic
statements are interval statements; no superiority claims.

## 1. Method in one paragraph

The contribution under evaluation is a **DRL agent** — a Dueling Double DQN
with Reward V3 at the frozen R12 coefficients (w_clinical = w_q = 1.0,
w_lesion 5.0, β 0.05, λ 0.01, μ 0.05, κ 0.03, P_trunc 2.0, γ 0.99,
max_steps 64) — that navigates a 512-B-scan retinal OCT volume, SELECTs a
small evidence set of B-scans, and learns when to STOP; truncation triggers
a forced classification so every episode enters the diagnostic denominator.
AMD/DME classification is downstream evaluation only, performed by a frozen,
hash-pinned probe (MD5 `9fd5392341f14204cb4a7b10e7047af9`) so navigation
quality can be scored. The method was selected entirely on validation
(screening → amendment → ratified ceiling-relative Amendment-A2 gates →
finalists → R12 with γ = 0.99 by the amendment-4 rule → DQN-family
ablation) and evaluated **once** on a sealed, case/eye-level-clean TEST
split (single unseal 2026-10-25T14:31:21Z,
`data/splits/v2/TEST_ACCESS_LOG.md` entry 1) with three equal training
seeds — no seed selected, all reported regardless of outcome.

## 2. Headline results (TEST, one-time frozen evaluation)

Diagnostic (n = 21; case-key-clustered bootstrap 10000 draws, seed 44;
Wilson in brackets):

| Method | TEST accuracy | Note |
|---|---|---|
| Full dense 512 (ceiling) | **18/21 = 0.857** [0.684, 1.000] | probe-limited ceiling |
| DRL R12 seed0 | **14/21** [0.455, 0.857] | weakest seed |
| DRL R12 seed1 | **19/21** [0.750, 1.000] | at/above ceiling |
| DRL R12 seed2 | **19/21** [0.750, 1.000] | at/above ceiling |
| Attention-MIL | **null** | frozen weights never persisted before unseal — pipeline lesson, not hidden |

Navigation (pooled, 189 episodes = 21 × 3 restarts × 3 seeds;
`results/v2_final/test_diagnostics.json:navigation`):

| Metric | TEST value | V1 reference |
|---|---|---|
| Selections per volume | **3.72** | 1.06 |
| Premature STOP share of episodes | **6.3%** (12/189) | 84% |
| Deliberate STOP rate | 60.8% (per seed 50.8 / 54.0 / 77.8%) | — |
| Oscillation episodes (frozen metric) | **0** | — |
| InspectionRatio | **0.041** (≈ 4.1% of 512 slices) | — |
| Lesion-coverage advantage vs matched Random-K | **+0.00245 / +0.00304 / +0.00171** per seed — positive on all three, small (~0.01 absolute burden mass) | — |

## 3. The verdict: mixed, and it stands

Behaviorally the agent works as designed: the V1 degeneracy is ended
(1.06 → 3.72 selections, 84% → 6.3% premature STOPs), STOP is genuinely
learned, oscillation is zero under the frozen metric, and diagnostic
information is preserved at ~4% inspection budget — seeds 1–2 reach 19/21,
above the dense pooled ceiling of 18/21 on the same cohort. But it is
**not** the best way to classify these volumes: Uniform-K, a trivially
deployable fixed grid, matches the weaker DRL seed at low budgets (0.810 /
0.857 at K = 2 / 5 vs seed0 prefix 0.619); Attention-MIL was a strong
non-RL competitor on validation (bag-level 15–16/18, mean 0.852
[0.686, 1.000]) whose TEST cell is null because its weights were never
persisted; and the "informative selection" sub-claim is only weakly
supported (coverage advantage positive on all seeds but ~0.01 absolute;
first-SELECT position uncorrelated with max-burden position, Spearman
ρ = 0.044, p = 0.56). Per the decision freeze, this mixed result **is**
the final result: three equal seeds, reported regardless of outcome, no
superiority claims.

## 4. Limitations (explicit)

1. **Duplicate-SELECT budget burning: 87.1% of SELECT actions**
   (4753/5456) are duplicate SELECTs; stopped episodes stop late (mean
   85.4% of the 64-step budget) and 39.2% of episodes still truncate.
   Trajectory efficiency is the dominant behavioral weakness.
2. **Small lesion-coverage advantage.** The margin over matched Random-K is
   real (positive on 3/3 seeds) but ~0.01 burden mass in absolute terms;
   absolute selected coverage at the operating point is ~0.0090–0.0103 —
   selected-lesion relevance above random, not comprehensive lesion capture.
3. **Annotated-subset TEST evaluation (21 of 32).** Only lesion-annotated
   TEST volumes enter diagnostic and coverage metrics; the 11 mask-less
   TEST volumes are excluded. Because annotation plausibly selected for
   clearer lesions, this is a **spectrum bias whose expected direction is
   optimistic** (an annotated cohort may be easier than the full pool);
   no all-32 diagnostic number exists.
4. **DME weakness (probe-limited).** DME recall 0.75 on seeds 1–2 and 0.625
   on seed0 vs AMD recall 1.0; pooled calibration ECE 0.126. The diagnostic
   bottleneck is the frozen probe (its dense pooled val DME recall is 1/7),
   not navigation; every downstream DME number is bounded by it.
5. **Seed variance.** 14/21 vs 19/21 vs 19/21 — a ±2-volume spread across
   seeds on n = 21; the three seeds are equal replicates and none was
   selected, so the spread is part of the result, not an artifact to hide.
6. **Attention-MIL TEST unavailable.** The frozen MIL weights were never
   persisted before the unseal (`attention_mil_v2.py` contains no
   `torch.save`; verified), and retraining post-unseal is forbidden — the
   MIL TEST cell is null. A pipeline lesson: any artifact intended for a
   one-time terminal evaluation must be persisted and hash-pinned *before*
   the seal, exactly as the DRL checkpoints and probe were.
7. **Eye-level grouping caveat.** The ~135 case keys are eyes behind
   ≈ 120 true patients; ~16 fellow-eye pairs exist in the source dataset,
   are unidentifiable from the release, and an expected ~8 straddle the V2
   splits. The cohort is case/eye-level clean, **not** strictly
   patient-level clean; every claim and CI inherits this.
8. **Small-n CIs.** n = 21 TEST / 18 val → Wilson half-widths ≈ ±13–20pp;
   all TEST diagnostic statements are interval statements only, and
   seed×volume is never a biological sample.

## 5. Future-work fence

Each item below is explicitly a **FUTURE** or separately **pre-registered**
experiment. **None is permitted to alter the frozen V2 results**, and none
may touch the frozen rewards, hyperparameters, splits, checkpoints, or the
recorded TEST outcome:

1. **MIL rerun with persisted weights** — persist and hash-pin the MIL
   weights and rerun the terminal comparison as a clearly-labeled NEW
   experiment.
2. **Duplicate-SELECT suppression** — action masking or stronger revisit
   escalation to recover the wasted budget (87.1% of SELECT actions).
3. **Zoom / action-space refinements** — finer navigation actions and
   multi-scale inspection to address late STOPs and the weak
   informative-selection signal.
4. **All-32 diagnostic sensitivity analysis** — extend diagnostic
   evaluation beyond the annotated subset to bound the spectrum bias, as a
   separately pre-registered analysis.
5. **Additional / external datasets** — external validation on an
   independent OCT cohort.

Any of the above that requires TEST access is a new, separately approved
experiment appended to `data/splits/v2/TEST_ACCESS_LOG.md`; the frozen V2
numbers in this document and in `results/v2_final/` are final and
unchangeable.

---

*Sources: `results/v2_final/{FINAL_SCIENTIFIC_CONCLUSION.md,
MASTER_RESULTS.md, test_diagnostics.json, test_budget_curves_summary.json}`;
`reports/{v2_methodology.md, v2_final_test_protocol.md, v2_provenance.md}`;
`data/splits/v2/TEST_ACCESS_LOG.md`. Numbers spot-verified against these
artifacts during packaging.*
