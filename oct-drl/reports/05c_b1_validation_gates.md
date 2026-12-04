# Phase 5C-B1 — Pre-Registered Validation Gates (FROZEN, 2026-10-21)

> **Status: APPROVED and FROZEN.** These gates were fixed BEFORE any Reward V2
> training outcome exists. They must not be re-fitted after seeing Phase 5C
> results. Binding inputs: `reports/05_reward_v2_design.md` (Phase 5A),
> `reports/05b_reward_v2_implementation.md` (Phase 5B), and the Phase 5C-A
> audit. Every rule below is labeled as **baseline-anchored**,
> **pre-registered heuristic**, **ranking metric**, or **claim-level gate**.

## 1. Purpose and scientific rationale

Phase 5C trains Reward V2 agents (Dueling Double DQN) and must decide which
trained configurations are diagnostically acceptable, non-degenerate, and
worth multi-seed confirmation. Because validation n=18 (1 volume = 5.56
accuracy points), selection on fine metric differences would select noise.
These pre-registered gates exist to make every accept/reject/rank decision
mechanically checkable and fixed in advance, preventing post-hoc validation
selection.

The contribution under test is adaptive acquisition (navigation, informative
B-scan selection, lesion coverage, inspection reduction, learned stopping) —
NOT AMD/DME classification alone. Classification accuracy is a probe of
retained diagnostic information, never the sole success criterion (Phase 4
showed a fixed central scan is already a strong baseline).

## 2. Validation-only source discipline (binding process rule)

- All gates are anchored to **validation-only** artifacts: val rows of
  `results/phase4/random1_summary.csv`, `results/val_labeled_pilot.csv`,
  val rows of `reports/04_single_scan_informativeness.md` and `RESULTS.md`,
  and generator source code (`src/evaluation/single_scan_analysis.py`).
- Mixed train/val/test artifacts (e.g. `results/phase4/phase4_summary.json`)
  were NOT opened; baselines recoverable only from such artifacts are marked
  **unavailable**, never searched for.
- **TEST is completely sealed**: `data/splits/test.csv` is never read; no
  test metric, prediction, row, or summary is inspected, displayed, or used
  for any Phase 5C decision.

## 3. Validation anchors (baseline-anchored)

| anchor | val value | provenance |
|---|---|---|
| Random-1 (1000 reps, seed 42) | **0.583 ± 0.084 [p2.5 0.444, p97.5 0.722]** | `random1_summary.csv` val row |
| Central-1 (slice N//2) | **0.944 (17/18)** | Phase 4 report, §1 baselines table, val row |
| Oracle-1 (post-hoc, NOT deployable) | 1.000 | same val row |
| dense full-volume (512-slice mean) | 0.944 | `RESULTS.md` val row |
| V1 RL agent (historical reference) | 0.889 (16/18) @ ~0.6 slices | `RESULTS.md` val row |
| per-disease slice accuracy | AMD 0.382 / DME 0.984 | Phase 4 report, val row |
| val cohort | 18 vols: 12 AMD / 6 DME; all 512-slice; all lesion-positive | `val_labeled_pilot.csv` |

**Unavailable on val (recorded, not invented):** Random-K / Central-K /
Uniform-K / Oracle-K for K>1; per-class baseline breakdowns; ROC-AUC
baselines; random-RL-policy val behavior; per-class V1-agent val metrics.
Two baseline-relative refinements (§10, §12) are **formula-frozen**: their
numeric values materialize from the Phase 5C val eval harness itself.

## 4. Diagnostic acceptability (hard gate; baseline-anchored)

A configuration is **diagnostically acceptable** iff BOTH:

- **val accuracy ≥ 15/18 (0.833)** (= Central-1 − 2 volumes; non-inferiority
  margin pre-registered in volumes, the natural unit at n=18), AND
- the class-collapse constraints (§5) hold.

**Random-1 (val 0.583 ± 0.084, p97.5 = 0.722) is a reported reference
baseline only** — it appears alongside every accuracy result for context and
is NOT a rejection threshold. (The single 0.833 hard gate implies any
0.722-based condition, so no separate 0.722 gate exists.)

Acceptability ≠ competitiveness: competitiveness (§6) is a Level-2 ranking
class, not a validity gate.

## 5. Class-collapse constraints (hard gate; baseline-anchored to the 12:6 cohort)

Reject iff ANY:

- AMD recall < **6/12 (0.50)** or DME recall < **3/6 (0.50)**;
- |AMD recall − DME recall| > **0.50**;
- predicted-class count < **2/18** for either class.

Rationale: per-slice val accuracy is AMD 0.382 / DME 0.984 — DME is
near-free, AMD is the hard class; averages hide AMD failure. Balanced
accuracy is reported as co-primary; ROC-AUC is descriptive only (12×6 = 72
pairs at n=18 — unusable as a gate).

## 6. Diagnostic competitiveness (ranking, Level 2; baseline-anchored)

**Diagnostically competitive** iff val accuracy ≥ **16/18 (0.889)** — the
pre-registered practical margin of exactly 1 volume below Central-1
(17/18 = 0.944). Paired volume-level bootstrap 95% CIs on
(config − Central-1) are computed and reported as **descriptive uncertainty
only**; no CI-bound condition is a gate at n=18.

## 7. Similar performance (tie-break definition; baseline-anchored)

Two surviving configurations are **diagnostically similar** iff
**|acc_A − acc_B| ≤ 1/18 (0.0556, one volume)**. Bootstrap CIs of the paired
difference may accompany the comparison descriptively; a CI containing 0 is
NOT evidence of equivalence and a CI excluding 0 is not required for
dissimilarity — the 1-volume absolute rule is the only criterion.
**Overall similarity** (for tie-breaking) = diagnostically similar AND
|mean coverage difference| ≤ 0.05.

## 8. Truncation and invalid-STOP gates (hard gates; pre-registered heuristic validity thresholds)

> These cutoffs are **pre-registered heuristic validity thresholds** —
> research-objective-anchored judgments, NOT empirically validated and NOT
> clinical thresholds. Frozen now; never re-fitted after seeing results.

- **Truncation rate** (episodes hitting max_steps without valid STOP):
  warn > **0.25**; **reject > 0.50**. Justification: learned stopping is a
  stated contribution; termination dominated by budget exhaustion means
  stopping was not learned.
- **Invalid-STOP rate** (invalid attempts / total steps): warn > **2%**;
  **reject > 5%**. Justification: at 5%, wasted invalid-STOP reward
  (> 0.05 × 0.06 × 64 ≈ 0.19/episode) exceeds the typical per-episode
  coverage incentive (~0.02·β).

## 9. Revisit / select-farming / fixed-STOP diagnostics (heuristic warnings; NOT sole rejection grounds)

> These are **pre-registered heuristic warning / degeneracy diagnostics**.
> They never reject a configuration alone, and they are not presented as
> empirically established hard validity laws. They become rejection evidence
> ONLY via the composite degeneracy rule (§10).

- **W-revisit:** n_revisits/n_steps > **0.20** (warn) / > **1/3** (severe).
  Formula-frozen refinement: compare against the random RL policy's val
  revisit rate in the same eval run (baseline unavailable today; §3).
- **W-farm:** median (n_selected / n_unique_visited) > **0.90** AND median
  (n_selected / max_steps) > **0.50** — selecting nearly everything visited
  at substantial budget use.
- **W-stopfix:** identical STOP step on > **90%** of val episodes. Alone this
  is NOT pathological: it means **adaptive stopping not demonstrated** —
  a claims-language restriction (§13) and negative supporting evidence for
  adaptivity (§12), nothing more.

## 10. Composite degeneracy rule (hard gate; the only path from warnings to rejection)

Reject a configuration as degenerate iff EITHER:

- **≥1 of {W-revisit severe, W-farm, W-stopfix}** co-occurs with **R2
  scripted collapse** (§11, P1 all three conditions); OR
- **≥2 of {W-revisit severe, W-farm, W-stopfix}** co-occur with ALL of:
  accuracy < 16/18, coverage ≤ the selection-matched Random-K bar (§12),
  and no efficiency advantage over the InspectionRatio-matched baseline.

Heuristic signals condemn only in combination with poor diagnosis, poor
coverage, no efficiency benefit, or fixed-script behavior — never alone.

## 11. Scripted collapse (hard gate; mechanistic definition)

**R2:** reject iff ALL THREE (P1): P(n_selected = 1) > **0.90** AND IQR of
normalized selected position (index/N_volume) across volumes < **0.05** AND
per-class difference in mean n_selected < **0.5 slices**. A genuinely
adaptive 1-scan policy (position IQR ≥ 0.05) is NOT rejected — efficient
behavior is distinguished from collapse (Central-1 proves 1 scan can be
valid).

## 12. Lesion coverage (narrow hard floor + ranking; baseline-anchored)

- **Hard floor (narrow):** reject if mean val coverage = **0** while mean
  n_selected ≥ **2** — on 18 all-lesion-positive val volumes, a multi-select
  policy touching zero lesion-bearing slices has failed the coverage
  objective. Single-select policies are exempt (evaluated comparatively).
- **Ranking (Level 3):** prefer higher mean coverage within similarity
  classes; an advantage counts only above the **Random-K baseline matched
  on n_selected / SelectionRatio** (coverage accrues from SELECTED slices,
  so the baseline is selection-matched; formula-frozen, harness-computed on
  val). Coverage is NEVER the sole measure of usefulness: annotations are
  pathology-specific (PED/AMD, IRF/DME) and diagnostic signal exists on
  zero-burden slices (Phase 4).

## 13. Efficiency metrics and claims discipline

- **InspectionRatio = n_unique_visited / N_volume** (per volume, own depth
  512/350/305; averaged per volume, never pooled over slices): **ranking
  metric (Level 4)** among diagnostically similar, acquisition-valid
  configs, against a **separate InspectionRatio-matched baseline** (this
  measures acquisition efficiency, distinct from the selection-matched
  coverage baseline). Guard: never trade > 1 volume (1/18) of accuracy for
  inspection savings. "Lowest InspectionRatio wins" is explicitly rejected
  (immediate STOP minimizes it trivially). Val is all-512: no
  depth-generalization claims from val.
- **SelectionRatio = n_selected / N_volume** plus n_selected/max_steps:
  **reporting / ranking metrics (Level 5) only — NO hard threshold**
  (max reachable SelectionRatio ≈ 64/305 ≈ 0.21; any higher cutoff would be
  an impossible threshold). Inspecting = exposure cost; selecting = evidence
  committed; the two are reported separately for every configuration.
- **budget_ratio = n_steps / max_steps**: reported alongside, never
  substituted for InspectionRatio.

## 14. Adaptivity requirements (claim-level gate; A+B mandatory)

The phrase **"adaptive acquisition policy"** may be used in the thesis/paper
ONLY if BOTH A and B hold:

- **A. Content-dependent trajectories under controlled identical
  conditions** (same fixed start position and restart seeds across val
  volumes): (i) **trajectory non-identity** — ≤ **50%** of the C(18,2)=153
  volume pairs share identical full action sequences; AND (ii) **content
  linkage** — Spearman correlation between first-SELECT normalized position
  and the volume's max-burden-slice normalized position exceeds the 95th
  percentile of a 1,000-draw permutation null (fixed seed; burden anchor
  defined for all 18 val volumes; pre-registered fallback anchor: max
  true-class-probability slice).
- **B. Selected-scan relevance above a matched random baseline:** mean
  burden-percentile of selected slices exceeds a **random-selection baseline
  matched on n_selected per volume** (1,000 draws, fixed seed) by > **0.10**.
  Passable only by selecting better, not by selecting more.

**Supporting evidence only (never sufficient):** variance/IQR of selected
positions, STOP-timing variability, per-class behavior differences
(AMD vs DME InspectionRatio / n_selected gaps). Variance alone does not
prove adaptation.

Language rules: A and B both hold → "adaptive acquisition policy".
B only → "content-sensitive selection". A only → "state-dependent policy
without demonstrated relevance". Neither → "learned selection policy" with a
fixed-script caveat. (W-stopfix additionally bars "adaptive stopping".)

## 15. Hierarchical Level 1–6 selection rule (pre-registered, lexicographic)

- **LEVEL 1 — validity gates (kill, no ranking):** R1 diagnostic
  acceptability (§4 + §5); R2 scripted collapse (§11); truncation > 0.50 and
  invalid-STOP > 5% (§8, heuristic-labeled); zero-coverage floor (§12);
  composite degeneracy rule (§10). Any failure → rejected-with-reason,
  reported.
- **LEVEL 2 — diagnostic competitiveness (rank):** ≥ 16/18 (§6); CIs
  descriptive only.
- **LEVEL 3 — acquisition behavior (rank):** higher mean coverage within
  similarity classes; advantage counts only above the selection-matched
  Random-K bar (§12).
- **LEVEL 4 — inspection efficiency (rank):** lower mean InspectionRatio
  within similarity classes vs the InspectionRatio-matched baseline; §13
  1-volume trade guard.
- **LEVEL 5 — selection efficiency (rank):** lower n_selected /
  SelectionRatio / n_selected-per-max_steps.
- **LEVEL 6 — seed stability (confirm):** finalists on 3 seeds; mean ± std
  with per-seed values; an advantage present in < 2 of 3 seeds is reported
  as unstable, not selected.
- **Ties:** §7 one-volume rule at each level, broken at the next level down;
  if all levels tie, prefer the config closer to design defaults (β=2,
  λ=0.01, μ=0.05) — declared-arbitrary, pre-registered.
- **No scalar weighted score at any level.**

## 16. Configuration budget and process constraints (binding)

- **≤ 8 screening configurations** (OFAT around design defaults: reference +
  β line + λ line + μ line + ≤ 1 interaction corner).
- **≤ 3 finalists**, each on **3 seeds**.
- **One fixed screening seed**, identical across configs (paired comparison);
  no re-screening with a different seed.
- **Fixed validation schedule:** val evaluation every 250 training episodes
  + final; no ad-hoc val evals; checkpoint selection uses the same
  hierarchy and is counted in the val-touch budget.
- **No manual second tuning round:** the pre-registered search executes
  once; "coefficient insensitive" and "no valid policy at these
  coefficients" are reportable results, not licenses to reopen search
  without new pre-registration.
- **Volume-level statistical unit:** per-volume means over the 3 fixed-seed
  restarts first, then statistics across the 18 volumes; B-scans within a
  volume are never independent subjects (no pseudo-replication); paired
  volume-level bootstrap CIs (≥10k resamples, fixed seed) reported as
  descriptive uncertainty.
- **TEST completely sealed** (§2) until the entire methodology is frozen.

## 17. Allowed and forbidden claims

**Allowed (if gates are met):**
- "matches Central-1 diagnostically within the pre-registered 1-volume
  margin while providing lesion-grounded coverage fixed policies lack"
- "content-adaptive acquisition" — only under §14 A+B
- "learned stopping behavior" — only if truncation ≤ 0.25 and W-stopfix
  absent; otherwise stopping language is restricted
- frontier statements vs Central-K/Uniform-K/Random-K on val with
  descriptive CIs

**Forbidden:**
- any accuracy-superiority claim over Central-1/dense at n=18
- "outperforms full-volume analysis"; "clinically deployable";
  "state of the art" (no external baselines)
- "learns multi-scan information aggregation" unless trajectories show it
- treating heuristic thresholds (§8, §9) as empirically validated or clinical
- using bootstrap CIs as equivalence proof or as hard gates
- any claim derived from the TEST split during Phase 5C

## 18. Threats and limitations of n=18 validation

| threat | handling |
|---|---|
| 1 volume = 5.56 points | volume-unit margins; CIs descriptive; disclose imprecision |
| selection noise across ~8 configs | config cap, fixed seed, hierarchy, no second round |
| same classifier in reward and diagnosis eval | structural; disclose; baselines share the readout |
| classifier asymmetry (DME 0.984 / AMD 0.382) | per-class gates + per-class reporting |
| PED/IRF-only annotations | coverage as ranking, narrow floor only; disclose scope |
| val double duty (classifier + RL selection) | disclose; all val uses pre-registered |
| RL stochasticity | fixed screening seed, 3-seed finalists, Level-6 stability |
| central-scan strength | Central-1-anchored margins; §17 claim discipline |
| fixed ImageNet embeddings (one linear disease axis) | disclose; interpret minimal-scan policies accordingly |
| policy memorization of 65 train volumes | all selection on val; disclose |
| val cohort all-512 depth | no depth-generalization claims from val |

## Verdict

**READY TO FREEZE PHASE 5C-B1 GATES** — frozen 2026-10-21, before any
Reward V2 training. Every threshold is either baseline-anchored to
validation-only artifacts or explicitly labeled a pre-registered heuristic;
no impossible thresholds; no sole-heuristic rejections; CIs descriptive
throughout; TEST sealed.
