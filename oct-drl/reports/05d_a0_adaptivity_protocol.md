# Phase 5D-A0 — Controlled Identical-Start Adaptivity Protocol (§14A)

**Status: FROZEN, 2026-10-23**
**Repository HEAD at freeze: fb31953**

This document freezes the complete protocol for the previously deferred §14A
controlled identical-start adaptivity analysis. It is a protocol-freezing
document only: no analysis has been executed, no source has been modified,
no agent has been run on validation, and the held-out TEST remains closed.

---

## A. Scientific question

The main experimental pipeline is complete. The final configuration is
**C4_step_high** (w_lesion = 2.0, step_cost = 0.02, revisit_pen = 0.05), and
the held-out TEST evaluation is complete and CLOSED.

The remaining scientific question addressed by this protocol is:

> Does the frozen C4 policy exhibit genuinely content-dependent OCT
> navigation and lesion-relevant selection, rather than merely learning a
> generic navigation/stopping pattern?

Specifically, this analysis tests three things and nothing more:

1. whether trajectories change across OCT content under controlled identical
   starting conditions;
2. whether first-selection position tracks lesion-location structure beyond a
   permutation null;
3. whether selected B-scans have higher lesion-burden rank than matched
   uniform-random selection.

This analysis corresponds to the §14A adaptivity test deferred by the frozen
B1 validation gates (reports/05c_b1_validation_gates.md §14) and disabled
throughout screening, Level-6 confirmation, and the final TEST evaluation.
The criterion definitions in frozen B1 §14 are **binding**; this protocol
operationalizes them without weakening or changing any threshold.

---

## B. Frozen models

The analysis evaluates exactly the three frozen final C4 replicates. No other
model, checkpoint, seed, or configuration may be evaluated in §14A.

| Model | Training seed | Checkpoint episode | Path | SHA-256 |
|---|---|---|---|---|
| C4-S1 | 1 | 3000 | `runs/5c_level6/C4_step_high/seed1/checkpoints/agent_ep3000.pt` | `7dd9c56958226430500f59d3efbb5c7498146a22a3754097f4b883ef9f5b7609` |
| C4-S2 | 2 | 4500 | `runs/5c_level6/C4_step_high/seed2/checkpoints/agent_ep4500.pt` | `cdd7844517dbfaf9603e8dc8745a347a86cc059af2d05305ce32c0bb70c28d00` |
| C4-S3 | 3 | 4000 | `runs/5c_level6/C4_step_high/seed3/checkpoints/agent_ep4000.pt` | `b4bc1724324a4f9e29519eb201d156763c291d2d705193223e8203677e0479ef` |

Classifier: `checkpoints/classifier.pt`, MD5
`76b468f6c7690f2669bb39de64f77fcd`.

Forbidden under this protocol:

- retraining any model;
- choosing another checkpoint;
- evaluating C0/C6 or any screening configuration;
- selecting or dropping a model based on §14A results;
- altering C4 reward coefficients or any hyperparameter.

The future implementation must verify all three checkpoint identities
(path, file size 5,376,401 bytes, SHA-256) and the classifier MD5 **before**
any validation split is read. On any mismatch it must STOP; no checkpoint may
be regenerated or substituted.

---

## C. Validation-only scope

The §14A analysis is **VALIDATION-ONLY**.

- Allowed split: `data/splits/val.csv` (frozen validation cohort, expected
  18 OCT volumes).
- Forbidden: `data/splits/test.csv` — must be **rejected before read** by the
  future implementation.
- Forbidden: `results/final_test/` — no adaptivity computation may use,
  modify, or recompute any TEST artifact. The frozen TEST result remains
  unchanged and closed.

### Cohort completeness preconditions

Before analysis, the future implementation must verify:

- all validation rows are present;
- all required embeddings exist;
- all required lesion-burden annotations exist;
- actual volume depth is known for every volume;
- total lesion burden B_v is positive for every volume used by the
  lesion-position analysis.

**No validation volume may be silently excluded.** If an expected volume
lacks required lesion information, execution must STOP with:

> PROTOCOL CLARIFICATION REQUIRED

rather than inventing an exclusion rule.

---

## D. Controlled identical-start schedule

The ordinary validation restart schedule is NOT sufficient for §14A because
start positions may differ between volumes. This protocol freezes exactly
three controlled normalized starting locations:

```
START_FRACTIONS = (0.25, 0.50, 0.75)
```

For a volume with N B-scans:

```
start_pos(f) = min(N - 1, floor(f * N))
```

Therefore, for N = 512:

| Restart stratum | Fraction | Start index (N = 512) | Reset seed |
|---|---|---|---|
| R1 | 0.25 | 128 | 4501 |
| R2 | 0.50 | 256 | 4502 |
| R3 | 0.75 | 384 | 4503 |

- All volumes use the SAME normalized start fraction for the same controlled
  restart stratum.
- **No random starting position is permitted.**
- The SAME reset seed for a given restart stratum is used across all
  validation volumes and all three frozen models.

Frozen controlled reset seeds:

```
R1 → 4501
R2 → 4502
R3 → 4503
```

Reward/evidence settings remain frozen; in particular:

```
evidence_noise = 0.0
```

Policies remain **greedy** (argmax-Q). **No epsilon exploration.** The exact
`start_pos` override above must be used; no new start-position semantics may
be invented.

Implementation pinning for the controlled reset:

- Every controlled reset must pass BOTH the explicit volume index AND the
  overridden `start_pos` to the environment reset. The controlled reset seed
  must never be allowed to select the volume; with `evidence_noise = 0.0` and
  an explicit (volume, start_pos) pair the trajectory is fully determined by
  (model, volume, restart stratum), and the reset seed is a recorded
  formality.
- Greedy inference runs on a fixed CPU device for all three models, so
  argmax-Q tie-breaking and Q-values cannot vary across hardware backends.

---

## E. Trajectory recording

For each model × validation volume × controlled restart, record the **entire
ordered action sequence** from reset until episode termination or truncation.

The action alphabet remains exactly:

```
-32, -8, -1, +1, +8, +32, SELECT, STOP
```

The full action sequence includes every chosen action in chronological order.

Forbidden in sequence handling:

- padding sequences;
- truncating sequences for comparison;
- ignoring SELECT;
- ignoring STOP;
- ignoring invalid attempted actions.

A sequence ending by truncation is compared exactly as recorded.

---

## F. Criterion A1 — trajectory diversity

Within EACH controlled restart stratum separately, compare every unordered
pair of validation volumes.

- 18 volumes → C(18,2) = **153 volume pairs per restart stratum**.
- Across 3 controlled restart strata: 153 × 3 = **459 pair comparisons per
  frozen model**.

For each comparison:

```
identical = 1  iff the complete action sequences are exactly identical
identical = 0  otherwise
```

Define:

```
identical_sequence_fraction
  = (number of identical restart-stratified volume-pair comparisons)
    / (number of all valid restart-stratified volume-pair comparisons)
```

**Criterion A1 PASS iff `identical_sequence_fraction <= 0.50`** using the
full denominator. No volume pair may be discarded as inconvenient.

Report separately:

- R1 identical fraction
- R2 identical fraction
- R3 identical fraction
- overall pooled fraction

**The frozen A1 decision uses the overall pooled fraction (denominator
459).** Per-stratum fractions are descriptive.

Consistency and interpretation notes:

- Binding B1 §14(A)(i) literally specifies the C(18,2) = 153 pair count under
  a single controlled start condition. The three-stratum schedule did not
  exist at B1 freeze time (Addendum A4 deferred it); this protocol therefore
  operationalizes A1 as 153 pairs computed within each of the 3 controlled
  strata, pooled to a 459-comparison decision denominator, with the threshold
  unchanged at `<= 0.50`. This is the deliberate frozen decision rule for
  §14A; per-stratum fractions are always reported alongside so any
  stratum-specific degeneracy remains visible.
- The 459 comparisons are structurally dependent (each volume appears in 17
  pairs per stratum and the same 18 volumes recur across strata). The pooled
  fraction is a descriptive proportion compared against a fixed frozen
  threshold; no independence-based uncertainty interval (e.g., a binomial CI)
  may be attached to it.

---

## G. First-SELECT definition and completeness

For each model × volume × controlled restart, record the B-scan index at
which the **first successful SELECT** occurs. Normalize:

```
first_select_norm = first_select_index / (N - 1)      for N > 1
```

- Only an actual successful SELECT counts.
- A STOP action never implies a SELECT; an implicit selection cannot replace
  the first-SELECT position.

### First-SELECT completeness rule

Criterion A2 requires a first SELECT for every controlled trajectory used for
the model. Expected: 18 volumes × 3 restarts = **54 trajectories per model**.

If ANY controlled trajectory has no successful SELECT:

- report the count and identity of the affected trajectories;
- **A2 is NOT EVALUABLE for that model;**
- **A2 FAILS conservatively;**
- do not impute a first-SELECT position;
- do not drop the trajectory or the volume.

This rule is frozen before execution.

---

## H. Maximum lesion-burden position

Use the frozen per-B-scan lesion burden from the existing Phase-3 burden
artifacts.

For each validation volume:

```
max_burden_index = index of the B-scan with maximum frozen lesion burden
```

- **Tie rule:** if multiple B-scans tie for the maximum, choose the LOWEST
  B-scan index. No outcome-dependent tie resolution.

Normalize:

```
max_burden_norm = max_burden_index / (N - 1)      for N > 1
```

If total lesion burden B_v <= 0 for any validation volume:

> STOP before formal §14A execution with: PROTOCOL CLARIFICATION REQUIRED

Do not silently exclude the volume. (Consistency note: frozen B1 §14
pre-registered a fallback anchor — the max true-class-probability slice — for
the case where the burden anchor is not defined for all 18 validation
volumes. Under this protocol the B_v <= 0 condition halts for external
clarification first; any activation of the pre-registered fallback must be
explicitly approved at that clarification, not applied unilaterally.)

---

## I. Criterion A2 — first SELECT vs lesion location (permutation procedure)

The OCT **volume** is preserved as the statistical unit.

For each model:

1. obtain `first_select_norm` for all 3 controlled restarts per volume;
2. compute the volume-level mean:

   ```
   mean_first_select_norm(volume)
     = arithmetic mean of the volume's three controlled
       first-SELECT normalized positions
   ```

3. produce **one pair per validation volume**:

   ```
   ( mean_first_select_norm(volume), max_burden_norm(volume) )
   ```

   Expected n = 18 volume-level pairs.

Compute **Spearman rho** between these two volume-level vectors. This is a
**directional positive-association** test.

Forbidden:

- Pearson correlation;
- pooling the 54 restart observations as independent samples
  (pseudoreplication).

### Permutation null

Frozen constants:

```
ADAPTIVITY_PERMUTATION_SEED = 45
N_PERMUTATIONS = 1000
```

For each frozen model:

- hold `mean_first_select_norm` fixed;
- randomly permute `max_burden_norm` across validation volumes;
- compute Spearman rho for each permutation;
- generate exactly **1000** null rho values.

RNG and numerics are pinned so that any two honest implementations agree
bit-for-bit on the decision inputs:

- RNG: a FRESH `numpy.random.default_rng(45)` stream per model (PCG64). No
  global RNG state may be used or mutated.
- Permutation primitive: `rng.permutation(n_volumes)` applied to the
  volume-ordered `max_burden_norm` vector; draws are independent across the
  1000 permutations (duplicate permutations are permitted); all 1000 draws
  are unconditional — no data-dependent early stopping or skipping, so
  stream consumption never depends on data values.
- Spearman: computed with `scipy.stats.spearmanr` (average ranks with tie
  correction) on the two volume-level vectors. No hand-rolled rank
  correlation.
- `null_p95` is pinned to
  `numpy.percentile(null_rhos, 95, method="linear")` on the 1000 null
  correlations. This is the deterministic documented percentile
  implementation; no other percentile method may be substituted.

**Criterion A2 PASS iff `observed_rho > null_p95`, STRICTLY greater than.**

Forbidden after viewing the result:

- changing `>` to `>=`;
- switching to a two-sided test.

Optionally report the empirical one-sided permutation tail probability as a
**descriptive** statistic only:

```
p_empirical = (1 + count(null_rho >= observed_rho)) / (1000 + 1)
```

This does NOT replace the frozen p95 decision rule.

### A2 degenerate cases

If either volume-level vector is constant, contains undefined values, or
Spearman rho is mathematically undefined:

- **A2 is NOT EVALUABLE and FAILS conservatively.**

Do not invent a replacement correlation.

### Criterion A final

Per model:

```
A PASS  iff  A1 PASS  AND  A2 PASS
A FAIL  otherwise
```

No weighted score. No compensation between A1 and A2.

---

## J. Lesion-burden percentile definition

Criterion B evaluates whether SELECTED slices are more lesion-relevant than
matched uniform-random slices.

For each volume:

1. take the frozen lesion-burden value of every B-scan;
2. convert burden values to percentile ranks **within that volume**;
3. use **average ranks for ties**;
4. normalize ranks to [0,1]:

   ```
   burden_percentile_i = (rank_i - 1) / (N - 1)      for N > 1
   ```

   Therefore 0 = lowest burden rank, 1 = highest burden rank.

No disease-specific rescaling. No thresholding of lesion burden.

---

## K. Agent selected-slice relevance and matched uniform-random baseline

### Agent selected-slice relevance

For each model × volume × controlled restart:

- take the **UNIQUE** successfully selected B-scan indices;
- let K = number of unique selected B-scans;
- compute:

  ```
  agent_selected_percentile
    = mean burden_percentile of the selected indices
  ```

Duplicate SELECT attempts are never counted multiple times.

### Zero-selection rule for B

Criterion B requires at least one successfully selected B-scan in every
controlled trajectory. If K = 0 for ANY controlled trajectory:

- report it;
- **B is NOT EVALUABLE for that model;**
- **B FAILS conservatively;**
- do not impute zero;
- do not exclude the trajectory.

### Matched uniform-random baseline

Frozen constants:

```
ADAPTIVITY_RANDOM_SEED = 46
N_RANDOM_DRAWS = 1000
```

For each model × volume × controlled restart:

- K = the agent's actual number of UNIQUE successfully selected B-scans;
- for each of exactly **1000** random draws:
  - sample K distinct B-scan indices **uniformly without replacement** from
    the same volume;
  - compute:

    ```
    random_selected_percentile(draw)
      = mean burden_percentile of those K indices
    ```
- then:

  ```
  random_selected_percentile_bar(restart)
    = mean across the 1000 draws
  ```

RNG and consumption order are pinned so that any two honest implementations
agree bit-for-bit:

- RNG: a FRESH `numpy.random.default_rng(46)` stream per model (PCG64). No
  global RNG state may be used or mutated.
- Consumption order is fixed: volumes in sorted cohort order → restart strata
  R1, R2, R3 → draws 1…1000. Every draw is unconditional — no data-dependent
  skipping — so stream consumption never depends on data values.
- Draw primitive: `rng.choice(N, size=K, replace=False)` per draw (uniform
  K-subset without replacement from the same volume).

Two clarifications relative to the binding B1 §14 wording, ratified here:

- B1 §14(B) / Addendum A4 describe the baseline as "matched on n_selected
  per volume". This protocol matches K **trajectory-by-trajectory** (unique
  successful SELECTs per model × volume × restart) and then aggregates
  restart → volume → cohort. This is finer-grained and strictly faithful in
  spirit to the frozen "passable only by selecting better, not by selecting
  more" principle; it is the frozen §14A rule.
- K counts **unique** selected indices (duplicates deduplicated). In
  expectation over uniform K-subsets the baseline draw mean equals the
  volume's mean burden percentile for any K, so the deduplication choice does
  not bias the baseline; it only makes the agent's K unambiguous when a slice
  is re-SELECTed.

---

## L. Aggregation hierarchy

Preserve the hierarchy:

```
restart → volume → cohort
```

For the agent:

- restart-level selected percentile
- → mean over the 3 controlled restarts for each volume
- → mean over the 18 volumes

defining `agent_cohort_selected_percentile`.

For matched random:

- 1000-draw mean at restart
- → mean over the 3 controlled restarts for each volume
- → mean over the 18 volumes

defining `random_cohort_selected_percentile`.

---

## M. A/B thresholds (frozen)

```
A1 PASS  iff  identical_sequence_fraction <= 0.50        (pooled, denominator 459)
A2 PASS  iff  observed_rho > null_p95                    (STRICTLY greater)
A  PASS  iff  A1 PASS AND A2 PASS
B  PASS  iff  selected_relevance_advantage > 0.10        (STRICTLY greater)
```

where

```
selected_relevance_advantage
  = agent_cohort_selected_percentile
    - random_cohort_selected_percentile
```

No threshold in this section may be changed after execution. Note that
Criterion B is passable only by selecting **better**, not by selecting
**more**: the random baseline is matched on K trajectory-by-trajectory, so
selecting more slices cannot inflate the advantage.

---

## N. Per-model interpretation

For EACH of C4-S1, C4-S2, C4-S3:

| A1 | A2 (A) | B | Label |
|---|---|---|---|
| A PASS | | B PASS | **ADAPTIVE ACQUISITION POLICY** |
| A FAIL | | B PASS | **CONTENT-SENSITIVE SELECTION** |
| A PASS | | B FAIL | **STATE-DEPENDENT POLICY WITHOUT DEMONSTRATED RELEVANCE** |
| A FAIL | | B FAIL | **NO DEMONSTRATED ADAPTIVITY OR CONTENT-SENSITIVE SELECTION** |

(In words: A+B → "adaptive acquisition policy"; B only → "content-sensitive
selection"; A only → "state-dependent policy without demonstrated relevance";
neither → do not claim learned adaptive/content-sensitive acquisition.)

These labels apply only to this frozen §14A analysis.

Consistency notes relative to frozen B1 §14 language rules:

- The A+B, B-only, and A-only branches are identical to B1 §14.
- **Neither-branch (deliberate tightening):** B1 §14 still permitted the
  residual claim "learned selection policy" with a fixed-script caveat when
  neither A nor B holds. For the frozen final-method §14A analysis this
  residual claim is withdrawn: if neither criterion passes, no learned
  adaptive/content-sensitive acquisition claim of any kind may be made, and
  the policy must be described as a fixed navigation/stopping pattern with
  selection. This is a deliberate strengthening of claims discipline at this
  freeze, disclosed here rather than silently applied.
- The B1 §14 rider that W-stopfix additionally bars any "adaptive stopping"
  wording remains in force: no §14A result may be used to claim adaptive
  stopping under any label.

---

## O. Across-seed 2-of-3 stability rule

Because the final method has three frozen independent training replicates,
the method-level claim is frozen as follows.

The final C4 method may be described as demonstrating **"adaptive
acquisition"** ONLY IF **at least 2 of the 3** frozen C4 models individually
satisfy A PASS AND B PASS.

If fewer than 2/3 satisfy both A and B, the method-level
adaptive-acquisition claim must NOT be made.

Secondary stable wording:

- If B passes in ≥ 2/3 models but A+B does not:
  → "content-sensitive selection is stable across seeds"
- If A passes in ≥ 2/3 models but B does not:
  → "state-dependent navigation is stable across seeds, without demonstrated
    lesion relevance"
- If neither condition is stable in ≥ 2/3:
  → "adaptivity evidence is unstable across seeds"

No best-seed selection. No seed dropping.

---

## P. Failure / non-evaluable rules (summary)

| Condition | Consequence |
|---|---|
| Any controlled trajectory lacks a successful SELECT | A2 NOT EVALUABLE → A2 FAILS conservatively (report count and identity; no imputation; no dropping) |
| Either A2 volume-level vector constant / undefined / Spearman undefined | A2 NOT EVALUABLE → A2 FAILS conservatively |
| Any controlled trajectory has K = 0 unique selected B-scans | B NOT EVALUABLE → B FAILS conservatively (report; no imputation; no exclusion) |
| Any validation volume with B_v <= 0 | STOP: PROTOCOL CLARIFICATION REQUIRED |
| Any expected validation volume missing required lesion info | STOP: PROTOCOL CLARIFICATION REQUIRED |
| Checkpoint path/size/SHA-256 or classifier MD5 mismatch | STOP before split read |

Conservative failure means the corresponding criterion is recorded as FAIL;
no replacement statistic may be invented.

---

## Q. Prohibited claims

This analysis does NOT establish, and no §14A result may be used to claim:

- diagnostic superiority;
- better classification than Central-1;
- better classification than Random-M;
- causal clinical utility;
- external generalization;
- complete lesion localization.

It specifically and only tests:

1. whether trajectories change across OCT content under controlled identical
   starting conditions;
2. whether first-selection position tracks lesion-location structure beyond a
   permutation null;
3. whether selected B-scans have higher lesion-burden rank than matched
   uniform-random selection.

---

## R. TEST closure statement

**FINAL TEST IS CLOSED.**

During all §14A work:

- DO NOT read `data/splits/test.csv`;
- DO NOT run `src/training/test_evaluation.py`;
- DO NOT run `src/training/test_baselines.py`;
- DO NOT modify or recompute `results/final_test/`;
- DO NOT use TEST results to alter §14A thresholds or interpretation.

The future implementation must reject `test.csv` **before read** and must
write no TEST artifacts.

---

## S. Future implementation and testing requirements

After this protocol is externally reviewed and committed, the next phase will
implement a dedicated VALIDATION-ONLY adaptivity module, preferably:

- `src/evaluation/adaptivity_analysis.py`
- `tests/test_adaptivity_analysis.py`

The implementation must:

- explicitly require `val.csv`;
- reject `test.csv` BEFORE read;
- verify exact frozen checkpoint identities (path, size, SHA-256) and
  classifier MD5 before split read;
- use controlled starts 0.25 / 0.50 / 0.75 with reset seeds 4501/4502/4503;
- generate all required traces (54 per model);
- compute A1, A2, and B exactly as frozen here;
- produce per-model labels and the across-seed 2-of-3 classification;
- write no TEST artifacts;
- perform no training.

The implementation must NOT be written in the present protocol-writing phase.

### Required synthetic tests before validation execution

Synthetic tests must verify at minimum:

- `val.csv` accepted; `test.csv` rejected before read;
- controlled starts produce expected indices (N = 512 → 128/256/384);
- same start per restart stratum across volumes;
- action-sequence equality is exact (no padding/truncation);
- C(18,2) = 153 pair logic; pooled denominator 459;
- A1 threshold exactly `<= 0.50`;
- successful first-SELECT detection; no-SELECT makes A2 fail conservatively;
- lowest-index argmax tie rule;
- normalized positions correct (`index / (N - 1)`);
- volume-level first-SELECT averaging over 3 restarts;
- Spearman calculation correctness;
- exactly 1000 permutations; seed 45 deterministic;
- A2 threshold strictly `observed > p95`;
- burden-percentile average-tie ranking;
- duplicate SELECT deduplication;
- zero-selection makes B fail conservatively;
- K-matched random sampling without replacement;
- exactly 1000 random draws; seed 46 deterministic;
- restart → volume → cohort aggregation;
- B threshold strictly `> 0.10`;
- exact A/B interpretation labels;
- method-level 2-of-3 rule;
- no TEST path access;
- no training path.

---

## Frozen constants introduced by this protocol

```
START_FRACTIONS              = (0.25, 0.50, 0.75)
CONTROLLED_RESET_SEEDS       = (4501, 4502, 4503)   # R1, R2, R3
ADAPTIVITY_PERMUTATION_SEED  = 45
N_PERMUTATIONS               = 1000
ADAPTIVITY_RANDOM_SEED       = 46
N_RANDOM_DRAWS               = 1000
```

These join the previously frozen evaluation constants
(`BASELINE_SEED = 42`, `RANDOM_POLICY_SEED = 43`, `N_BASELINE_DRAWS = 1000`,
`BOOTSTRAP_SEED = 44`, `N_BOOTSTRAP = 10000`, `test_eval_seed = 0`) and are
fixed, non-tunable analysis constants. They must be recorded in every §14A
output artifact and must not be exposed as tuning knobs.

The new seeds (45, 46, 4501, 4502, 4503) are numerically distinct from every
previously frozen seed (0, 1, 2, 3, 42, 43, 44) and must remain so: no
existing frozen constant may be redefined to collide with them, and no §14A
stream may share a seed with any baseline, bootstrap, training, or evaluation
stream.

---

## Binding documents

- `reports/05c_b1_validation_gates.md` — §14 adaptivity definitions (binding)
- `reports/05c_b1_addendum_matched_baselines.md` — §14A deferral (addendum A4)
- `reports/05c_c0_reward_v2_screening_protocol.md`
- `reports/05c_c4_level6_confirmation_protocol.md`
- `reports/05c_c7_final_test_protocol.md`
- `reports/05c_c10_final_test_results.md` — frozen final TEST results (closed)

---

**END OF PROTOCOL — FROZEN 2026-10-23**

No §14A execution is authorized by this document. The next step is external
review of this protocol, then a dedicated implementation + synthetic-testing
phase before any validation adaptivity run.
