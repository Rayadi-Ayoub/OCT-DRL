# Phase 5C-C4 — Level-6 Multi-Seed Confirmation Protocol

**Status: FROZEN, 2026-10-23**

Clarification / pre-registration document only. It resolves the three Level-6
details left unresolved by the frozen B1 protocol (identified in the Phase
5C-C4 read-only audit: exact confirmation seeds, checkpoint policy across
seeds, and the operationalization of the 2-of-3 stability rule). It modifies
no prior frozen document and no source code. **No Level-6 training occurred
before this clarification was frozen.**

## 1. Binding prior documents and commits

| Milestone | Commit |
|---|---|
| Phase 5C-B1 validation gates | `3243079` |
| Phase 5C-B2 reproducible infrastructure | `09a9f3e` |
| Phase 5C-B1 matched-baseline addendum | `12ac099` |
| Matched-baseline implementation | `d583f8a` |
| Phase 5C-C0 screening protocol | `a2f3af0` |

Binding documents (unchanged by this clarification):

- `reports/05c_b1_validation_gates.md`
- `reports/05c_b1_addendum_matched_baselines.md`
- `reports/05c_c0_reward_v2_screening_protocol.md`

Finalists nominated by the Phase 5C-C3 screening audit:

1. **C4_step_high** (screening representative ep2250)
2. **C6_revisit_high** (screening representative ep1000)
3. **C0_ref** (screening representative ep1750)

## 2. Resolution A — fresh confirmation seeds

The Level-6 confirmation training seeds are frozen as exactly:

```
seed = 1
seed = 2
seed = 3
```

These are three **FRESH** confirmation seeds. The existing screening seed
**seed = 0 does NOT count** toward the 3-seed Level-6 stability calculation.

Reason: seed 0 was used to screen C0–C7, select checkpoints, rank
configurations, and nominate finalists. Including seed 0 inside the
confirmation denominator would reuse evidence that contributed to finalist
selection and would make the stability estimate partially
selection-contaminated.

Seed 0 remains valid **screening** evidence and is still reported
descriptively. All formal Level-6 "2 of 3 seeds" support counts use ONLY
{1, 2, 3}. Seed 0 is not rerun.

## 3. Resolution B — checkpoint selection per seed

The seed-0 episode index is **NOT** frozen across fresh training seeds:

- C4_step_high is NOT forced to ep2250 on seeds 1/2/3.
- C6_revisit_high is NOT forced to ep1000 on seeds 1/2/3.
- C0_ref is NOT forced to ep1750 on seeds 1/2/3.

Instead, for EACH finalist × fresh seed:

1. train for the same frozen 5000 episodes;
2. validate on the exact frozen schedule: 250, 500, 750, …, 5000;
3. apply A1 and frozen Levels 1–5;
4. select ONE checkpoint for that seed using exactly the same frozen
   lexicographic hierarchy (B1 §15/§16; C0 §14).

This confirms the stability of the frozen **training + checkpoint-selection
procedure** across independent training randomness.

The screening-selected seed-0 episodes (C4 ep2250, C6 ep1000, C0 ep1750)
remain descriptive screening results only; they do not constrain fresh-seed
checkpoint episode numbers.

## 4. Per-seed Level-1 rule

For every finalist × seed, the complete frozen Level-1 rules are applied
first (including addendum A1: `diagnostic_complete == False` → automatic
Level-1 failure; full /18, /12, /6 denominators; unevaluable volumes count
as incorrect; no subset-accuracy rescue).

If NO scheduled checkpoint of a finalist-seed passes Level 1, that
finalist-seed is marked:

**NO LEVEL-1-VALID CHECKPOINT**

That seed counts as **NON-SUPPORT for every claimed Level-6 advantage** of
that finalist. No representative checkpoint is fabricated; no subset
accuracy is used.

## 5. Level 2 does not become a new hard gate

The frozen hierarchy is preserved: Level 1 is the validity kill gate;
Level 2 is diagnostic competitiveness / **ranking**. A seed is NOT
automatically invalid merely because its selected Level-1-valid checkpoint
is below the Level-2 competitiveness reference (16/18). No new rule such as
"must be Level-2 competitive in 2 of 3 seeds" is introduced. Level-2 results
remain decision-bearing through their existing lexicographic position only.

## 6. Resolution C — Level-6 stability operationalization

The frozen B1 sentence — *"an advantage present in < 2 of 3 seeds is
reported as unstable, not selected"* (`05c_b1_validation_gates.md:238-239`)
— is operationalized as follows.

For each fresh seed independently:

A. select the representative checkpoint of each finalist using frozen
   Levels 1–5;
B. compare the finalist representatives using the SAME frozen Levels 1–5
   lexicographic hierarchy;
C. derive the pairwise orderings for:

   - C4_step_high vs C6_revisit_high
   - C4_step_high vs C0_ref
   - C6_revisit_high vs C0_ref

No weighted score. No averaging of unrelated metrics. No reward-based
ranking.

### Pairwise 2-of-3 support

For each ordered pair A vs B:

- A has a **STABLE Level-6 advantage** over B only if A outranks B under the
  frozen Levels 1–5 hierarchy in **at least 2 of the 3 fresh seeds**.
- A seed on which A has NO LEVEL-1-VALID CHECKPOINT counts as
  **NON-SUPPORT for A** (and analogously for B).
- If both finalists are Level-1-invalid on a seed, that seed supports
  neither direction.
- If the frozen Levels 1–5 hierarchy yields an unresolved tie on a seed,
  that seed supports neither direction. No extra tie-breaker is invented.

### Decisive level (descriptive)

For every seed-level pairwise comparison, the first hierarchy level that
decides the ordering is recorded (Level 1 / 2 / 3 / 4 / 5). The decisive
level is descriptive evidence explaining WHY the pairwise ordering occurred;
it does NOT have to be identical across the three seeds for the pairwise
direction to count. Level-6 stability primarily concerns whether the SAME
finalist outranks the other under the full frozen hierarchy in ≥ 2/3 fresh
seeds.

### Metric-specific claim stability

Separately from final model selection, any specific scientific claim —
better diagnostic performance; greater lesion-coverage advantage over
Random-K; lower InspectionRatio; lower selection burden — may be called
**STABLE** only if the claimed directional advantage is observed in at least
2 of the 3 fresh confirmation seeds. If present in fewer than 2/3, the
metric-specific claim is reported as **UNSTABLE ACROSS SEEDS**. An unstable
metric-specific claim must not be used as the headline scientific rationale
for final selection.

## 7. Final configuration selection after Level 6

A UNIQUE stable final configuration may be selected only if one finalist has
stable pairwise superiority (≥ 2/3 fresh seeds) over EVERY other surviving
finalist. With three finalists, A can be the unique Level-6 winner only if
A > B in ≥ 2/3 fresh seeds AND A > C in ≥ 2/3 fresh seeds.

If no finalist satisfies this condition — because of contradictory pairwise
majorities, cyclic ordering, unresolved ties, or insufficient 2/3 support —
the result is:

**NO UNIQUE STABLE FINALIST**

TEST is NOT inspected, no aggregation score is invented, and external
methodological review is then required before any TEST unsealing.

## 8. Validation procedure — unchanged

For every fresh seed:

- validation split: `data/splits/val.csv` only;
- **val_seed = 0** (validation randomness remains independent of the
  training seed);
- validation schedule: every 250 episodes + final (250, 500, …, 5000), no
  duplicate final event;
- cohort: 18 volumes × 3 deterministic restarts; the OCT **volume** remains
  the statistical unit (restarts are never independent biological samples).

## 9. Matched baselines — unchanged

For every scheduled candidate checkpoint: A2 Random-K and A3 Random-M per
the frozen addendum (`12ac099`) and implementation (`d583f8a`). Constants:

```
BASELINE_SEED      = 42
RANDOM_POLICY_SEED = 43
N_BASELINE_DRAWS   = 1000
```

Same classifier: `checkpoints/classifier.pt`, expected MD5
`76b468f6c7690f2669bb39de64f77fcd` (the actual supplied file's MD5 is always
computed and recorded). The random-action revisit reference remains
descriptive and schedule-specific. No baseline formula changes.

## 10. Finalists and coefficients — frozen

Only these three finalists enter Level 6:

| Finalist | w_lesion | step_cost | revisit_pen |
|---|---|---|---|
| C4_step_high | 2.0 | 0.02 | 0.05 |
| C6_revisit_high | 2.0 | 0.01 | 0.10 |
| C0_ref | 2.0 | 0.01 | 0.05 |

No other C0–C7 configuration is reopened. No C8/C9. No coefficient tuning.

## 11. Training values — unchanged

For each fresh seed:

```
reward_version = v2
device         = cpu
episodes       = 5000
val_seed       = 0
val_every      = 250
```

All other Reward V2 values and RL hyperparameters remain exactly as frozen
in `a2f3af0`. Only the training seed changes, among {1, 2, 3}.

## 12. Run-directory plan

Frozen unique directories:

```
runs/5c_level6/C4_step_high/seed1
runs/5c_level6/C4_step_high/seed2
runs/5c_level6/C4_step_high/seed3
runs/5c_level6/C6_revisit_high/seed1
runs/5c_level6/C6_revisit_high/seed2
runs/5c_level6/C6_revisit_high/seed3
runs/5c_level6/C0_ref/seed1
runs/5c_level6/C0_ref/seed2
runs/5c_level6/C0_ref/seed3
```

Each directory must be absent before launch. No official Level-6 run
directory is ever overwritten or reused.

## 13. TEST seal

TEST remains fully sealed throughout Level 6. Forbidden:
`data/splits/test.csv`, TEST predictions, TEST metrics, mixed TEST-derived
artifacts. No final TEST evaluation until: all fresh-seed Level-6 runs
complete; checkpoint selection is complete; Level-6 stability is evaluated;
and one final method/configuration is frozen.

## 14. Declarations

- No Level-6 training occurred before this clarification was frozen.
- Seed 0 is screening-only; fresh confirmation seeds are exactly 1/2/3.
- Checkpoint selection occurs independently per fresh seed with frozen
  Levels 1–5; seed-0 episode indices are not carried over.
- No Level-2 hard gate was added.
- Pairwise lexicographic ≥ 2/3 support defines stable finalist superiority.
- Metric-specific claims require their own ≥ 2/3 directional support.
- "NO UNIQUE STABLE FINALIST" means TEST remains sealed and external
  methodological review is required.

## 15. Status

**FROZEN — READY FOR LEVEL-6 FRESH-SEED RUNS ON EXPLICIT APPROVAL ONLY.**

This document authorizes no training by itself and makes no claim about
Reward V2 efficacy or adaptive acquisition.
