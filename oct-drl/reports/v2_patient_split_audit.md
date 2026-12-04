# V2 Patient-Clean Split Audit (Phase D)

Date: 2026-10-24 · Author: Dataset/Leakage Specialist · Master seed: **20261024**
Artifacts: `experiments/v2_patient_clean/make_patient_split.py`,
`data/splits/v2/{train,val,test}.csv`, `data/splits/v2/split_metadata.json`

Governance compliance: V1 files untouched (md5-verified, see §6); no test
metrics computed — `test.csv` was read only for identity/stratification
columns (`name, disease, labeled, n_slices, case_id, eye_id` plus mechanical
re-routing of its existing rows); all outputs are in new paths only.

> **Errata & provenance amendment (per `reports/v2_provenance.md`, same
> date).** (a) The 2-digit grouping key is a **case/eye-level** identifier
> (disease + case number = exactly one eye of one patient), **not** a patient
> identifier: the source dataset contains ~120 true patients behind the 135
> case keys, with ~16 fellow-eye pairs (both eyes of one patient under two
> case numbers) that cannot be identified from the release; an expected ~8.3
> of these pairs (~6.6 in the labeled pools) straddle V2 splits. V2 is
> therefore **case/eye-level clean, not strictly patient-level clean** — a
> disclosed limitation. Same-eye repeat scans (the catastrophic V1 leakage
> class) ARE correctly co-split, and the key never merges two patients
> (conservative in the safe direction for same-eye repeats; it simply cannot
> see fellow eyes). Everywhere below, read "patient" as **case key (eye)**.
> (b) Count errata: AMD/DME case-key totals are **73/62**, not 87/48; the
> labeled AMD case range is **01–43**, not 01–40. (c) Missing volumes: the
> paper reports 224 volumes, the release contains 192; the 32 missing volumes
> are **all unlabeled**, so there is zero bias on the labeled cohort (§8).

---

## 1. Cohort analysis — the true case-key (eye) count is 135, NOT 168

Source: `data/splits/{train,val,test}.csv` (124 + 29 + 39 = **192 volumes**, all
unique `name`s; V1 md5s match the Phase-0 records exactly:
train `10c7ed26ea34…`, val `a851e8165f72…`, test `90f79a49bfde…`).

**Critical structural finding.** Two different ID schemes coexist in V1:

| Row kind | `case_id` shape | example | eye info |
|---|---|---|---|
| labeled (104 vols) | `AMD37` (disease + 2-digit case no.) | name `AMD3702` = case `AMD37` + eye `0` + picture `2` (V1's `eye_id` stores the last two digits) | `eye_id` ∈ {01,02,03} |
| unlabeled (88 vols) | `AMD4502_unlabeled` (case+eye+picture, 4 digits) | name = case_id = eye_id | case/picture embedded in string |

Grouping by `case_id` (the naive reading, and what earlier phases implicitly
did) yields **168 "cases"** — but unlabeled case_ids like `AMD4501_unlabeled`
and `AMD4502_unlabeled` are **same-eye repeat scans of one case (AMD45)**:
the provenance cross-check verifies Eye ID = 0 in all 192 release stems and
Picture ID ∈ {1,2,3} (`reports/v2_provenance.md` §2). The grouping key is
**disease prefix + first two digits** — an **eye-level case key**, not a
patient key (see the amendment above) — giving:

- **135 unique case keys (eyes)** (192 volumes; 90 keys ×1 vol, 33 ×2 vols,
  12 ×3 vols); ≈ 120 true patients sit behind them (~16 fellow-eye pairs in
  the source dataset, unidentifiable from the release)
- Disease per case key: exactly one disease per key, no exceptions
- **73 AMD case keys / 62 DME case keys** (erratum: this line originally
  read 87/48); at key level the labeled pool is 80 keys (43 AMD-labeled/62
  vols, 37 DME-labeled/42 vols), the unlabeled pool is 55 keys (30 AMD/44
  vols, 25 DME/44 vols)
- **Labeled/unlabeled case-key ID ranges are disjoint**: labeled AMD01–43
  (erratum: originally AMD01–40), DME01–37; unlabeled AMD44–73, DME38–62.
  No case key has both labeled and unlabeled volumes; no key mixes diseases
  (both asserted in the script).
- The 88 unlabeled volumes are the all-zero-mask volumes — **UNLABELED, never
  lesion-negative** (0 labeled volumes have `lesion_slices == 0`).
- Anomalies carried over from V1: `DME0101` (350 slices) and `DME1501`
  (305 slices) are the only non-512-slice volumes; both landed in V2 train.
  `pic_id` is empty for all 192 rows (schema column preserved for parity).

### V1 leakage is worse than previously documented

The known state cites "13 case_ids span splits". Re-counted at the 2-digit
**case-key (eye)** level, **29 case keys** (21.5% of the cohort) span more
than one V1 split. The 13 case_id-level overlappers are all labeled keys
(AMD08, 19, 24, 28, 29, 32, 33, 35, 36, 37, DME06, 07, 32); the other 16
are unlabeled keys whose same-eye repeat scans V1 scattered across splits
(e.g. both repeat scans of AMD45 in different splits). (At the true patient
level the V1 overlap can only be as large or larger, since ~16 fellow-eye
pairs exist — but the pairs are unidentifiable from the release, so 29/135
keys is the honest countable unit.) Either way, this strengthens the
standing conclusion: **every V1 predictive number is preliminary**.

## 2. Design

Strict case-key-level partition (eye-level clean; the finest unit the
release supports); stratified by disease × labeled-status without ever
splitting a case key — which guarantees no same-eye repeat scan crosses
splits. Targets:

1. labeled val ≈ **18 volumes**, labeled test ≈ **21 volumes** (historical
   evaluation cohort sizes, for statistical continuity)
2. case-key ratio ≈ 65/15/20 train/val/test
3. disease balance within each split as a soft goal only

Per-stratum targets (greedy seeded deficit assignment, largest case keys
first, ties broken by seeded shuffle; deterministic tie-break order
train→val→test):

| stratum | keys / vols | unit | train / val / test target |
|---|---|---|---|
| AMD labeled | 43 / 62 | volumes | 38 / 11 / 13 |
| DME labeled | 37 / 42 | volumes | 27 / 7 / 8 |
| AMD unlabeled | 30 / 44 | keys | 23 / 3 / 4 |
| DME unlabeled | 25 / 44 | keys | 18 / 3 / 4 |

Labeled targets sum to exactly 65 / 18 / 21 labeled volumes; unlabeled key
targets (41/6/8) were tuned so the global key ratio lands near 65/15/20
after the labeled strata consume their share. Determinism: master seed
20261024, per-stratum sub-seeds 202610240–3 (recorded in
`split_metadata.json`); regeneration is byte-identical (md5-verified).

## 3. Achieved splits

| split | case keys | volumes | labeled vols (AMD/DME) | unlabeled vols | labeled keys (AMD/DME) |
|---|---|---|---|---|---|
| train | 85 (63.0%) | 130 (67.7%) | 65 (38/27) | 65 | 44 (22/22) |
| val   | 23 (17.0%) | 30 (15.6%) | **18** (11/7) | 12 | 17 (10/7) |
| test  | 27 (20.0%) | 32 (16.7%) | **21** (13/8) | 11 | 19 (11/8) |

- **Continuity targets hit exactly**: 18 labeled val volumes, 21 labeled test
  volumes; train's 65 labeled volumes also coincidentally match V1 train.
- Case-key ratio 63.0/17.0/20.0 vs target 65/15/20 — deviation ±2 pts,
  accepted (see §5).
- Every one of the worst V1-leaked case keys — AMD37 (incl. the pathological
  AMD3702 oscillator), 3-repeat-scan AMD08, DME06, DME07 — landed in
  **train**; V2 val/test contain zero previously test-contaminated case keys.

## 4. Overlap-check table (all computed from the written files, independent re-check)

| check | train∩val | train∩test | val∩test |
|---|---|---|---|
| case key (2-digit grouping) | EMPTY | EMPTY | EMPTY |
| volume name | EMPTY | EMPTY | EMPTY |
| (case_id, eye_id) pair | EMPTY | EMPTY | EMPTY |

- No duplicate volumes within or across splits (192 rows, 192 unique names).
- Coverage: V2 names == V1 names exactly; every V1 volume appears exactly once.
- Row fidelity: every V2 row merges verbatim into V1 on all 10 columns — no
  value was added, removed, or edited; schema and column order identical to V1.
- One disease per case key and homogeneous labeled-status per case key hold
  across all of V2.
- Pre-write validation is also enforced inside the script, which additionally
  **refuses to overwrite** existing outputs (verified: exits 1).

## 5. Deviations, imbalances, and honest caveats

1. **Case-key ratio** 63/17/20 vs 65/15/20: the 18/21 labeled-volume continuity
   targets were prioritized (met exactly). Closing the remaining gap would
   require moving labeled case keys out of val/test, which would break 18/21.
2. **Class balance (AMD skew)**: the labeled pool itself is skewed — 62 AMD vs
   42 DME labeled volumes (keys 43 vs 37). This propagates: test labeled is
   13 AMD / 8 DME. Diagnosis metrics on V2 test will have an AMD-tilted base;
   report per-class metrics. **No leakage protection was traded for balance.**
3. **Tiny DME test cell**: 8 labeled DME test volumes (19 labeled test
   case keys total). Any V2 test accuracy will have wide confidence intervals —
   treat as a smoke check, not a powered comparison; CIs are mandatory.
4. **Unlabeled volumes in val/test (12/11)**: these have no lesion masks and
   cannot score lesion rewards or probe-classifier supervision. Downstream
   specialists must decide whether V2 evaluation uses labeled volumes only
   (recommended; keeps cohorts at 18/21) and what role unlabeled val/test
   volumes play (agent-side navigation eval at most).
5. **Grouping assumption — RESOLVED by `reports/v2_provenance.md`**: the
   2-digit key (labeled `AMD01`–`AMD43`, unlabeled
   `<case><eye><picture>_unlabeled`, disjoint numeric ranges) is an
   **eye-level case key**, not a patient key. The key never merges two
   patients — the conservative, safe direction: same-eye repeat scans are
   always co-split, so the catastrophic V1 leakage class stays removed. But
   it **cannot see fellow eyes**: ~16 fellow-eye pairs exist in the source
   dataset (~15 expected among V2's 135 keys), and an expected ~8.3 (~6.6 in
   the labeled pools) straddle V2 splits with no way to identify them from
   the release. V2 is therefore **case/eye-level clean, not strictly
   patient-level clean** — a disclosed limitation. No split correction is
   computable from available evidence, and speculative merging of adjacent
   case numbers is explicitly NOT recommended (provenance §8). If the authors
   supply a case↔patient mapping, re-run the split on merged patient units
   (135 → ~120 units; all downstream results would need regeneration).
6. **Identity of unlabeled donors**: unlabeled case keys occupy a disjoint ID
   range from labeled ones, so no labeled/unlabeled cross-contamination is
   possible even if the 2-digit parsing were wrong for individual rows.
7. V1 quirks inherited verbatim: two non-512-slice volumes (both in train);
   empty `pic_id` column retained for schema parity.

## 6. Reproduction

```
PYTHONPATH=. ../../../tools/tools/python.exe experiments/v2_patient_clean/make_patient_split.py
# seed 20261024; refuses to overwrite; byte-identical regeneration verified via md5
```

Input integrity: V1 md5s recorded in `data/splits/v2/split_metadata.json`
match the Phase-0 records cited in `reports/01_5_environment_correction.md`.
V1 `data/splits/*.csv`, `results/final_test/`, and `results/5d_adaptivity/`
were not modified in any way.

## 7. Flags for other specialists

- **Update the leakage narrative**: "13 case_ids" → **29 case keys (eyes)**
  spanned V1 splits (21.5% of the 135-key cohort). Strengthens, does not
  change, the preliminary-only status of V1 results.
- The degenerate-policy evidence (mean ~1 scan/volume, AMD3702 oscillation) is
  unaffected — AMD37 is in V2 train, so V2 val/test conclusions will not be
  confounded by that specific case key.
- Reward/training specialists: lesion-burden scale and Reward-V2 constants are
  unchanged; V2 train has 65 labeled + 65 unlabeled volumes (130 total) vs
  V1's 124 — re-tune nothing, but expect slight shifts from case-key regrouping.
- Evaluation specialist: freeze the rule "V2 test metrics are computed once,
  at the end" — the 21-volume labeled test set is now genuinely unseen.

## 8. The missing 32 volumes (paper's 224 − release's 192)

Added per `reports/v2_provenance.md` §5 (raw-archive listing verified).

- The source publication reports 224 volumes; the released archive contains
  exactly 192 (296 files in 9 folders, nothing else). The 32 missing volumes
  are **absent from the release itself** — not an extraction failure: all
  192 raw volumes map 1:1 onto `data/processed/*.npz` and into V2.
- Identity: **16 AMD-unlabeled + 16 DME-unlabeled volumes; zero labeled
  volumes are missing.** Both labeled pools are 100 % complete — AMD 62
  vols / 43 eyes and DME 42 vols / 37 eyes match the paper exactly.
- **Bias assessment: zero bias on the labeled cohort.** The labeled cohort —
  the only cohort feeding the AMD/DME probe-classifier evidence — is complete
  at the volume, eye, and patient level (all 36 + 33 labeled patients
  present). The shortfall touches only the unlabeled pool (SSL encoder
  pretraining / extra navigation volumes): −27 % of unlabeled volumes, ~10 %
  of unlabeled eyes. A mildness skew in the unlabeled pool is possible but
  unobservable from the release. This is a limitation to disclose, not a
  bias in the classification evidence; no correction is possible or required
  for the labeled task.
