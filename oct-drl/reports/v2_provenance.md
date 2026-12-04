# V2 Provenance Cross-Check — Patient Grouping vs the Raw Release

Date: 2026-10-24 · Author: Provenance Specialist (Phase E, amendment 2)
Status: **COMPLETE — one MATERIAL finding (§6): the 2-digit key is an
EYE-level (case) identifier, not a patient identifier. V2 is case/eye-level
clean, not strictly patient-level clean. No split files were modified.**

Evidence artifacts (all new, deterministic, no seeds needed — pure parsing/joins):
- `experiments/v2_patient_clean/provenance/build_provenance_manifest.py`
- `experiments/v2_patient_clean/provenance/fellow_eye_analysis.py`
- `experiments/v2_patient_clean/provenance/raw_archive_listing.txt` (full `7z l` output)
- `experiments/v2_patient_clean/provenance/provenance_manifest.csv` (192 rows)
- `experiments/v2_patient_clean/provenance/provenance_summary.json`
- `experiments/v2_patient_clean/provenance/timestamp_sessions.txt`
- `experiments/v2_patient_clean/provenance/pairwise_fingerprint_top.txt`
- `experiments/v2_patient_clean/provenance/candidate_pairs.json`
- `experiments/v2_patient_clean/provenance/adjacent_time_pairs.txt`

Sources: `data/raw_current_figshare_release/AMD_DME_3D_Dataset.7z` (listing
only, 19,649,824,069 bytes, matches `reports/DATASET_DOWNLOAD_MANIFEST.md`);
`data/processed/*.npz` + `metadata.csv`; `data/splits/v2/{train,val,test}.csv`
(**identity columns only** — `name`, `case_id`, `eye_id`, split routing; no
metric of any kind was computed from any split, and `data/splits/v2/test.csv`
was used only to record which case key routes where); the source publication
Huang et al., Scientific Data 2025/2026, [PMC12894698](https://pmc.ncbi.nlm.nih.gov/articles/PMC12894698/)
(figshare DOI 10.6084/m9.figshare.30582035, same release as the manifest).

---

## 1. Raw release inventory (definitive)

The archive contains **296 files in 9 folders and nothing else** — no CSV/JSON
patient manifest, no README:

| cohort dir | volume tifs | mask tifs |
|---|---|---|
| `AMD_DME_3D_Dataset\AMD_labeled\{input,label}\` | 62 | 62 |
| `AMD_DME_3D_Dataset\AMD_unlabeled\` | 44 | 0 |
| `AMD_DME_3D_Dataset\DME_labeled\{input,label}\` | 42 | 42 |
| `AMD_DME_3D_Dataset\DME_unlabeled\` | 44 | 0 |
| **total** | **192** | **104** |

- Every labeled volume has exactly one `_mask.tif`; every mask has a volume;
  no orphans either way (`provenance_summary.json`).
- All 192 raw volumes map 1:1 onto `data/processed/*.npz` (192 files) and all
  192 map into `data/splits/v2/` (0 unmatched in either direction). The
  processed corpus is a complete extraction of the release.
- **The "missing 32" are absent from the released archive itself** — this is
  not an extraction failure (§5).
- Data hygiene note: `data/processed/metadata.csv` has only **148 rows** (44
  volumes missing from it, e.g. AMD0501, AMD3701, DME1501). The npz corpus is
  complete; the CSV is stale. Nothing in V2 consumed `metadata.csv` (the split
  generator read the V1 split CSVs), but any future code must not treat it as
  the volume authority.

## 2. Naming grammar (verified, exact)

Paper, Data Records: *"(Case)(Eye ID)(Picture ID).tiff … e.g. AMD0101.tiff
indicates the first image of the first eye associated with the AMD case."*
Verified against all 192 release stems — every stem matches one of:

```
labeled:   (AMD|DME)(CC)(E)(P).tif            e.g. AMD3702  (+ _mask.tif)
unlabeled: (AMD|DME)(CC)(E)(P)_unlabeled.tif  e.g. AMD4502_unlabeled.tif
CC = 2-digit case number, E = 1-digit Eye ID, P = 1-digit Picture ID
```

Hard facts from the release (`candidate_pairs.json:grammar`):

- **Eye ID is `0` in every one of the 192 stems.** No `(CC)1(P)` file exists.
  ⇒ Each case number in the release denotes **exactly one eye** ("the first
  eye associated with the case"). There are no within-case fellow eyes.
- **Picture ID ∈ {1,2,3}** ⇒ multiple volumes per case are **repeat scans of
  the same eye** (the paper's "Picture ID"), not different eyes.
- Repeat-scan reading validated two ways:
  - timestamps: within-case repeats are typically seconds-to-minutes apart in
    the export queue (AMD2901/02: 56 s; AMD3301/03/02: within 4 min; AMD61
    pics within 3.5 min) and can be years apart (AMD0801/03: 2022-11-22;
    AMD0802: 2024-03-23) — consistent with same-eye follow-ups;
  - image fingerprints (mean axial projection + central B-scan, z-scored,
    28×28 downsampled; `pairwise_fingerprint_top.txt`): within-case pairs
    median r = **0.747** (n = 69) vs cross-case median r = 0.602 (n = 18 267).
- Case numbering is **contiguous and pool-structured**:
  AMD labeled = cases 01–43, AMD unlabeled = 44–73 (no gaps);
  DME labeled = 01–37, DME unlabeled = 38–62 (no gaps).
  (This corrects the audit's "labeled AMD01–40" — it is 01–43.)

## 3. Manifest

`provenance_manifest.csv`: 192 rows, one per raw volume —
`raw_path → cohort dir → parsed case/eye/picture → processed npz name →
n_slices/max_burden/lesion_slices → V2 split + case_id/eye_id`. Zero
unmatched at any join stage; `v2_case_id` equals the raw-name parse for all
192 rows (the V1→V2 row identities are faithful to the release).

## 4. Patient counts at each grouping level — exact reconciliation

Paper (Table 2 + prose, PMC12894698; 224 volumes, headline 125 patients):

| pool | volumes | eyes | patients | fellow-eye pairs |
|---|---|---|---|---|
| AMD labeled | 62 | 43 | **36** | 7 |
| AMD unlabeled | 60 | 33 | **31** | 2 (prose: "33 eyes of 31 patients"; Table 2 inverts this, an internal paper inconsistency already flagged by Scout A) |
| DME labeled | 42 | 37 | **33** | 4 |
| DME unlabeled | 60 | 28 | **25** | 3 |
| **total** | **224** | **141** | **125** | **16** |

The pool patient counts sum exactly to the 125 headline, which also implies
the paper treats the labeled/unlabeled pools as **patient-disjoint**.

Release (192 volumes, this work, from raw stems):

| grouping level | count |
|---|---|
| volumes | 192 (104 labeled / 88 unlabeled) |
| case keys = **eyes** (disease + CC) | **135** (AMD 73 = 43+30; DME 62 = 37+25) |
| repeat scans nested | every case holds 1–3 same-eye repeats; no (case, pic) collisions |
| true patients | **not directly observable** — bounded at 119–125, expected ≈ 120 (§6) |

Reconciliation vs the paper, per pool: **both labeled pools are 100 %
complete** — AMD 62 vols / 43 eyes and DME 42 vols / 37 eyes match the paper
exactly. The unlabeled pools are short exactly 16 + 16 = 32 volumes and
3 + 3 = 6 eyes. Because all 43 + 37 labeled eyes are present as 43 + 37
distinct case keys while the paper counts only 36 + 33 patients, **7 + 4 = 11
fellow-eye patient pairs are provably present in the release as two separate
case keys each**; up to 5 more pairs (2 AMD-unlabeled, 3 DME-unlabeled,
expected ≈ 4.0 fully present) hide in the unlabeled pools.

Errata to `reports/v2_patient_split_audit.md` (counts only; its split-level
guarantees are unaffected): AMD/DME key counts are **73/62**, not 87/48;
labeled AMD case range is 01–43, not 01–40.

## 5. The missing 32 volumes (224 − 192)

- Identity: **16 AMD-unlabeled + 16 DME-unlabeled volumes; zero labeled
  volumes are missing.** AMD-unlabeled: 44 of 60 vols, 30 of 33 eyes;
  DME-unlabeled: 44 of 60 vols, 25 of 28 eyes.
- Since every case number in the contiguous ranges is present, the missing
  volumes are additional Picture IDs of existing cases and/or the 6 missing
  eyes. The 6 missing eyes are either (a) `Eye ID = 1` second-eye scans
  within existing case numbers (the grammar allows `(CC)1(P)`; none are in
  the release) or (b) case numbers outside the released ranges. The release
  cannot distinguish these; no manifest exists inside the archive.
- **Bias assessment:** the labeled cohort — the only cohort that feeds the
  AMD/DME probe-classifier evidence — is complete at the volume, eye, and
  patient level (36 + 33 labeled patients all present). The missing data
  touch only the unlabeled pool (used for SSL encoder pretraining and as
  extra navigation volumes): −27 % of unlabeled volumes, ~10 % of unlabeled
  eyes. If the authors selected volumes for annotation by lesion clarity
  ("images … rigorously selected to ensure that lesion boundaries are
  clear"), unlabeled volumes may skew milder; the missing unlabeled volumes
  are not observable enough to test this. No correction is possible or
  required for the labeled task; the unlabeled-pool shortfall is a
  limitation to disclose, not a bias in the classification evidence.

## 6. VERDICT on the 2-digit grouping rule — READ CAREFULLY

**The key never merges two patients — but it DOES split patients, and the
task brief's safety direction was inverted.**

1. Each case number = exactly one eye of exactly one patient (Eye ID always
   0; paper's eye counts equal the case counts pool-by-pool). Same-eye
   repeat scans (Picture ID) are nested inside the key. So the key is
   *maximally fine*: it can never put two different patients in one group.
   There is **no merging failure** — the STOP condition as literally phrased
   in the assignment ("key merges distinct patients") does **not** trigger.
2. **But the premise "may only split one patient into two groups, which
   cannot cause leakage" is backwards.** Merging two patients into one key
   is the *safe* direction (they always share a split; it only coarsens the
   independence unit). **Splitting one patient across two keys is the
   leakage-dangerous direction** — the two keys are assigned independently
   and can land in different splits.
3. The paper's own counts prove patient-splitting occurs: 43 AMD-labeled
   eyes of 36 patients, etc. — **16 fellow-eye pairs in the full dataset,
   11 provably with both eyes in the release, ≈ 15.0 expected among V2's
     135 keys** (hypergeometric estimate; computation in §A of
   `candidate_pairs.json` lineage, numbers below). V2's "135 patients" is
   really **≈ 120 patients + ≈ 15 split pairs**.
4. Under the actual seeded V2 assignment, treating each pair as two
   independent draws within its stratum (key counts per stratum/split from
   the split CSVs), the **expected number of fellow-eye pairs straddling
   two V2 splits is ≈ 8.3 overall, ≈ 6.6 in the labeled pools** (AMD-labeled
   4.3, DME-labeled 2.3, AMD-unlabeled 0.6, DME-unlabeled 1.1). I.e., most
   likely 5–8 labeled patients have one eye in train and the fellow eye in
   val/test.

**Consequence: the V2 split is case/eye-level clean — all same-eye repeats
are co-split, which removes the catastrophic V1 leakage class — but it is
NOT strictly patient-level clean.** The claim "strict patient-level split"
must be downgraded to: *eye-level split with an expected ~8 unidentifiable
fellow-eye pairs (of ~15) straddling splits; ≈ 120 true patients.*

**Severity context (honest, not alarmist):** fellow-eye leakage is a much
weaker channel than V1's same-eye repeat-scan leakage. For the AMD-vs-DME
probe, fellow eyes share the label and patient-level factors but present
largely independent visual evidence; there are no near-duplicate image pairs
across cases (§7). V2 remains a decisive improvement over V1 — but the
patient-level CIs/effect sizes planned for the frozen TEST must be computed
per *eye-key* and described as such, or interpreted with the ≈ 8-pair
straddle as a stated limitation.

## 7. Can the specific pairs be identified from the release? — NO (evidence)

Three attempts, all negative/inconclusive (so **no correction to
`data/splits/v2/` is computable from available evidence**):

- **Archive manifest:** none exists (9 folders, 296 tifs, nothing else).
- **Timestamps** (`timestamp_sessions.txt`, `adjacent_time_pairs.txt`): the
  dates are export-queue times. Cross-case adjacencies of 1–15 min are
  ubiquitous (82 pairs at 60–900 s gaps) and include obviously different
  patients in a clinical queue; same-case repeats sit in the same gap range.
  39/82 (48 %) of these adjacency pairs straddle V2 splits — indistinguish-
  able from random assignment. Some sessions are suggestive (AMD0803 →
  AMD3502 → AMD0801 interleaved within 12 min on 2022-11-22; AMD4401 →
  AMD4501 231 s apart on 2024-08-01; AMD61 → AMD62 ~4 min apart on
  2024-02-06) but each is equally consistent with consecutive patients.
  Batch-copy days (2024-03-05/06, 2025-11-10; sub-minute gaps for dozens of
  files) are packaging artifacts and were excluded.
- **Image fingerprints** (`pairwise_fingerprint_top.txt`): too coarse to
  name pairs. The top cross-case similarities (up to r = 0.93) overlap the
  within-case range, and the top-60 cross-case lists contain many
  **cross-disease** pairs (e.g. AMD2402–DME4501, r = 0.92), which caps the
  method's specificity: generic fovea-centered retinal morphology dominates
  the descriptor. No cross-case pair is a credible same-eye duplicate —
  which independently confirms that **no two case keys share an eye**
  (consistent with the paper's eye counts = case counts).

## 8. Correction required to data/splits/v2/ — none possible from evidence; recommendation

- **Do not modify the split files** (also per governance). No evidence-based
  pairing exists to merge; speculatively merging adjacent case numbers would
  sacrifice real independence units without verified benefit and is
  explicitly NOT recommended.
- Recommended remediation path, in order:
  1. **Reframe, don't re-split** (default): describe V2 as a strict
     case/eye-level split; report ≈ 120 true patients / 135 eye-keys; state
     the expected ~8 straddling fellow-eye pairs as a limitation; keep all
     patient-level statistics at the key level with this disclosure.
  2. **Obtain ground truth** (if pursued before thesis submission): request
     the case↔patient mapping from the authors (Sichuan Provincial People's
     Hospital cohort; correspondence via the Scientific Data article) or a
     release update with a manifest. IF a pairing arrives, the correction
     would be: merge each fellow-eye pair into one patient unit and re-run
     `make_patient_split.py` logic on the merged units (expected: 135 →
     ~120 units; assignments would reshuffle; all downstream V2 results
     would need regeneration). This is reported, not executed.
- Independent of the pairing question, fix-on-sight items for later phases:
  `data/processed/metadata.csv` is 44 rows short (use npz + this manifest as
  authority); audit errata in §4.

## 9. Bottom line for Phase E gating

- Provenance of every processed volume to the raw release: **verified, 192/192.**
- Grammar: **documented and verified**; repeat scans and eyes correctly nested.
- Missing-32: **all unlabeled; labeled cohort complete; no classification-task bias.**
- 2-digit key: **not a patient key — an eye key.** No merging (the briefed
  STOP condition) exists; patient-splitting does (≈ 15 pairs, ≈ 8 expected
  straddling). **This downgrades the "patient-clean" claim, does not
  invalidate V2, and does not block the encoder retrain** — provided all
  downstream claims/statistics adopt the eye-level framing (or ground-truth
  pairing is obtained first, per §8 option 2).
