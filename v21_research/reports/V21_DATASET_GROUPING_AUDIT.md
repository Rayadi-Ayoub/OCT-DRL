# V2.1 Phase 1 — Dataset Provenance, Grouping & Leakage Audit

Date: 2026-11-05 · Author: Dataset Provenance & Leakage Audit Specialist (V2.1 Phase 1)
Status: **COMPLETE.** READ-ONLY on the frozen `workspace/workspace/oct-drl` tree (nothing
modified). All outputs are new files under `v21_research/`:

- `v21_research/data/cv_folds_v21.csv` — proposed grouped 5-fold assignment (160 rows)
- `v21_research/data/cv_folds_v21_audit.json` — machine-readable audit evidence
- `v21_research/data/build_cv_folds_v21.py` — deterministic generator (seed 202610244;
  re-run is **byte-identical**, md5-verified: `5766a6d51c68c948ea1fbe30c4077bf4`)

Governance: the fold CSV is derived **only** from `data/splits/v2/train.csv` +
`val.csv`. `test.csv` was read once for identity columns (`name/case_id/eye_id`) to
run the straddle audit (Task 2) — the same read-only identity use already sanctioned
by `reports/v2_patient_split_audit.md` governance; no test row influences any fold.

---

## 1. Grouping hierarchy (independently re-derived from the split CSVs)

Identifier columns present in all three split CSVs:
`name, disease, labeled, n_slices, case_id, eye_id, pic_id, max_burden, lesion_slices, label`.
(`pic_id` is empty on all 192 rows; `eye_id` carries the last two name digits for labeled
rows and mirrors `case_id` for unlabeled rows.)

Two coexisting ID schemes, exactly as documented in `reports/v2_patient_split_audit.md` §1:

| Row kind | `case_id` shape | grouping parse |
|---|---|---|
| labeled (104 vols) | `AMD37` | key = `AMD37` (disease + 2-digit case no.); trailing name digits = Picture ID = same-eye repeat scan |
| unlabeled (88 vols) | `AMD4502_unlabeled` | key = `AMD45` (first two digits; remaining digits are eye/picture of the same case) |

My independent re-count (`build_cv_folds_v21.py`, from the CSVs alone) reproduces every
published number:

- **192 volumes, 192 unique names, 135 case keys** (90 keys ×1 vol, 33 ×2, 12 ×3).
- Per stratum (keys / vols): AMD-labeled 43/62, AMD-unlabeled 30/44,
  DME-labeled 37/42, DME-unlabeled 25/44. Matches `split_metadata.json` and both reports.
- Labeled pool: **80 case keys (43 AMD + 37 DME) behind 104 volumes** — scans-per-eye
  multiplicity 1–3 (mean 1.30). Unlabeled pool: 55 keys behind 88 volumes.
- Splits 130/30/32 volumes = 85/23/27 case keys; labeled 65/18/21. Matches metadata.
- One disease and one labeled-status per key, no exceptions (asserted in-script).

**Hierarchy:** volume (192) → Picture ID = same-eye repeat scan → case key = one eye
(135) → true patient (≈120, unobservable).

## 2. Verdicts on the planning-phase claims

| Claim | Verdict | Evidence |
|---|---|---|
| **~69 patients behind 104 labeled volumes** | **VERIFIED** | Paper counts (via `v2_provenance.md` §4, PMC12894698): AMD-labeled 43 eyes of **36** patients (7 fellow-eye pairs), DME-labeled 37 eyes of **33** patients (4 pairs) → **69 patients**. Both labeled pools are 100 % complete in the release, so this count is exact, not estimated. |
| **~120 patients behind 135 case keys** | **VERIFIED (as an expectation)** | 16 fellow-eye pairs in the 224-volume source dataset; ~15.0 expected among the 135 released keys → ≈ 120 patients (bounded 119–125). Not exactly countable from the release. |
| **Split is case/eye-level clean** | **VERIFIED** | Independent re-check: **zero** case keys, zero naive `case_id`s, and zero `(case_id, eye_id)` pairs appear in more than one of train/val/test. All same-eye repeat scans are co-split. |
| **NOT patient-level clean; ~8 fellow-eye straddle pairs** | **VERIFIED as an expectation value; pairs NOT resolvable** | Expected **≈ 8.3** straddling pairs overall, **≈ 6.6 in the labeled pools** (AMD-lab 4.3, DME-lab 2.3), per `v2_provenance.md` §6 hypergeometric computation. These are *expected counts over unidentifiable pairs* — see below. |

**Which case keys straddle splits, under which grouping rule:**

- Case-key rule (the finest the release supports): **none — the audit list is empty.**
- Naive `case_id` rule (168 ids): none either (unlabeled repeat scans carry distinct
  case_ids, so this rule is finer still and trivially clean).
- True-patient rule: **unidentifiable.** Exactly what cannot be known and why:
  1. The release anonymizes each case number to **one eye** (Eye ID = 0 in all 192
     stems; grammar `(Case)(Eye)(Picture)`, verified in `v2_provenance.md` §2). A
     patient's two eyes appear as **two unrelated case numbers** with no linking field.
  2. The archive contains **no manifest** (296 tifs in 9 folders, nothing else).
  3. Timestamp adjacency and image-fingerprint pairing were both tried and are
     inconclusive (`v2_provenance.md` §7): cross-case fingerprint similarity (up to
     r = 0.93, including cross-disease pairs) overlaps the within-case range, so no
     pair can be named; timestamps are export-queue artifacts.
  - Consequence: the 11 provably-present labeled fellow-eye pairs (7 AMD + 4 DME)
    exist as 22 separate case keys, but **which 22 is unknowable from the release**.
    No split correction is computable; speculative merging of adjacent case numbers is
    explicitly contraindicated (`v2_provenance.md` §8).

## 3. Frozen probe contamination vs V2.1 CV — refit is REQUIRED

**What trained the frozen probe** (`experiments/v2_patient_clean/train_v2_classifier.py`,
sidecar `checkpoints/v2/classifier.sidecar.json`, log `v2_classifier_train.log`):

- Training set: **all 130 train.csv volumes** (65 labeled + 65 unlabeled) —
  `OCTVolumeDataset` without `labeled_only` (line 139); log header "train volumes=130".
  The optimizer updates the classifier **and the last two ResNet18 blocks**
  (`enc.features[-2:]`, line 150-151) — the encoder is not fully frozen either.
- Checkpoint selection: **all 30 val.csv volumes** (best-val-epoch over 18 labeled +
  12 unlabeled; denominator proof: val_acc 0.533 = 16/30, 0.667 = 20/30).
- Embeddings in `data/embeddings_v2/` (104 labeled: 65/18/21) were extracted with this
  probe (`extract_v2_embeddings.py`).

**Contamination analysis for pooled-train+val CV:** the V2.1 CV pool (160 vols) is
*exactly* the probe's train (130) + selection (30) sets. Therefore, under any fold
assignment whatsoever, every held-out fold contains only volumes the frozen probe was
trained on or selected against. **All 5 folds would be 100 % contaminated** — cached
`embeddings_v2` features are equally contaminated for the 83 labeled train/val volumes.

**Conclusion: fold-specific probe refitting is REQUIRED.** Within each fold, the probe
(encoder last-blocks + classifier) must be retrained on the fold's 4/5 training keys
only (~128 vols), and embeddings re-extracted for that fold's volumes. The frozen
`checkpoints/v2/classifier.pt` remains valid **only** for the sealed V2 TEST
evaluation, never for CV.

**Cost estimate (CPU, measured from `v2_classifier_train.log`):** ~4.6–4.8 s/batch,
65 batches/epoch, 5 epochs ≈ **25 min per probe fit**. Five folds ≈ **~2.1 h CPU**,
plus embedding re-extraction (~104 vols × 64 slices; minor, ~minutes). Entirely
feasible on this machine. (Optional: reuse ImageNet-pretrained ResNet18 init per fold,
exactly as the V2 script does — no extra data needed.)

## 4. Proposed patient-grouped 5-fold assignment (delivered)

File: `v21_research/data/cv_folds_v21.csv` (160 rows + header; columns
`name, disease, labeled, grouping_key, fold, v2_split, n_slices, lesion_slices`).

- **Pooling:** train+val = 160 vols, 108 case keys, 83 labeled vols
  (49 AMD-labeled / 34 DME-labeled — note the planning doc's "~52/~31" estimate was
  slightly off; re-tabulated as instructed, from identity columns only).
- **Grouping key:** the case key (disease + 2-digit case number) — the finest unit the
  release supports; it never merges two patients and always co-folds same-eye repeats.
  This is the justified proxy for patient identity (true patients unrecoverable, §2).
- **Stratification:** disease × labeled-status (4 strata), greedy seeded deficit
  assignment of whole keys to the volume-poorest fold, largest keys first, seeded
  tiebreak. Master seed family 20261024, CV sub-seed **202610244**, per-stratum offsets
  0–3. Deterministic; regeneration byte-identical (md5 `5766a6d51c…`).
- **Test safety:** zero case-key overlap between the 108 pooled keys and the 27 test
  keys (independently asserted, §2); the plan's "assert zero overlap with frozen TEST
  keys" check passes at key level.

**Achieved folds** (perfectly volume-balanced — 32 vols each):

| fold | vols | keys | AMD-lab | DME-lab | AMD-unlab | DME-unlab |
|---|---|---|---|---|---|---|
| 0 | 32 | 22 | 10 | 6 | 8 | 8 |
| 1 | 32 | 21 | 10 | 7 | 8 | 7 |
| 2 | 32 | 22 | 10 | 7 | 8 | 7 |
| 3 | 32 | 22 | 9 | 7 | 8 | 8 |
| 4 | 32 | 21 | 10 | 7 | 7 | 8 |

Labeled per fold 16–17 (train-on-4/5 ≈ 66–67 labeled vols — matches the plan's ≈66
target and the V2 65-volume RL training pool). Zero keys straddle folds by construction
(asserted in-script).

**Fellow-eye sensitivity (Task 4 requirement).** No linked groups can be *forced* into
one fold because no pair is identifiable — so instead, quantify the residual leakage
under the realized assignment. For each stratum, the probability that a hypothetical
fellow-eye pair (both eyes among the stratum's pooled keys) is co-folded is
Σ_f k_f(k_f−1)/(K(K−1)) = 0.162–0.175; expected straddling pairs:

| stratum | keys | expected pairs in pool | expected straddling |
|---|---|---|---|
| AMD-labeled | 32 | 3.88 | 3.20 |
| DME-labeled | 29 | 2.46 | 2.03 |
| AMD-unlabeled | 26 | 1.24 | 1.03 |
| DME-unlabeled | 21 | 1.69 | 1.41 |
| **total** | 108 | 9.27 | **≈ 7.7 (≈ 5.2 labeled)** |

Sensitivity-analysis protocol (recommended, cheap): (a) report the ≈ 5.2 labeled
expected straddling pairs as a stated limitation on all CV CIs; (b) repeat the grouped
assignment with 2–3 different seeds (seed-stability of fold rankings); (c) worst-case
bound: assume all ~5 labeled straddling pairs land with one eye in the validation fold
— fellow eyes share the disease label but present largely independent visual evidence
(`v2_provenance.md` §6 severity context), so the optimistic bias is bounded well below
V1's same-eye repeat-scan leakage. Do **not** merge adjacent case numbers.

## 5. Statistical supportability of 5-fold grouped CV

**Verdict: 5-fold grouped CV is supportable — with per-class CIs mandatory.**

- Per-fold labeled cells: AMD-labeled 9–10, DME-labeled 6–7. The smallest cell
  (6 DME-labeled) matches the scale of the frozen V2 val protocol (7 DME-labeled),
  for which the project already accepted case-key-clustered bootstrap CIs.
- Pooled over 5 folds, out-of-fold predictions cover all 83 labeled volumes
  (49 AMD / 34 DME) — materially better powered than the single 18-volume V2 val
  split, and each prediction is generated by a model that never saw that volume's key.
- 108 groups is adequate for 5 folds (~21–22 keys/fold); grouped 4-fold would give
  40-vol folds (~21 labeled) but 25 % larger training sets — a valid alternative if
  fold-to-fold variance proves high. **Recommendation: keep 5-fold as primary**
  (continuity with the plan and with V2 val cohort scale), add **2–3 repeated grouped
  re-splittings** (different seeds) as the variance-stabilizer rather than dropping to
  4-fold; report mean ± sd across repeats with key-clustered bootstrap CIs per repeat.
- Unlabeled volumes per fold (15–16) cannot score lesion/probe-supervision metrics;
  they serve encoder training and navigation episodes only — same rule as V2.

## Bottom line

1. All planning-phase claims **verified**: 69 patients behind the 104 labeled volumes
   (exact); ≈ 120 patients behind 135 case keys (expectation); ~8.3 (~6.6 labeled)
   expected fellow-eye straddle pairs — real but **unidentifiable**, no correction
   computable from the release.
2. The frozen probe **cannot** be reused in CV: it trained on all 130 train vols and
   was checkpoint-selected on all 30 val vols, so every CV fold would be fully
   contaminated. **Fold-specific probe refitting is required** — ~25 min CPU per fold,
   ~2.1 h for all five.
3. `cv_folds_v21.csv` delivers a deterministic (seed 202610244), test-untouched,
   case-key-grouped, disease×labeled-stratified 5-fold assignment: 32 vols/fold,
   16–17 labeled/fold, zero key overlap across folds and against frozen TEST keys.
4. 5-fold grouped CV is statistically supportable; supplement with repeated grouped
   re-splits and disclose the ≈ 5.2 expected labeled fellow-eye straddle pairs as a
   limitation on every CV confidence interval.
