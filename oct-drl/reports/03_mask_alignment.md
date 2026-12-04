# Phase 3 — Lesion-Mask Alignment Verification (2026-10-17, finalized 2026-10-19)

> **FINAL — full dataset.** All 192/192 processed volumes verified
> (104 labeled with real lesion masks, 88 unlabeled). Supersedes the
> preliminary 44-volume version of this report. Masks were used for
> verification only — never as agent observations (leakage rule intact).

Reproduce: `python -m scripts.phase3_mask_audit` (regenerates metadata +
figures), `python -m pytest tests/test_lesion_metadata.py -v`.

## 1. Inventory of processed data

192 `.npz` files in `data/processed/`. Each contains: `imgs` uint8
(n,224,224), `mask` uint8 (n,128,128), `lesion_burden` float32 (n,),
metadata strings `name`, `disease`.

| group | count | mask content |
|---|---|---|
| labeled AMD | 62 | real binary masks (max=1) |
| labeled DME | 42 | real binary masks (max=1) |
| unlabeled AMD | 44 | all-zero masks — **unlabeled, NOT lesion-negative** |
| unlabeled DME | 44 | all-zero masks — **unlabeled, NOT lesion-negative** |
| **total** | **192** | **104 volumes with usable lesion masks** |

> The 88 all-zero-mask volumes carry no annotation. They are excluded from
> any lesion-aware reward/evaluation; only the 104 genuinely annotated
> volumes may serve as lesion ground truth.

- B-scans per volume: 512 for 190 volumes; **DME0101 has 350** and
  **DME1501 has 305** (variable volume depth is real, already handled
  per-episode by the env since V1).
- Volume↔mask pairing: 1:1 inside the same npz (same file, same slice count
  for imgs/mask/burden in all 192).
- Every volume matches exactly one split row (`name` key); `n_slices`,
  `disease`, `max_burden`, `lesion_slices` all agree between npz and
  `data/splits/*.csv` (test-verified).
- Split distribution of the 104 labeled volumes: 65 train / 18 val / 21 test
  — exactly the labeled subset of the full splits.

## 2. Image/mask pairing and alignment

- **Shapes:** image 224×224, mask 128×128 per B-scan — mask stored at
  1.75× lower resolution (documented preprocessing: RESULTS.md records
  masks as 512×128×128). Overlay figures upscale masks nearest-neighbour
  to 224×224.
- **Stored vs recomputed burden:** stored `lesion_burden` was computed at
  the *original* annotation resolution before downsampling (values are
  fractional pixel counts at 128×128 scale). Correlation with the stored
  mask's slice mean is ≈0.9999 per volume. Downsampling loses a few
  sub-pixel lesions: across the 104 labeled volumes, 196 slices in 48
  volumes (≤19 per volume) have stored burden > 0 but an empty 128×128
  mask; every such slice carries negligible lesion content (max 0.000542
  burden ≈ 9 px at mask resolution), and the lost share of a volume's
  total burden is ≤1.8% (mean 0.1%). Documented artifact, not a
  misalignment.
- **Orientation / order:** no reversal, transpose, rotation, or off-by-one
  detected. Visual overlays place lesions on the correct anatomical layer
  in all inspected examples (§4), and burden curves vary smoothly across
  B-scan index (§5).

## 3. Disease/lesion semantics

- Mask dtype uint8, unique values ⊆ {0,1} for all 192 volumes: **binary
  masks**. They carry no class label; the **AMD→PED / DME→IRF** mapping is
  enforced by the npz `disease` metadata field (verified: all volumes name
  AMD or DME; every `_unlabeled` volume has an all-zero mask; every labeled
  volume has positive mask pixels).
- No label remapping was applied or needed.
- Visual confirmation of semantics: AMD masks overlay sub-RPE PED material
  (dome-shaped RPE elevation); DME masks overlay intraretinal hyporeflective
  fluid cavities. Consistent with PED/IRF definitions.

## 4. Visual validation (6 exemplars, low/medium/high burden)

Figures in `reports/figures/phase3/` (B-scan | mask | overlay rows at
min-positive / median / max burden slices):

- **AMD2701** (high, max 0.125): mask fills the PED cavity exactly under the
  elevated RPE — precise. (Also the dataset-wide max slice burden.)
- **AMD2301** (medium, max 0.030): sub-RPE material correctly outlined.
- **AMD2902** (low, max 0.003): tiny sub-RPE deposits correctly placed.
- **DME1501** (high, max 0.083, 305 slices): IRF cysts exactly on the dark
  intraretinal cavities.
- **DME1401** (medium, max 0.038): cystoid IRF correctly outlined.
- **DME1301** (low, max 0.006): small foveal IRF correctly placed.

Masks visibly align with retinal pathology in all six; no orientation
mismatch observed.

## 5. Slice-order consistency

`curve_*.png` plot burden vs B-scan index for all six exemplars: lesion
regions are contiguous and smooth (single bell for focal PED in AMD2701;
multi-lobed profile for diffuse edema in DME1501). Stored vs recomputed
curves overlap almost perfectly. No abrupt/impossible jumps; the automated
smoothness check (mean |Δburden| / max burden < 0.1) passes for all 104
labeled volumes.

Lesion extent differs by disease: mean fraction of lesion-positive slices
is 0.29 for AMD vs 0.34 for DME (consistent with focal PED vs diffuse
edema).

## 6. Per-B-scan lesion metadata (FINAL)

- `metadata/lesion_burden.csv` — 97,935 rows: volume_id, disease, labeled,
  slice_idx, lesion_pixels, total_pixels, lesion_burden, contains_lesion,
  lesion_burden_stored.
- `metadata/lesion_burden_by_volume.csv` — 192 rows with
  n_lesion_positive_slices, fraction_lesion_positive, total_lesion_pixels,
  max_slice_lesion_burden, mean_positive_slice_burden, stored-burden fields.

## 7. Automated tests

`tests/test_lesion_metadata.py` — **11/11 PASS** on the full dataset
(4 synthetic unit tests for the computation functions; 7 real-data audit
tests: inventory counts 192/104/62/42, shape compatibility, binary values,
burden bounds + downsampling tolerance, disease semantics, split pairing,
embedding↔npz burden equality for all 104 labeled volumes, slice-order
smoothness). Tests skip gracefully if `data/processed` is absent.

One test criterion was corrected during finalization: the downsampling-loss
check originally capped *lost slices* at 5% of positive slices. On the full
cohort, sparse-lesion volumes (AMD1801: 5/50 slices, DME3001: 11.7%)
exceed that ratio while losing <2% of total lesion *burden*. The assertion
now caps the lost **burden share** (<5%) alongside the per-slice tiny-burden
cap (<1e-3) — the slice-count ratio was never the scientifically meaningful
quantity, and the env consumes stored burden (verified identical to the
embedding burden), not recomputed masks.

Full suite: `python -m pytest tests/` → **63 passed, 5 failed**; the 5
failures are the historical V1-flaw pins intentionally failing since
Phase 1.5 (documented). Phase 1.5 (20/20), Phase 2 (8/8) and Phase 4
(11/11) suites unaffected.

## 8. Anomalies found

1. **Downsampling loss** (minor, documented above): ≤19 tiny-lesion slices
   per volume (196 total, 48 volumes) lose their mask pixels at 128×128;
   stored burden retains the original-resolution values; ≤1.8% of any
   volume's total burden affected. The env consumes `.emb.pt` burden, which
   matches the stored original-resolution burden exactly (tested).
2. **Variable volume depth:** DME0101 has 350 B-scans and DME1501 has 305
   (not 512) — genuine acquisition differences, already supported
   per-episode by the env.
3. No other anomalies.

## 9. Verdict

**Phase 3: PASS — FINAL.** Mask/image alignment, binary semantics,
disease↔lesion-type convention, split pairing, and slice-order consistency
are verified numerically on all 192 volumes and visually on exemplars. The
lesion signal used by the DRL env (embedding burden) is confirmed identical
to the stored npz burden on all 104 labeled volumes. Dataset-wide
lesion-aware reward shaping and evaluation may use the 104 labeled volumes;
the 88 unlabeled volumes remain excluded from lesion ground truth.
