# Phase 4 — Single-B-Scan Informativeness Analysis (2026-10-19)

> **ORIGINAL V1 SOURCE/ARTIFACTS RECOVERED AND VERIFIED; CURRENT ENVIRONMENT
> = ORIGINAL V1 + APPROVED PHASE 1.5/2 CORRECTIONS.** Analysis-only phase:
> no training, no fine-tuning, no reward changes, no checkpoint
> modifications. Frozen genuine classifier: `checkpoints/classifier.pt`,
> md5-verified `76b468f6c7690f2669bb39de64f77fcd`, eval mode, gradients
> disabled.

## 0. Cohort (derived from verified files, not notes)

- 104 labeled volumes: **62 AMD / 42 DME**; every volume belongs to exactly
  one split; IDs = the 104 `data/embeddings/*.emb.pt` files exactly.
- train 65 (39 AMD / 26 DME) · val 18 (12 AMD / 6 DME) · test 21
  (11 AMD / 10 DME)
- 52,879 B-scan slices total; 512 slices per volume except **DME0101 and
  DME1501 (305 each)** — variable depth, handled per-volume.
- Classifier path (documented): historical `VolumeClassifier.forward`
  mean-pools rows then applies the MLP head; for a single B-scan the pool is
  the identity, so per-slice evaluation = `head(z_slice)` — verified equal
  to one-row `forward` calls to 1e-6 (test). Lesion burden is **post-hoc
  ground truth only**; it never enters the classifier (tested).

## 1. Primary results

### A. Slice-level accuracy (descriptive — slices within a volume are correlated)

| split | slice acc |
|---|---|
| train | 0.705 |
| val | 0.583 |
| test | 0.729 |

### B. Volume-macro fraction correct (per-volume correct fraction, summarized across volumes)

| split | mean | median | sd | IQR | min | max | bootstrap-95% (by volume, 10k, seed 42) |
|---|---|---|---|---|---|---|---|
| train | 0.708 | 0.731 | 0.285 | [0.46, 0.98] | 0.12 | 1.00 | [0.64, 0.78] |
| val | 0.583 | 0.591 | 0.348 | [0.25, 0.98] | 0.12 | 1.00 | [0.43, 0.73] |
| test | 0.729 | 0.818 | 0.308 | [0.46, 1.00] | 0.12 | 1.00 | [0.60, 0.85] |

### C. True-class probability (across volumes)

| split | mean of means | median | mean of max | mean of min |
|---|---|---|---|---|
| train | 0.683 | 0.690 | 0.995 | 0.303 |
| val | 0.639 | 0.610 | 0.999 | 0.301 |
| test | 0.721 | 0.734 | 1.000 | 0.325 |

### Baselines (per split; Random-1: 1000 reps, seed 42)

| split | Random-1 mean ± sd [p2.5, p97.5] | Central-1 (idx N//2) | Oracle-1 (POST-HOC, NOT DEPLOYABLE) |
|---|---|---|---|
| train | 0.706 ± 0.044 [0.62, 0.78] | 0.938 | 1.000 |
| val | 0.583 ± 0.084 [0.44, 0.72] | 0.944 | 1.000 |
| test | 0.731 ± 0.069 [0.62, 0.86] | **1.000** | 1.000 |

### Lesion strata (burden = post-hoc ground truth)

| disease | stratum | n slices | accuracy | mean true-class p | median true-class p |
|---|---|---|---|---|---|
| AMD | zero-burden | 22,490 | **0.327** | 0.487 | 0.473 |
| AMD | lesion+ | 9,254 | **0.908** | 0.895 | 1.000 |
| DME | zero-burden | 13,874 | **0.969** | 0.717 | 0.694 |
| DME | lesion+ | 7,261 | **0.995** | 0.946 | 0.998 |

### Spearman(lesion burden, true-class probability)

AMD ρ = 0.685 · DME ρ = 0.704 · pooled ρ = 0.689 (all p < 1e-10).

### Per-disease slice accuracy by split

| split | AMD | DME |
|---|---|---|
| train | 0.534 | 0.969 |
| val | 0.382 | 0.984 |
| test | 0.486 | 0.997 |

## 2. Answers to the Phase-4 questions

**Q1. Can individual B-scans classify AMD vs DME accurately?**
Partially. A random single B-scan is correct for ~58–73% of volumes.
Accuracy is highly slice-dependent; the task is NOT trivially solved by an
arbitrary slice (except DME — see Q6/Q8).

**Q2. How much does accuracy vary across B-scans within the same volume?**
Enormously. Per-volume correct fraction spans 0.12 → 1.00 in every split
(sd ≈ 0.29–0.35). Within a volume, peripheral slices are often wrong while
central/lesion-bearing slices are right.

**Q3. How strong is Random-1?** train 0.706, val 0.583, test 0.731 — far
below the dense 512-slice result (≈0.97–1.00). A non-adaptive one-scan
strategy is NOT sufficient on average.

**Q4. How strong is Central-1?** Very strong: train 0.938, val 0.944,
test 1.000. The central macular B-scan is systematically informative —
a deterministic, non-adaptive baseline any adaptive policy must beat
*on efficiency-adjusted terms*.

**Q5. Is confidence associated with lesion burden?** Yes — Spearman ρ ≈
0.69–0.70 per disease. Confidence saturates near 1.0 for almost any
burden > 0 (figures 4/5).

**Q6. Are lesion-positive slices more informative?** Clearly for AMD
(0.908 vs 0.327). For DME, lesion+ slices are better still (0.995 vs 0.969)
but zero-burden DME slices are already almost always correct.

**Q7. Does informativeness depend on position?** Strongly for AMD:
peripheral slices ≈ 0.2 accuracy, center ≈ 0.9 (figure 2). DME accuracy is
nearly flat ≈ 1.0 across the whole volume.

**Q8. Does the classifier rely only on PED/IRF lesions?**
- AMD: largely yes — zero-burden AMD slices classify at 0.327 (worse than
  the 60% base rate); PED-bearing slices drive the signal.
- DME: **no** — zero-burden DME slices classify at 0.969. Disease
  information is present outside annotated IRF slices (plausibly diffuse
  retinal thickening / global morphology, since the mask annotates only
  fluid). We cannot distinguish global-morphology from acquisition/dataset
  cues with this data; we report the asymmetry without claiming leakage.

**Q9. Implications for Reward V2 (design implications only — NOT
implemented):**
1. Classification accuracy alone cannot evidence adaptive navigation —
   Central-1 already achieves test 1.000. Reward V2 must make efficiency
   (InspectionRatio) and lesion coverage first-class, and final claims must
   rest on navigation/selection/stopping metrics plus lesion coverage, not
   accuracy.
2. The AMD/DME asymmetry means a single reward shared across classes will
   experience very different information gradients per class; AMD requires
   finding PED-bearing central slices (genuine search problem), DME does
   not. Report per-class behavior separately in all future experiments.
3. Lesion-coverage reward (incremental, normalized — as planned) remains
   meaningful: burden correlates with confidence (ρ ≈ 0.7), and coverage of
   lesion area is a property Central-1 does not optimize.
4. Since a strong classifier makes single-scan classification easy at the
   center, the interesting DRL question shifts to: can the agent find
   lesion-relevant slices from arbitrary starts with minimal inspection —
   i.e., beat Central-1/Random-K on the efficiency–coverage frontier rather
   than on raw accuracy.

## 3. Outputs

- `results/phase4/slice_predictions.csv` — 52,879 rows (per-slice
  predictions, burden post-hoc)
- `results/phase4/volume_summary.csv` — 104 rows
- `results/phase4/random1_summary.csv` — Random-1 per split
- `results/phase4/phase4_summary.json` — machine-readable summary
- `reports/figures/phase4/` — 8 figures (volume-macro correctness,
  accuracy/probability vs position, confidence vs burden per disease,
  lesion strata boxplot, 4 representative volume profiles selected by
  documented criterion [per-disease lowest/highest per-volume Spearman],
  Random-1 distributions)

## 4. Tests

`tests/test_phase4.py` — **11/11 PASS**: checkpoint md5, frozen/eval mode,
512-D path equivalence (head == single-row forward), probability validity,
burden never enters classifier, cohort 104 with one split each, output
schema/integrity (52,879 rows = embedding depths), Central-1 deterministic,
Random-1 reproducible with fixed seed, Oracle-1 ≥ Random-1 logic.
Full suite: **64 passed, 5 failed** — the 5 remain the documented
historical V1-flaw pins failing by design since Phase 1.5.

## 5. Discipline and limitations

- Splits reported separately throughout; test results are descriptive only
  and were NOT used to design anything (Reward V2 coefficients,
  hyperparameters, thresholds must use train+val only — documented here as
  binding).
- Slice-level metrics are descriptive; slices within a volume are
  correlated. Primary summaries are volume-macro; CIs bootstrapped by
  volume (seed 42).
- Fixed seeds: analysis seed 42; Random-1 1000 reps.
- The analysis uses embeddings from the frozen encoder + frozen head — the
  exact historical inference path. The 148 missing npz volumes do not
  affect Phase 4 (all 104 labeled embeddings verified present).

## 6. Verdict

**Phase 4: PASS.** Headline finding: single-scan informativeness is real
but strongly position- and lesion-dependent for AMD, while DME is separable
almost everywhere — classification accuracy alone is insufficient evidence
of adaptive navigation quality, which is exactly why the thesis evaluates
inspection efficiency, lesion coverage, navigation, selection, and
stopping behavior.
