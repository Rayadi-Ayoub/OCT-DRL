# Phase 6 Part F — Input Robustness of the Frozen Policy

**Status: FROZEN — validation-only evaluation. The final TEST remains closed
and untouched.**

This document records an input-robustness evaluation of the frozen DRL
scan-selection system. It changes no artifact, no methodology, and no source
code. All numbers below are taken verbatim from
`results/system_evaluation/robustness_summary.json` and
`results/system_evaluation/robustness_results.csv`.

## 1. Objective

The question asked here is narrow: does the frozen DRL policy change
drastically when its input B-scans are subjected to small,
anatomy-preserving image perturbations (mild noise, intensity shift,
contrast rescale)? Robustness is treated as an **additional evaluation
dimension** of the already-frozen system; the project's scientific objective
— efficient, diagnosis-preserving OCT scan selection — is unchanged, and
nothing in this document reopens or revises any frozen result.

## 2. Encoder reproduction check (prerequisite)

Before any perturbation could be applied at the image level, the stored
B-scan embeddings had to be reproducible from pixels. The check (volume
AMD0803, `encode_volume`, batch size 64, eval mode, CPU) compared two
candidate encoders against the stored embeddings:

| Candidate encoder | Max abs diff | Reproduces stored embeddings (threshold 1e-3) |
|---|---|---|
| Naive ImageNet-pretrained (IMAGENET1K_V1) | 15.794933319091797 | **No** |
| Fine-tuned encoder inside `checkpoints/classifier.pt` (key `encoder`) | 1.33514404296875e-05 | **Yes** |

The stored embeddings are therefore the output of the **fine-tuned**
classifier encoder, not of the off-the-shelf pretrained network. All
robustness conditions below used the verified checkpoint encoder.
Preprocessing is `uint8 → float32 / 255.0 → (N,1,224,224)` with **no
ImageNet normalization** (`src/datasets/oct_dataset.py`).

## 3. Protocol

- **Cohort:** the 18-volume validation cohort only (12 AMD, 6 DME; volume
  IDs as recorded in the summary artifact). The final TEST split was not
  touched.
- **Perturbations** (applied to uint8 images, clipped to [0,255], rounded):
  - `gaussian_noise` with σ = 2 and σ = 5 on the 0–255 scale;
  - `intensity_shift` of +10 and −10;
  - `contrast_scale` ×1.10 and ×0.90 around the per-image mean.
- **Perturbation RNG:** one fresh `np.random.default_rng(2026)` per
  perturbation condition; volumes consumed in fixed cohort order; only the
  `gaussian_noise` conditions draw randomness.
- **Conditions run:** `clean` (re-encoded from pixels), `stored` (original
  stored embeddings, reference row set), and the six perturbations above.
- **Evaluation:** frozen §14A controlled schedule — start fractions
  0.25 / 0.50 / 0.75 with controlled reset seeds 4501 / 4502 / 4503; greedy
  CPU inference; the three frozen C4 models (C4-S1, C4-S2, C4-S3; training
  seeds 1/2/3, equals). 18 volumes × 3 models × 3 restarts = **162
  trajectories per condition** (1296 rows total in the CSV).
- **Lesion coverage** uses the lesion burden from the **stored** embeddings
  (post-hoc truth), identical across conditions by construction.
- **Comparison reference:** all vs-clean comparisons use the *re-encoded*
  clean condition, so encoding noise is separated from perturbation effects;
  `stored` serves as the sanity reference.
- Classifier MD5 `76b468f6c7690f2669bb39de64f77fcd`; reward configuration
  v2 (w_lesion 2.0, step_cost 0.02, revisit_pen 0.05), max_steps 64.
- Runtime: 839.3 s on CPU (torch 2.14.1+cpu, 8 threads; no CUDA device).

## 4. Results per condition (mean over the three C4 models)

| Condition | Accuracy | AUC | Lesion coverage | Unique visited | Selected | Truncation | Divergence vs clean | Jaccard vs clean | Action-seq equal vs clean | Mean abs confidence shift |
|---|---|---|---|---|---|---|---|---|---|---|
| clean (reference) | 0.9630 | 1.0 | 0.0079 | 3.81 | 1.04 | 0.0679 | — | — | — | — |
| stored | 0.9630 | 1.0 | 0.0079 | 3.81 | 1.04 | 0.0679 | 0.0000 | 1.0000 | 1.0000 | 1.4e-08 |
| gaussian_noise:2 | 0.9630 | 1.0 | 0.0081 | 3.85 | 1.05 | 0.0617 | 0.1235 | 0.9588 | 0.8765 | 0.0010 |
| gaussian_noise:5 | 0.9630 | 1.0 | 0.0076 | 3.66 | 1.04 | 0.0864 | 0.2593 | 0.8292 | 0.7407 | 0.0066 |
| intensity_shift:+10 | 0.9815 | 1.0 | 0.0080 | 4.14 | 1.05 | 0.0679 | 0.1235 | 0.9475 | 0.8765 | 0.0034 |
| intensity_shift:-10 | 0.9630 | 1.0 | 0.0079 | 4.02 | 1.05 | 0.0679 | 0.0617 | 0.9877 | 0.9383 | 0.0001 |
| contrast_scale:1.10 | 0.9630 | 1.0 | 0.0077 | 3.62 | 1.06 | 0.0741 | 0.1914 | 0.9043 | 0.8086 | 0.0048 |
| contrast_scale:0.90 | 0.9444 | 1.0 | 0.0079 | 4.13 | 1.03 | 0.0741 | 0.1975 | 0.8765 | 0.8025 | 0.0044 |

The `stored` row reproduces `clean` exactly — every metric identical and
divergence 0.0, Jaccard 1.0, action-sequence equality 1.0. This is the
expected sanity outcome and validates the re-encoding path end to end.

## 5. Per-model breakdown

Clean condition (per-model diagnostic metrics; AUC by sklearn
`roc_auc_score` on 18 evaluable volumes):

| Model | Accuracy (clean) | AUC (clean) | Accuracy (gaussian_noise:5) | AUC (gaussian_noise:5) |
|---|---|---|---|---|
| C4-S1 | 0.9444 | 1.0 | 0.9444 | 1.0 |
| C4-S2 | 1.0000 | 1.0 | 1.0000 | 1.0 |
| C4-S3 | 0.9444 | 1.0 | 0.9444 | 1.0 |

Per-model diagnostic output is unchanged between clean and the strongest
tested perturbation (σ = 5 noise).

## 6. Interpretation

- **Diagnostic output is stable.** Accuracy is 0.9630–0.9815 across all six
  perturbation conditions (worst case 0.9444 under contrast ×0.90), and AUC
  is 1.0 in every condition.
- **Trajectories change measurably, selections mostly do not.** Trajectory
  divergence vs clean ranges from 0.0617 (intensity −10) to 0.2593
  (σ = 5 noise) — i.e., up to roughly 26% of trajectories follow a different
  action path under the strongest perturbation — yet the selected-scan sets
  remain largely the same (mean Jaccard 0.829–0.988), and exact
  action-sequence equality remains high (0.741–0.938).
- **Confidence shifts are tiny.** Mean absolute confidence shift vs clean is
  at most 0.0066 (σ = 5 noise) across conditions.
- **No claim beyond these numbers is made.** These results do NOT establish
  clinical robustness or safety: the perturbations are mild and entirely
  synthetic, and the cohort is 18 validation volumes.

## 7. Limitations

- **Single host**, CPU-only execution; no hardware diversity was tested.
- **Mild synthetic perturbations only.** Anatomy-destroying transforms were
  excluded by design; robustness to strong corruption, acquisition artifacts,
  or domain shift is untested.
- **Small cohort** (18 validation volumes); one volume is ≈ 5.6 accuracy
  points, so the observed accuracy range (0.9444–0.9815) corresponds to
  single-volume differences.
- **Encoding noise is separated, not assumed away:** the `clean` re-encoded
  condition matches `stored` exactly (divergence 0.0, Jaccard 1.0,
  action-sequence equality 1.0), validating the re-encoding path; all
  vs-clean comparisons are measured against the re-encoded clean run so
  that residual encoding effects cannot masquerade as perturbation effects.

## 8. Binding notes

- **The final TEST is closed and untouched.** This evaluation used the
  validation cohort only.
- **§14A adaptivity remains negative** and is not claimed here or anywhere
  else.
- **No diagnostic-superiority claim is made** — the accuracy ceiling
  cautions of the frozen TEST report apply equally here.
- The three C4 seeds are reported as **equals**; no seed was selected or
  dropped.
