# V2 — Single-Scan Saturation Analysis on the Clean Pipeline (amendment 8)

> Clean-split rerun of V1 Phase 4 (`reports/04_single_scan_informativeness.md`).
> Probe: `checkpoints/v2/classifier.pt`, md5-verified
> `9fd5392341f14204cb4a7b10e7047af9` (val acc 0.667 / AUC 0.933 at selection),
> frozen, eval mode, gradients disabled — same historical inference path
> (`head(z_slice)` ≡ one-row forward, inherited from the verified V1 path).
> Embeddings: `data/embeddings_v2/`. Lesion burden is post-hoc ground truth
> only; it never enters the classifier.

## 0. Cohort and discipline

- **TRAIN+VAL labeled volumes only: 83** (65 train: 38 AMD / 27 DME;
  18 val: 11 AMD / 7 DME). 42,127 B-scan slices; 512 per volume except
  DME0101 (350) and DME1501 (305), handled per-volume.
- **The 21 test volumes are SEALED.** `data/splits/v2/test.csv` was never
  opened, not even for name listing — the cohort was built from
  train.csv + val.csv only, and every number below is train+val.
- Unlabeled train/val volumes (77) are excluded; the analysis set is exactly
  the 83 labeled volumes with embeddings (verified set-equal).
- Seeds: analysis/bootstrap 42 (10k bootstrap by volume); Random-1 1000 reps,
  seed 42. Uniform-K is deterministic (no seed).
- Script: `experiments/v2_patient_clean/analysis/a8_saturation.py`; artifacts:
  `results/v2_patient_clean/saturation/`.

## 1. Headline: the clean V2 task does NOT saturate

| rule | V1 (leaky split) | **V2 train (n=65)** | **V2 val (n=18)** |
|---|---|---|---|
| Central-1 (memoryless, idx N//2) | 0.938 / 0.944 / **1.000** (tr/val/test) | **0.769** | **0.611** |
| Random-1 (1000 reps, seed 42) | 0.706 / 0.583 / 0.731 | 0.740 ± 0.047 [0.65, 0.83] | 0.641 ± 0.093 [0.44, 0.83] |
| Oracle-1 (post-hoc, not deployable) | 1.000 | 1.000 | 1.000 |
| Full-volume dense pool (all slices) | ≈0.97–1.00 | **0.800** | **0.667** |
| Uniform-2 / Uniform-5 / Uniform-10 | — | 0.800 / 0.815 / 0.831 | 0.722 / 0.667 / 0.667 |
| Slice-level acc | 0.705 / 0.583 | 0.741 | 0.637 |
| Volume-macro frac correct (95% CI) | 0.708 [0.64, 0.78] / 0.583 [0.43, 0.73] | 0.739 [0.69, 0.79] | 0.637 [0.52, 0.75] |

The V1 headline (Central-1 = 0.938+, test 1.000) was an artifact of the leaky
split. On the clean split the honest Central-1 number is **0.769 train /
0.611 val (pooled 0.735, 61/83)** — and even pooling **all 512 slices** only
reaches 0.800/0.667. Multi-scan evidence is no longer "unnecessary because
one scan suffices"; the probe itself is now the bottleneck (see §3).

## 2. Per-disease: the V1 asymmetry has FLIPPED

V1: DME separable almost everywhere (0.969–0.997), AMD position-dependent.
V2 (clean): **AMD is the easy class; DME is the hard one.**

| rule | AMD (n=49) | DME (n=34) |
|---|---|---|
| Central-1 (= Uniform-1) | **1.000** (train 38/38, val 11/11) | **0.353** (train 12/27, val **0/7**) |
| Uniform-2 / -5 / -10 | 0.959 / 1.000 / 1.000 | 0.529 / 0.471 / 0.500 |
| Full-volume dense pool | **1.000** | **0.441** |
| Slice acc (train / val) | 0.791 / 0.759 | 0.667 / **0.445** (below chance) |

### Accuracy by position (deciles of normalized position, slice-level)

| decile | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
|---|---|---|---|---|---|---|---|---|---|---|
| AMD | 0.67 | 0.67 | 0.72 | 0.91 | **1.00** | 0.99 | 0.93 | 0.80 | 0.67 | 0.50 |
| DME | **0.81** | 0.73 | 0.64 | 0.60 | 0.47 | **0.42** | 0.52 | 0.63 | 0.68 | 0.70 |

AMD keeps the V1 shape (peripheral ≈ 0.5–0.67, center ≈ 1.0). DME is
**inverted**: best at the periphery (0.81), worst at the center (0.42–0.47).

### Central vs peripheral slices (central = pos∈[0.4,0.6); peripheral = outer 10% each side)

| disease | zone | n slices | accuracy | mean p_true | mean max-prob |
|---|---|---|---|---|---|
| AMD | central | 4,998 | **0.994** | 0.991 | 0.994 |
| AMD | peripheral | 5,096 | 0.588 | 0.614 | 0.841 |
| DME | central | 3,395 | **0.446** | 0.420 | 0.897 |
| DME | peripheral | 3,460 | 0.754 | 0.678 | 0.848 |

### Lesion strata (burden = post-hoc ground truth)

| disease | stratum | n slices | accuracy | mean p_true | median p_true |
|---|---|---|---|---|---|
| AMD | zero-burden | 18,415 | 0.710 | 0.724 | 0.955 |
| AMD | lesion+ | 6,673 | **0.987** | 0.987 | 1.000 |
| DME | zero-burden | 11,158 | 0.684 | 0.629 | 0.830 |
| DME | lesion+ | 5,881 | **0.500** | 0.467 | 0.500 |

Spearman(lesion burden, p_true): **AMD ρ = 0.635** (p≈0, n=25,088) —
qualitatively as in V1 (0.685). **DME ρ = −0.194** (p≈0, n=17,039) — V1 was
**+0.704**. Positive-burden terciles make the DME inversion dose-dependent:
DME accuracy 0.610 (low) → 0.439 (mid) → 0.451 (high burden); AMD 0.969 →
0.994 → 1.000 (`burden_bins.csv`).

## 3. Confidence and calibration

- True-class probability across volumes: train mean-of-means 0.724,
  mean-of-max 0.979, mean-of-min 0.081; val 0.629 / 0.978 / 0.061. Every
  volume still contains at least one high-confidence correct slice
  (Oracle-1 = 1.000) — the information exists; argmax on a single slice just
  doesn't reliably find it for DME.
- **The probe is overconfident where it is wrong**: DME central slices are
  0.446 accurate yet mean max-prob is 0.897; DME lesion+ slices are 0.500
  accurate with mean max-prob ≈ 0.87–0.90. This is exactly the signature of
  the honest clean-split probe (val acc 0.667 despite AUC 0.933): ranking is
  decent, but the AMD/DME decision boundary is misplaced for DME — DME
  volumes are systematically classified as AMD at the very (central,
  fluid-bearing) slices V1 found most diagnostic.

## 4. Answers to the saturation questions

**Does the clean V2 task still saturate — is multi-scan evidence unnecessary?**
No, not as a whole. Pooled, every memoryless rule leaves 20–39% error and
even the dense 512-slice pool leaves 20–33%. **Per class the answer splits**:
for AMD, a single central slice saturates (Central-1 = 1.000) — multi-scan
evidence genuinely is unnecessary; for DME, *nothing* saturates — uniform-K
is flat (0.35→0.53) and full-volume pooling (0.441) does not beat a coin
flip, so collecting more scans cannot rescue DME under this probe.

**How does the weaker clean probe change the "task too easy" picture?**
It eliminates it at the task level: V1's "Central-1 = 1.000 on test, so
accuracy can't evidence navigation" becomes "Central-1 = 0.611 on val, and
even the dense upper bound is 0.667". Classification accuracy is again a
meaningful (though still insufficient) signal for an adaptive policy.
**Caveat:** the residual difficulty is concentrated in DME and is
*probe-limited, not navigation-limited* — an agent that navigates perfectly
still scores ≈0.44–0.53 on DME. Efficiency/coverage-adjusted evaluation
(per the normative reward spec) remains the right frame; accuracy gaps
between policies should be interpreted per class.

**Lesion-coverage reward remains meaningful:** for AMD, burden→confidence
coupling is intact (ρ = 0.635; lesion+ 0.987 vs zero-burden 0.710), so
incremental lesion coverage still tracks diagnostic evidence where the probe
works.

## 5. Limitations (small-n, honest)

- **val n = 18 (11 AMD / 7 DME)** — val Central-1 0.611 = 11/18; val DME
  Central-1 0/7 has a huge CI (0/7 is compatible with true acc up to ≈0.41);
  val DME slice acc 0.445 is over 7 volumes. All val numbers are descriptive.
- Slice-level metrics are descriptive; slices within a volume are correlated
  (primary summaries are volume-macro, bootstrapped by volume, seed 42).
- The DME periphery>center inversion may encode acquisition/case-mix cues
  rather than anatomy; with eye-level-clean (not strictly patient-clean)
  splitting we report it without claiming mechanism.
- Single fixed probe checkpoint; results are properties of
  *this* probe + embeddings, not of the disease.

## 6. Outputs

- `results/v2_patient_clean/saturation/slice_predictions.csv` — 42,127 rows
- `volume_summary.csv` (83), `position_deciles.csv`, `lesion_strata.csv`,
  `burden_bins.csv`, `central_vs_peripheral.csv`, `baselines.csv`
  (Random-1/Central-1/Oracle-1), `uniform_k.csv`, `full_volume.csv`,
  `full_volume_per_volume.csv`, `spearman_burden_confidence.csv`,
  `saturation_summary.json` (machine-readable, all numbers above)

## 7. Verification

- Checkpoint md5 asserted at load (`9fd53923…af9`); cohort asserted set-equal
  to the 83 labeled train/val embedding volumes; label↔disease mapping
  asserted per volume; test.csv never opened.
- Slice CSV schema/row count (42,127 = sum of embedding depths; depths ⊆
  {305, 350, 512}); probabilities valid (rows sum to 1, ∈[0,1]).
- Uniform-1 ≡ Central-1 by construction, asserted equal per split.
- Random-1 rerun with seed 42 reproduces `baselines.csv` exactly.
- All checks printed `ALL VERIFICATION CHECKS PASS`.
