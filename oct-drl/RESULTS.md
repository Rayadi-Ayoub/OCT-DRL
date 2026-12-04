# OCT-DRL Pipeline — Results (2026-10-12)

CPU-only run (2 cores, torch 2.14.1+cpu). Full pipeline executed end-to-end.

## Phase 0 — reproducibility audit (2026-10-13)
- V1 results commit: `71f4c94` · ablation-3 commit: `9882e60`
- V1 checkpoint backups: `backups/v1_checkpoints/` (classifier.pt md5 76b468f6c769,
  agent.pt md5 ed2acbd4a4f6) · embeddings backup: `backups/embeddings/labeled_104/`
- Split md5: train 10c7ed26ea34 · val a851e8165f72 · test 90f79a49bfde
- Experiment dirs: `results/v1_original/` (V1 logs), `results/v3_classifier_ablation/`
  (evidence-noise ablation). New experiments get their own vN_* dir; V1 artifacts
  are never overwritten in place.

## Scientific framing (fixed)
Primary contribution: the DRL agent — navigation, clinically informative
B-scan selection, lesion coverage, scan reduction, stopping. AMD-vs-DME
classification is a downstream probe of retained diagnostic information,
never the main contribution.

## Data
- Source: figshare AMD/DME 3D OCT Dataset (192 volumes, 7z solid archive, 19.65 GB)
- **Discrepancy note (for thesis):** the publication reports 224 volumes, while
  the downloaded dataset release used in our experiments contained 192
  extractable volumes (104 labeled + 88 unlabeled). Figshare lists only v1
  of the archive; checksum-verified download.
- Extracted: 192 `.npz` (uint8 512×224×224 B-scans, lesion masks 512×128×128 for labeled), 3.9 GB
  - 104 labeled (62 AMD / 42 DME), 88 unlabeled (44/44)
  - Extraction rate after chunked-7z fix: ~18 s/volume (was ~99 s serial)
- Splits: grouped by patient-eye (`case_id_eye_id`, seed 42)
  - train 124 / val 29 / test 39 (labeled subset: 65 / 18 / 21)
  - re-verified 2026-10-13: zero patient-eye overlap across splits
    (train∩val=0, train∩test=0, val∩test=0)

## Stage 1 — Volume classifier (ResNet18 encoder + MLP head)
Config: mean-pool of B-scan embeddings, last 2 encoder blocks fine-tuned,
64-slice uniform subsample, 5 epochs, Adam 1e-4, batch 2 volumes.

| split | acc | AUC |
|-------|-----|-----|
| val (n=29)  | 0.966 | 1.000 |
| test (n=39) | **1.000** | **1.000** |

## Stage 2 — Embeddings
ResNet18 frozen (best-val checkpoint), all slices, 512-d per B-scan.
104 labeled volumes × 512 slices (65 train + 18 val + 21 test).

## Stage 3 — DRL navigation agent (Dueling Double DQN)
State 1042-d (z_t | g_t | pos | budget | 16-bin visit hist), 8 actions
(±1/±8/±32 moves, SELECT, STOP), reward = clinical logprob gain + lesion
novelty − step/revisit costs + terminal correctness×efficiency.
5000 episodes, max 64 steps, Double+Dueling, replay 50k, target sync 500.
Converged: reward 0.82, ~0.6 slices selected/episode, 21 min CPU.

### Evaluation (greedy policy, 3 random restarts/volume)

| split | dense (all 512) | random | **agent** |
|-------|----------------|--------|-----------|
| train (65) | 0.954 | 0.569 | **0.985 @ 0.6 slices** |
| val   (18) | 0.944 | 0.463 | **0.889 @ 0.6 slices** |
| test  (21) | 1.000 | 0.619 | **0.952 @ 0.5 slices** |

## Key finding
A single B-scan embedding classifies AMD vs DME nearly as well as the full
volume (test: 95.2% @ 0.5 slices vs 100% @ 512). The agent converges to a
minimal-scan policy because (a) the frozen classifier is very strong and
(b) the efficiency term in the terminal reward rewards stopping early.
Lesion-coverage reward is numerically negligible (burden ≤ 0.009 × w=2.0).

## Follow-up experiments (not yet run)
1. Normalize lesion burden ×100 (make coverage reward competitive)
2. Terminal bonus gate: require ≥ k selected slices
3. Weaker/noisier classifier (e.g. logistic regression on embeddings) to
   force information aggregation
4. Per-class breakdown + confusion matrices for the thesis

---

## Ablation 3 (2026-10-13): force real adaptive scanning

### Why: the strong readout collapses the task
With the frozen ResNet18 head, one B-scan classifies the volume (test 95.2%
@ 0.5 slices vs dense 100% @ 512). The agent's minimal-scan policy is
*optimal* under that reward, so it demonstrates no adaptive behavior. Goal:
make per-slice evidence weak so accuracy only grows by aggregating slices.

### Negative result A: weak linear probes cannot do it
PCA + logistic-regression probes on the embeddings, sweeping n_comp 4..64
and train-shot budgets 1..8 slices/volume: single-slice val accuracy never
drops below 0.78 (typical 0.84-0.90). Even a 2-component PCA probe trained
on ONE slice per volume gets k=1 val acc 0.889. The embeddings are too
separable for any linear readout to be weak.
(script: scripts/train_weak_classifier.py, report: results/weak_classifier.json)

### Negative result B: the disease signal is ONE linear axis
Iteratively peel the top between-class direction (deflated LDA, 2-class
scatter is rank-1 per step): after removing a single direction, val accuracy
collapses to majority class (0.667) at EVERY pooling depth k (1..512).
The residual subspace carries zero AMD/DME signal. There is no "weak but
learnable" middle ground via linear deflation — the signal is a single axis.

### Chosen mechanism: calibrated evidence noise
Instead of weakening the readout, model uncertainty in the *evidence
channel*: the probe sees g + (σ/√k)·ε with ε~N(0,I), i.e. each selected
slice contributes its embedding plus iid measurement noise, and the mean of
k noisy observations averages down as σ/√k. Statistically principled
(mean-of-k-iid-noise), one env flag (`--evidence-noise σ`), backward
compatible (σ=0 → original env exactly).

Val-set calibration (5000-episode classifier probe, strong head):

| σ | k=1 | k=2 | k=4 | k=8 | k=16 | k=32 | k=64 |
|---|---|---|---|---|---|---|---|
| 0.5 | .587 | .690 | .746 | .841 | .889 | .929 | .944 |
| **1.0** | **.698** | **.698** | **.794** | **.833** | **.897** | **.929** | **.944** |
| 2.0 | .667 | .722 | .762 | .857 | .921 | .944 | .944 |

σ=1.0 chosen: k=1 ≈ 0.70 (weak), monotone aggregation, noise-limited
ceiling ≈ 0.94 (clean dense stays 1.0 = upper bound).

### RL under evidence noise (σ=1.0)
5000 episodes, same DQN config as the clean run, `--evidence-noise 1.0`,
checkpoint checkpoints/agent_noisy.pt. Converged reward ≈ 0.62 (vs 0.82
clean — noisier reward, expected).

### Evaluation (greedy policy, 3 restarts/volume, noisy probe at eval too)

| split | dense (clean 512) | random | **agent (σ=1.0)** |
|---|---|---|---|
| train (65) | 0.954 | 0.600 @ 0.8 | **0.882 @ 0.9 slices** |
| val   (18) | 0.944 | 0.537 @ 0.8 | **0.907 @ 0.9 slices** |
| test  (21) | 1.000 | 0.651 @ 0.7 | **0.810 @ 0.9 slices** |

Noise-limited ceiling (random k=32): ≈0.93. Random k=1: ≈0.70.

### Interpretation — the adaptivity moved, it didn't disappear
Readout noise alone did NOT force multi-slice aggregation: the agent still
selects ~1 slice. But the mechanism changed:

1. **Adaptive selection beats aggregation.** At the same slice budget
   (~0.8-0.9), the agent beats random selection by +16..+37 points
   (test 0.81 vs 0.65; val 0.91 vs 0.54). One *well-chosen* B-scan
   recovers most of the noisy-readout ceiling (~0.93).
2. **Active search.** The agent takes ~13-17 steps before committing vs
   ~6 for random — it scans, compares, then selects.
3. **Salience seeking.** Selected slices sit at a median burden percentile
   of 0.78 across the val set (heavy-tailed burden: mean chosen/max ratio
   0.14). The agent drifts toward lesion-heavy B-scans.

Caveat: the agent's *observations* (z_t in the state) remain clean, so it
can afford to commit to a single high-signal slice. Forcing true
multi-slice aggregation requires sensor-level noise on the observations
themselves, or a minimum-k terminal gate (ablations 2/3b).

Scripts: `--evidence-noise` flag on train_rl / eval_agent; env probe path
is `OCTNavigationEnv.probe_feats()`.

## Bugs found & fixed during the run
- 7z solid archive serial extraction O(n²) → chunked extraction (16 vols/7z call)
- extractor skip-path metadata loss → rebuilt metadata.csv from npz burden>0
- split key `eye_id` collided across cases → patient-eye key
- `encode_volume` no_grad blocked encoder fine-tuning → grad flag
- BN train/eval mismatch (train-mode batch stats vs eval running stats) →
  encoder permanently eval-mode during training; grads still flow
- CUDA torch wheels broke after nvidia pip cleanup → torch+torchvision CPU wheels
- env: `VolumeClassifier` 1-D logits vs `argmax(1)` → dim-agnostic calls
- env: hardcoded 512 slices; volumes vary (350 observed) → per-episode n
- env: split CSV lacked `label` column → added in make_splits
