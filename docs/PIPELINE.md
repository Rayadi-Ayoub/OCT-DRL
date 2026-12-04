# Pipeline, step by step

## 1. Data extraction — `oct-drl/src/preprocessing/extract_dataset.py`
Streams the public archive `AMD_DME_3D_Dataset.7z` one chunk of volumes at a time (disk-safe, resumable). For each TIFF volume: robust 1–99 % min-max to uint8, resize every B-scan to 224×224, masks to 128×128, **lesion burden** = fraction of lesion pixels per B-scan. Output: one `.npz` per volume + `metadata.csv`.

## 2. Splits
* V1: `src/preprocessing/make_splits.py` — grouped by case+eye, stratified by disease (seed 42).
* V2: `experiments/v2_patient_clean/make_patient_split.py` — grouped by **patient** (disease prefix + first two digits), stratified by disease × labelled status, seed 20261024; refuses overlaps and overwrites.
* V2.1: `v21_finalization/data/build_cv_folds_v21.py` — 5 grouped folds over the 160 train+val volumes; test is only audited, never assigned.

## 3. Encoder + probe (supervised, then frozen)
`src/models/encoder.py` ResNet18 (ImageNet, 1 channel) → 512-d per B-scan; `src/models/classifier.py` mean-pool → MLP 512→128→2 (AMD/DME). Trained 5 epochs, 64-slice subsample, Adam 1e-4 (`train_v2_classifier.py`; per-fold in `v21_finalization/src/probes/fold_probe.py`). Embeddings are extracted once (`extract_v2_embeddings.py`, `v21_finalization/scripts/extract_neh_final_embeddings.py`).

## 4. Environment (Gymnasium) — `v21_finalization/src/env/oct_navigation_env_v21.py`
* **State** (1042-d): current embedding, mean of selected embeddings, position, budget left, 16-bin visit histogram. Masks, burden and labels never enter the state.
* **Actions** (8): ±1/16, ±1/64 of depth, ±1 B-scan, SELECT, STOP (masked when unavailable).
* **Reward**: evidence gain at each new SELECT (log p(y*|z_i) − log ½), lesion potential shaping (training only), terminal decision quality at STOP, costs (step, revisit, invalid STOP, truncation at T = 64).

## 5. Agent — `v21_finalization/src/agents/masked_dqn_v21.py`
Dueling Double DQN, two FC-256 layers, value + advantage heads, action masking at exploration, greedy choice and Double-DQN target. Replay 50 000, batch 64, target sync 500, ε 1.0→0.05.

## 6. Training and selection
`v21_finalization/scripts/train_campaign.py` (76 runs, M0–M4 × seeds × folds), then `v21_finalization/scripts/train_final.py` (M1, full pool, seeds 0–2, best validation-reward checkpoint).

## 7. Evaluation — `v21_finalization/src/eval_v21.py`, `v21_finalization/scripts/eval_neh_final.py`
Volume = statistical unit, 3 deterministic restarts per volume, restart-mean probabilities → one prediction. Baselines: dense 512, Central-1, Uniform-K, matched Random-K, Attention-MIL (`experiments/v2_patient_clean/attention_mil_v2.py`). Bootstrap CIs, calibration (ECE), lesion coverage.

## 8. OCT-DRL Studio — `oct-drl/app/`
`core/` (schemas, `AppServices` facade, dataset adapters, SHA-256-verified model registry, episode runner, export), `api/server.py` (FastAPI, 12 endpoints), `ui/` (PySide6: dashboard, data, viewer, agent lab, results, about). The final V2.1 agent runs in a separate process (`core/v21_worker.py`) because both research trees use a package named `src`.
