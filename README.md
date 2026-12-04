# OCT-DRL — Deep Reinforcement Learning for Adaptive OCT Scan Analysis

Master's thesis project (Ayoub RAYADI, Faculté des Sciences et Techniques de Sidi Bouzid, A.Y. 2025–2026).

A **Dueling Double DQN** agent moves along the B-scans of a retinal OCT volume, **selects** a few B-scans as evidence, **decides on its own when to stop**, and returns a diagnosis (**AMD vs DME**) from the selected evidence only. **OCT-DRL Studio** is a desktop application (PySide6) and REST API (FastAPI) that runs the frozen agent, replays every decision step by step and exports the result.

> **Research prototype — not for clinical diagnostic use.**

---

## Repository layout

```
OCT-DRL/
├── oct-drl/                    # research repo V1 → V2 + OCT-DRL Studio
│   ├── src/                    # preprocessing, encoder/probe, env V1/V2, DQN agent, training, evaluation
│   ├── experiments/v2_patient_clean/   # V2 patient-clean rebuild (split, probe, RL, baselines, final test)
│   ├── app/                    # OCT-DRL Studio (core, api, ui) — see app/ARCHITECTURE.md
│   ├── tests/app/              # Studio test-suite (core, API, UI offscreen, V2.1 worker)
│   ├── data/splits/            # V1 and V2 split CSVs (names/labels only) + TEST_ACCESS_LOG.md
│   └── results/v2_final/       # V2 one-time final TEST results
├── v21_research/               # V2.1 research: protocol, CV campaign M0–M4, evaluation
├── v21_finalization/           # V2.1 finalization (final model used in the thesis and in Studio)
│   ├── src/                    # env V2.1 (fractional actions), masked DQN, fold probes, evaluator
│   ├── scripts/                # train_campaign, train_final, evaluate, NEH embedding + evaluation
│   ├── configs/                # M0–M4 sealed configurations (final = M1_fractional)
│   ├── data/                   # 5-fold grouped CV assignment + audit, probe manifests
│   ├── results/                # final-model manifests/logs, NEH development-aware evaluation
│   └── tests/                  # 78 unit tests (actions, masking, reward, state, eval, isolation)
└── docs/                       # PIPELINE.md, VERSIONS.md, DATASETS.md
```

The two research trees each ship a top-level `src` package, so they are run **separately** (and Studio calls the V2.1 tree through a subprocess worker, `app/core/v21_worker.py`).

## Pipeline in one picture

```
OCT archive (.7z, TIFF volumes + masks)
  → preprocessing      per-volume robust 1–99 % normalisation, 224×224 uint8, masks 128×128, lesion burden per B-scan
  → patient/eye-grouped splits (no eye in two splits)
  → ResNet18 encoder + MLP probe (supervised, then FROZEN)   → embeddings z_i ∈ R^512 per B-scan (cached once)
  → Gymnasium env: state 1042-d [z_t | mean of selected | position | budget | visit histogram]
                   actions: 6 moves (±1/16, ±1/64 of depth, ±1) + SELECT + STOP
                   reward: evidence + lesion shaping (training only) + terminal decision − costs
  → Dueling Double DQN (replay 50k, batch 64, Adam 1e-4, target sync 500, γ 0.99, 5000 episodes, seeds 0/1/2)
  → evaluation: volume = statistical unit, 3 restarts per volume, matched Random-K / Central-1 / dense baselines
  → frozen artefacts (SHA-256 / MD5 pinned) → OCT-DRL Studio (inference only)
```

Details: [`docs/PIPELINE.md`](docs/PIPELINE.md) · version history: [`docs/VERSIONS.md`](docs/VERSIONS.md) · data sources: [`docs/DATASETS.md`](docs/DATASETS.md).

## Installation

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Running

```bash
# V2.1 tests (research core)
cd v21_finalization && python -m pytest -q

# Studio tests (UI offscreen)
cd oct-drl && QT_QPA_PLATFORM=offscreen python -m pytest -q tests

# Studio: desktop app, API only, or both
cd oct-drl
python -m app.launcher             # desktop UI
python -m app.launcher --api       # REST API on http://127.0.0.1:8765
python -m app.launcher --api-also  # UI + API
```

Data, embeddings and checkpoints are **not** stored in Git (see below); the tests that need real checkpoints are skipped or fail with a clear "checkpoint not found" message until the artefacts are placed back.

## Large artefacts (not in Git)

| Artefact | Location expected by the code | Notes |
|---|---|---|
| Processed volumes `*.npz` | `oct-drl/data/processed/` | rebuilt with `src/preprocessing/extract_dataset.py` from the public archive |
| Embeddings `*.emb.pt` | `oct-drl/data/embeddings_v2/`, `v21_finalization/data/embeddings_*` | rebuilt with the extraction scripts |
| Probe / encoder `classifier.pt` | `oct-drl/checkpoints/v2/`, `v21_finalization/data/probes/final/` | MD5 pinned in sidecar JSON |
| Agent checkpoints | `oct-drl/runs/...`, `v21_finalization/results/final_model/seed{0,1,2}/ckpt_best.pt` | SHA-256 pinned in manifests |

They can be attached to a GitHub Release or tracked with Git LFS.

## Main results (as reported in the thesis)

* Held-out test, 32 volumes, 3-seed ensemble: **32/32** correct, **3.9–5.4 %** of each volume visited, 4–5 B-scans kept, 32–36 ms per episode on cached embeddings.
* Same budget: **0.990** accuracy vs **0.783** for random selection; ≈ 3× more lesion per kept B-scan.
* NEH (other device, 98 volumes, no retraining, development-aware): 0.765 (ensemble 0.776, AUC 0.898); AMD recall 0.58.
* The test set is small (95 % CI ≈ ±5–10 points): no superiority claim.

## Data and citation

Primary dataset: W. Huang et al., *Comprehensive 3D optical coherence tomography dataset for AMD and DME*, Scientific Data 13, 224 (2026), doi:10.1038/s41597-025-06497-1, data doi:10.6084/m9.figshare.30582035.
External cohort: NEH dataset of R. Rasti et al., IEEE TMI 37(4), 2018, doi:10.1109/TMI.2017.2780115.
The raw/processed images are **not redistributed** here; download them from the original sources and respect their licences.
