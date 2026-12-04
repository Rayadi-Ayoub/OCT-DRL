# MISSING FROM OLD KIMI SESSION — artifact recovery manifest (2026-10-18)

Audit of the current workspace (`C:\Users\you\Desktop\Drlkimi`) performed
recursively, including hidden directories, archives, and all project roots.
This file lists what must be recovered from the previous Kimi session to
verify the provisional reconstruction and unblock final experiments.

## PRESENT — ORIGINAL artifacts (from the previous session, verified)

| Artifact | Path | Size/count | Date |
|---|---|---|---|
| README (content) | `oct-drl/README.md` | 2 KB (status banner added 10-17) | Oct 11 |
| Results doc | `oct-drl/RESULTS.md` | 8.6 KB | Oct 13 |
| Split files | `oct-drl/data/splits/{train,val,test}.csv` | 124/29/39 rows; md5 match Phase-0 | Oct 12 |
| Phase-1 test suite | `oct-drl/tests/test_env_semantics.py` | 11.2 KB, 18 tests | Oct 14 |
| Labeled embeddings | `oct-drl/data/embeddings/*.emb.pt` | **104 files** (~1 MB each); IDs exactly = 104 labeled split volumes; keys {emb(512,512), burden(512), label, name} | Oct 12 |
| Processed volumes (subset) | `oct-drl/data/processed/*.npz` | **44 of 192** (23 labeled: 12 AMD/11 DME; 21 unlabeled) | Oct 12 |
| Download log | `oct-drl/data/raw/download.log` | 128 KB curl log of the 18.3 GB archive | Oct 12 |
| Project spec (uploaded doc) | `workspace/downloads/…_OCT_DRL_Project_Complete_Specification.md` | 33 KB prose/diagrams, **no source code** | — |

## PRESENT — RECONSTRUCTED (this session; provisional, NOT original)

- `src/env/oct_navigation_env.py`, `src/models/classifier.py` — validated
  only against the surviving Phase-1 test contract (18/18 pre-correction).

## PRESENT — NEW (this session, Phases 1.5/2/3)

- `tests/test_env_semantics_phase1_5.py`, `tests/test_navigation_logging.py`,
  `tests/test_lesion_metadata.py`
- `src/evaluation/{navigation_log,lesion_metadata}.py`,
  `scripts/phase3_mask_audit.py`
- `reports/01_5…02…03…04…TRANSFER_STATUS.md`, `metadata/*.csv`,
  `reports/figures/phase3/*.png`, `results/pilot_*` (PRELIMINARY),
  `requirements.txt`, backups in `workspace/backups/`, new git history
  (`5129515`…`1e97d9a`).

## MISSING — CRITICAL NOW (verify reconstruction / run Phase 4)

1. `checkpoints/classifier.pt` — original frozen V1 classifier (Phase-0 md5
   `76b468f6c769…`). Blocks Phase 4.
2. Original `src/` tree, to verify the provisional reconstruction:
   `src/env/oct_navigation_env.py`, `src/models/classifier.py` (originals),
   `src/models/` Q-network/Dueling network source, `src/agents/` (DQN agent,
   replay buffer), `src/datasets/`, `src/preprocessing/`,
   `src/training/`, `src/evaluation/`.
3. Original `scripts/` incl. `train_rl.py`, `train_classifier.py`,
   `eval_agent.py`, `audit_select_stop.py`, `train_weak_classifier.py`.
4. `reports/01_select_stop_audit.md` + `reports/audit_raw.json` (Phase-1
   originals) and any `reports/00_*` Phase-0 audit report.

## MISSING — CRITICAL BEFORE FINAL TRAINING

5. `checkpoints/agent.pt` (V1 Dueling Double DQN; Phase-0 md5
   `ed2acbd4a4f6…`) and `checkpoints/agent_noisy.pt` (Ablation 3).
6. The remaining **148 processed volumes** (`data/processed/*.npz`, full
   192-volume set).
7. `backups/v1_checkpoints/` and `backups/embeddings/labeled_104/`
   (Phase-0 backup dirs).
8. Original `results/` tree: `results/v1_original/`,
   `results/v3_classifier_ablation/`, `results/weak_classifier.json`,
   training/eval logs, `results/v1*` CSV/JSON metrics.
9. Original `configs/` (if any) and the original `.git` history with commits
   `71f4c94` (V1), `44922ba` (Phase 0), `9882e60` (Ablation 3),
   `8691175` (Phase 1).

## MISSING — USEFUL BUT OPTIONAL

10. Original `metadata.csv` (rebuilt once already; splits cover the need).
11. Any figures/plots/confusion matrices from the original runs.
12. Original virtualenv/pip-freeze from the previous environment.
