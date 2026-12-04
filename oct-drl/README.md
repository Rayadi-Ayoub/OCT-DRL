# oct-drl — Deep Reinforcement Learning for Adaptive OCT Scan Analysis

> **STATUS: ORIGINAL SOURCE RECOVERED & VERIFIED (2026-10-19 — see
> `reports/RECOVERY_VERIFICATION.md`). Phase 1.5/2 corrections and Phase 3
> tooling retained on top of the original V1 code. Processed data still
> 44/192 — final experiments remain BLOCKED until the full dataset is
> recovered.** See `reports/TRANSFER_STATUS.md`.

A DRL framework for adaptive selection of clinically informative B-scans in 3D
retinal OCT volumes (AMD vs DME). The agent learns **where to look → what to
select → when to stop** while examining less of the volume.

Dataset: Huang et al. 2026, 224 volumes (122 AMD / 102 DME), 512 B-scans each.
DOI: 10.6084/m9.figshare.30582035

## Pipeline (matches the project specification)

| Phase | Step | Command |
|---|---|---|
| 0 | download archive (~19.7 GB) | `curl -L -C - -o data/raw/AMD_DME_3D_Dataset.7z https://ndownloader.figshare.com/files/59443823` |
| 1 | stream-extract → compact npz | `python -m src.preprocessing.extract_dataset --archive data/raw/AMD_DME_3D_Dataset.7z --out data/processed --delete-archive` |
| 2 | eye-grouped splits | `python -m src.preprocessing.make_splits --data data/processed --out data/splits` |
| 4-5 | train ResNet18 volume classifier | `python -m src.training.train_classifier --device cuda` |
| 7 | extract frozen embeddings | `python -m src.training.train_classifier --extract-only` |
| 10-13 | train DRL agent | `python -m src.training.train_rl --device cuda` |

## Layout

```
data/{raw,processed,embeddings,splits}   src/{datasets,preprocessing,models,
env,agents,training,evaluation}          configs/ checkpoints/ results/
```

## Notes

- B-scan order is sacred: volumes are stored as (512, H, W), never shuffled
  into a flat image folder.
- Splits are grouped by eye_id (parsed from filenames) to prevent leakage.
- Pretrained ResNet18 gets its conv1 averaged to a single channel for OCT.
- Rewards use lesion masks ONLY during training; observations never see them.
- Small disk? extract_dataset processes one volume at a time and deletes
  temp files; ~6 GB of npz replaces the ~60+ GB raw extraction.
