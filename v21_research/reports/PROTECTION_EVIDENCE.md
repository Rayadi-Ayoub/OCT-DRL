# Protection Evidence — Pre-Work Baseline (2026-10-26)

Recorded before any V2.1 work. Post-work evidence must match.

## Environment
- Machine user: `you`; working root: `C:\Users\you\Desktop\Drlkimi`
- Frozen repo: `workspace\workspace\oct-drl` — HEAD `c7527318af37c6a2b029e8989b71a6a2c4e03807`, branch `v2/final-snapshot`
- Untracked paths present (pre-existing, 9): data/embeddings_v2/, data/raw_current_figshare_release/, reports/DATASET_DOWNLOAD_MANIFEST.md, requirements-lock.txt, results/5d_adaptivity/, results/archive_entries_2026-10-19.txt, results/final_test/, results/metadata_recovered_original_backup.csv, runs/
- Zero tracked modifications.

## Key hashes
- `checkpoints/v2/classifier.pt` MD5 = `9fd5392341f14204cb4a7b10e7047af9`
- R12 agents SHA-256:
  - seed0 `38af8d8affa390d5883dd8a9d70ee2fc2f7dbd4078320219f65d2447f1d7d10d`
  - seed1 `c6253eb3a7c6f51115c241ccfb7789107bbfdb3eef6ded095c66a2608328d85e`
  - seed2 `e49c187b5c4aa60113f45ab212e3079559c10872aa8c368723263483c53b1a56`

## Protected locations (read-only for all V2.1 work)
- `workspace\workspace\oct-drl` (entire tree incl. .git)
- `neh_external_validation` (entire tree)
- `v21_planning` (entire tree)

## V2.1 workspace
- `v21_research\` — independent git repo (`main`, init commit `140c50c`),
  not a worktree of the frozen repo; no shared .git metadata.

## Post-work verification procedure
1. `git -C workspace/workspace/oct-drl rev-parse HEAD` == c7527318...
2. `git -C workspace/workspace/oct-drl status --porcelain` == the same 9 untracked paths, no modifications.
3. Re-hash the four checkpoints above; must match.
4. `neh_external_validation` and `v21_planning` file counts/hashes spot-checked unchanged.
