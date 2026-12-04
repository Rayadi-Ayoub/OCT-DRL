# TRANSFER STATUS (2026-10-19 — recovery complete, dataset complete)

> **RESOLVED.** The original V1 source, checkpoints, git history, and the
> full 192-volume processed dataset have all been recovered and verified.
> Nothing from the old session remains missing. This file is kept as a
> historical record of the transfer incident; see
> `reports/RECOVERY_VERIFICATION.md` for the verification evidence.

## Final state (supersedes all earlier entries below the line)

- **Source:** original V1 `src/` tree restored from the recovery package and
  md5/behavior-verified (`reports/RECOVERY_VERIFICATION.md`). The
  reconstruction-era code is fully replaced. Current env = original V1 +
  approved Phase 1.5 corrections + Phase 2 logging.
- **Checkpoints:** all 4 (`classifier.pt`, `agent.pt`, `agent_noisy.pt`,
  `weak_classifier.pt`) md5-verified against Phase-0 records. Genuine.
- **Git:** original history preserved on branch `original-history` (bundle
  verified; commits `71f4c94`, `44922ba`, `9882e60`, `8691175` confirmed).
  New history continues on `master`.
- **Data:** complete. 192/192 processed `.npz` volumes in `data/processed/`
  (re-downloaded from figshare, checksum-verified — see
  `reports/DATASET_DOWNLOAD_MANIFEST.md`), 104/104 labeled embeddings in
  `data/embeddings/`, splits intact (124/29/39, zero patient-eye overlap).
- **Phase 3:** re-run on the full dataset — no longer preliminary
  (`reports/03_mask_alignment.md`).
- **Unlabeled ≠ lesion-negative (binding correction, stands).** The 88
  volumes with all-zero masks are UNLABELED cases (no annotation exists),
  NOT confirmed zero-lesion volumes. Only the 104 genuinely annotated
  volumes may serve as lesion ground truth for reward/evaluation.

## Consequences (current)

- Final full-data training/evaluation is technically UNBLOCKED by data or
  artifact availability. Per project governance it still requires the user's
  explicit go-ahead, and Phase 5 (Reward V2) must address the Phase-1 audit
  findings (zero-select STOP shortcut) before any retrain meant to support
  thesis claims.

---

## Historical record: what happened (kept for provenance)

This project was transferred between environments. The transfer was
initially incomplete: the original `src/` tree, `reports/` (Phase 0/1),
`scripts/`, `checkpoints/`, `results/`, `backups/`, and the git history did
not arrive, and only 44/192 processed volumes were present. During that
window:

- `src/env/oct_navigation_env.py` and `src/models/classifier.py` were
  temporarily reconstructed from the behavioral contract pinned by
  `tests/test_env_semantics.py` (baseline commit `5129515`).
- All work derived from the 44-volume subset was marked PRELIMINARY/PILOT.
- The recovery package (`octdrl-recovery-2026`, received 2026-10-18/19)
  resolved every gap; the reconstructed modules were replaced by the
  verified originals and the interim reconstruction was retired.
