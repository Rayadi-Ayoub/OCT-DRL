"""Phase 3 — lesion-mask metadata computation (PRELIMINARY subset tooling).

Pure functions over the processed npz format (imgs uint8 (n,224,224), mask
uint8 (n,128,128) binary, lesion_burden float32 (n,) stored at original mask
resolution). Used by scripts/phase3_mask_audit.py and the test suite.

No training, no reward logic. Masks are used here for verification only; the
DRL observation path never sees them (leakage rule).
"""

from __future__ import annotations

import numpy as np


def slice_lesion_metadata(mask_slice: np.ndarray) -> dict:
    """Per-B-scan lesion metrics from a binary mask slice.

    lesion_pixels: count of positive mask pixels (at stored mask resolution)
    total_pixels:  total mask pixels
    lesion_burden: lesion_pixels / total_pixels  in [0, 1]
    contains_lesion: lesion_pixels > 0
    """
    total = int(mask_slice.size)
    lesion = int(np.count_nonzero(mask_slice))
    return {
        "lesion_pixels": lesion,
        "total_pixels": total,
        "lesion_burden": lesion / total,
        "contains_lesion": lesion > 0,
    }


def volume_lesion_metadata(mask: np.ndarray, stored_burden: np.ndarray) -> dict:
    """Per-volume aggregates over all B-scans."""
    n = mask.shape[0]
    per_slice = [slice_lesion_metadata(mask[i]) for i in range(n)]
    burdens = np.array([s["lesion_burden"] for s in per_slice])
    pos = burdens > 0
    return {
        "n_slices": int(n),
        "n_lesion_positive_slices": int(pos.sum()),
        "fraction_lesion_positive": float(pos.mean()),
        "total_lesion_pixels": int(sum(s["lesion_pixels"] for s in per_slice)),
        "max_slice_lesion_burden": float(burdens.max()),
        "mean_positive_slice_burden": float(burdens[pos].mean()) if pos.any() else 0.0,
        "stored_burden_max": float(stored_burden.max()),
        "stored_burden_positive_slices": int((stored_burden > 0).sum()),
    }, per_slice
