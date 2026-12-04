"""Phase 3 — lesion-mask alignment audit on the full processed dataset.

Run from repo root:
    python -m scripts.phase3_mask_audit

Outputs:
    metadata/lesion_burden.csv           per-B-scan lesion metadata
    metadata/lesion_burden_by_volume.csv per-volume aggregates
    reports/figures/phase3/*.png         visual validation panels

Full dataset: 192 processed volumes (104 labeled with real lesion masks,
88 unlabeled with all-zero masks).
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.evaluation.lesion_metadata import volume_lesion_metadata

PROCESSED = Path("data/processed")
META_OUT = Path("metadata")
FIG_OUT = Path("reports/figures/phase3")

# low / medium / high max-burden exemplars per disease (from inventory pass)
EXEMPLARS = {
    "AMD": ["AMD2902", "AMD2301", "AMD2701"],
    "DME": ["DME1301", "DME1401", "DME1501"],
}


def load_volume(path: Path):
    d = np.load(path, allow_pickle=True)
    name = d["name"].item() if hasattr(d["name"], "item") else str(d["name"])
    disease = d["disease"].item() if hasattr(d["disease"], "item") else str(d["disease"])
    return str(name), str(disease), d["imgs"], d["mask"], d["lesion_burden"]


def upscale_mask(mask_slice: np.ndarray, hw=(224, 224)) -> np.ndarray:
    """Nearest-neighbour upscale of a 128x128 mask slice to image size."""
    return np.repeat(np.repeat(mask_slice, 2, axis=0), 2, axis=1)[: hw[0], : hw[1]] \
        if mask_slice.shape == (128, 128) else mask_slice


def figure_panels(name, disease, imgs, mask, burden):
    """3 rows (low/median/max positive-burden slices) x 3 cols (img/mask/overlay)."""
    pos = np.where(burden > 0)[0]
    if len(pos) == 0:
        return
    picks = [pos[np.argmin(burden[pos])], pos[len(pos) // 2], int(np.argmax(burden))]
    fig, axes = plt.subplots(3, 3, figsize=(11, 10))
    for row, sl in enumerate(picks):
        img, m = imgs[sl], mask[sl]
        m_up = upscale_mask(m, img.shape)
        overlay = np.dstack([img, img, img]).astype(float)
        overlay[..., 0] = np.clip(overlay[..., 0] + m_up * 255, 0, 255)
        for col, (data, title, cmap) in enumerate([
            (img, "B-scan", "gray"),
            (m_up, "lesion mask (upscaled)", "gray"),
            (overlay.astype(np.uint8), "overlay (lesion=red)", None),
        ]):
            ax = axes[row, col]
            ax.imshow(data, cmap=cmap)
            ax.set_xticks([]); ax.set_yticks([])
            ax.set_title(f"{title}\nslice {sl}, burden={burden[sl]:.5f}", fontsize=8)
    fig.suptitle(f"{name} ({disease})", fontsize=12)
    fig.tight_layout()
    fig.savefig(FIG_OUT / f"panel_{name}.png", dpi=110)
    plt.close(fig)


def figure_burden_curve(name, disease, burden, mask_burden):
    fig, ax = plt.subplots(figsize=(10, 3))
    ax.plot(burden, label="stored burden (original mask resolution)", lw=1)
    ax.plot(mask_burden, label="recomputed from stored 128x128 mask", lw=1, alpha=0.7)
    ax.set_xlabel("B-scan index")
    ax.set_ylabel("lesion burden")
    ax.set_title(f"{name} ({disease}) — burden across B-scan index")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG_OUT / f"curve_{name}.png", dpi=110)
    plt.close(fig)


def main():
    META_OUT.mkdir(exist_ok=True)
    FIG_OUT.mkdir(parents=True, exist_ok=True)
    slice_rows, vol_rows = [], []
    for f in sorted(PROCESSED.glob("*.npz")):
        name, disease, imgs, mask, stored = load_volume(f)
        vol, per_slice = volume_lesion_metadata(mask, stored)
        labeled = not name.endswith("_unlabeled")
        vol_rows.append({"volume_id": name, "disease": disease,
                         "labeled": labeled, **vol})
        for i, s in enumerate(per_slice):
            slice_rows.append({"volume_id": name, "disease": disease,
                               "labeled": labeled, "slice_idx": i,
                               **s,
                               "lesion_burden_stored": float(stored[i])})
    pd.DataFrame(slice_rows).to_csv(META_OUT / "lesion_burden.csv",
                                    index=False)
    vol_df = pd.DataFrame(vol_rows)
    vol_df.to_csv(META_OUT / "lesion_burden_by_volume.csv", index=False)
    print(vol_df.to_string(index=False))

    for disease, names in EXEMPLARS.items():
        for name in names:
            _, _, imgs, mask, stored = load_volume(PROCESSED / f"{name}.npz")
            mask_burden = mask.reshape(mask.shape[0], -1).mean(axis=1)
            figure_panels(name, disease, imgs, mask, stored)
            figure_burden_curve(name, disease, stored, mask_burden)
    print(f"\nfigures -> {FIG_OUT}")
    print(f"metadata -> {META_OUT}")


if __name__ == "__main__":
    main()
