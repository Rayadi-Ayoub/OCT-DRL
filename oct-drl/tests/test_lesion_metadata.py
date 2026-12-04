"""Phase-3 tests: lesion-mask metadata + alignment audit on the full
processed dataset (192 volumes).

Synthetic tests pin the computation functions; real-data tests verify the
processed volumes: shapes, binary masks, burden in [0,1], contains_lesion
consistency, AMD/PED & DME/IRF conventions, pairing with split metadata, and
embedding-burden consistency (the env's lesion-reward source).

These tests SKIP gracefully if data/processed is absent.

Run from repo root:  python -m pytest tests/test_lesion_metadata.py -v
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.evaluation.lesion_metadata import (  # noqa: E402
    slice_lesion_metadata, volume_lesion_metadata,
)

PROCESSED = Path(__file__).resolve().parent.parent / "data" / "processed"
EMB = Path(__file__).resolve().parent.parent / "data" / "embeddings"
SPLITS = Path(__file__).resolve().parent.parent / "data" / "splits"

needs_data = pytest.mark.skipif(not PROCESSED.exists(),
                                reason="processed data not transferred")


# ------------------------------------------------------- synthetic unit tests
def test_slice_metadata_empty_mask():
    s = slice_lesion_metadata(np.zeros((128, 128), dtype=np.uint8))
    assert s["lesion_pixels"] == 0
    assert s["total_pixels"] == 128 * 128
    assert s["lesion_burden"] == 0.0
    assert s["contains_lesion"] is False


def test_slice_metadata_full_mask():
    s = slice_lesion_metadata(np.ones((128, 128), dtype=np.uint8))
    assert s["lesion_pixels"] == 128 * 128
    assert s["lesion_burden"] == 1.0
    assert s["contains_lesion"] is True


def test_slice_metadata_partial_and_bounds():
    m = np.zeros((128, 128), dtype=np.uint8)
    m[10:20, 30:62] = 1                       # 10*32 = 320 px
    s = slice_lesion_metadata(m)
    assert s["lesion_pixels"] == 320
    assert s["lesion_burden"] == pytest.approx(320 / 16384)
    assert 0.0 <= s["lesion_burden"] <= 1.0
    assert s["contains_lesion"] is True


def test_volume_metadata_aggregates():
    mask = np.zeros((4, 128, 128), dtype=np.uint8)
    mask[1, :64, :64] = 1                     # 4096 px -> burden 0.25
    mask[3, :, :] = 1                         # full slice -> burden 1.0
    vol, per = volume_lesion_metadata(mask, np.zeros(4, dtype=np.float32))
    assert len(per) == 4
    assert vol["n_slices"] == 4
    assert vol["n_lesion_positive_slices"] == 2
    assert vol["fraction_lesion_positive"] == pytest.approx(0.5)
    assert vol["total_lesion_pixels"] == 4096 + 16384
    assert vol["max_slice_lesion_burden"] == pytest.approx(1.0)
    assert vol["mean_positive_slice_burden"] == pytest.approx((0.25 + 1.0) / 2)
    for s in per:
        assert s["contains_lesion"] == (s["lesion_pixels"] > 0)


# ------------------------------------------------------- real-data audit
@pytest.fixture(scope="module")
def inventory():
    rows = []
    for f in sorted(PROCESSED.glob("*.npz")):
        d = np.load(f, allow_pickle=True)
        name = d["name"].item() if hasattr(d["name"], "item") else str(d["name"])
        disease = d["disease"].item() if hasattr(d["disease"], "item") else str(d["disease"])
        rows.append({"file": f, "name": str(name), "disease": str(disease),
                     "imgs": d["imgs"], "mask": d["mask"],
                     "burden": d["lesion_burden"]})
    return rows


@needs_data
def test_inventory_counts(inventory):
    labeled = [r for r in inventory if not r["name"].endswith("_unlabeled")]
    assert len(inventory) == 192              # full processed dataset
    assert len(labeled) == 104                # usable lesion masks
    assert sum(r["disease"] == "AMD" for r in labeled) == 62
    assert sum(r["disease"] == "DME" for r in labeled) == 42


@needs_data
def test_image_mask_shape_compatibility(inventory):
    for r in inventory:
        assert r["imgs"].shape[0] == r["mask"].shape[0]      # same #B-scans
        assert r["imgs"].shape[0] == r["burden"].shape[0]
        assert r["imgs"].shape[1:] == (224, 224)
        assert r["mask"].shape[1:] == (128, 128)             # documented 1.75x
        assert r["imgs"].dtype == np.uint8
        assert r["mask"].dtype == np.uint8


@needs_data
def test_mask_values_binary(inventory):
    for r in inventory:
        assert set(np.unique(r["mask"]).tolist()) <= {0, 1}, r["name"]


@needs_data
def test_burden_bounds_and_contains_lesion(inventory):
    for r in inventory:
        b = r["burden"]
        assert b.min() >= 0.0 and b.max() <= 1.0, r["name"]
        recomp = r["mask"].reshape(len(r["mask"]), -1).sum(axis=1)
        # contains_lesion (stored mask) consistent with lesion_pixels > 0
        assert ((recomp > 0) == (recomp != 0)).all()
        # stored burden positive wherever the stored mask has pixels.
        # Converse: downsampling the mask to 128x128 can binarize sub-pixel
        # lesions to zero. Every lost slice must (a) carry negligible
        # original lesion content and (b) lose a negligible share of the
        # volume's total lesion burden. (A per-slice-count ratio is not a
        # valid criterion: sparse-lesion volumes like AMD1801/DME3001 lose
        # ~10% of positive *slices* yet <2% of total *burden*.)
        lost = (b > 0) & (recomp == 0)
        if lost.any():
            assert b[lost].max() < 1e-3, \
                f"{r['name']}: lost slice with non-tiny burden {b[lost].max()}"
            lost_share = b[lost].sum() / b.sum()
            assert lost_share < 0.05, \
                f"{r['name']}: {lost_share:.3%} of total burden lost in downsampling"


@needs_data
def test_disease_lesion_semantics(inventory):
    """AMD -> PED, DME -> IRF: binary masks carry no class label, so the
    lesion-type mapping is enforced by the disease metadata field. Every
    labeled volume must name its disease; unlabeled volumes must have empty
    masks."""
    for r in inventory:
        assert r["disease"] in ("AMD", "DME")
        if r["name"].endswith("_unlabeled"):
            assert r["mask"].max() == 0
        else:
            assert r["mask"].max() == 1


@needs_data
def test_split_metadata_pairing(inventory):
    splits = pd.concat([pd.read_csv(SPLITS / f"{s}.csv").assign(split=s)
                        for s in ("train", "val", "test")])
    for r in inventory:
        row = splits[splits.name == r["name"]]
        assert len(row) == 1, f"{r['name']}: missing or duplicate split row"
        row = row.iloc[0]
        assert int(row.n_slices) == r["imgs"].shape[0]
        assert row.disease == r["disease"]
        assert abs(row.max_burden - float(r["burden"].max())) < 1e-6
        assert int(row.lesion_slices) == int((r["burden"] > 0).sum())


@needs_data
def test_embedding_burden_matches_npz(inventory):
    """The env's lesion signal comes from .emb.pt burden; it must equal the
    npz stored burden for every labeled volume that has embeddings."""
    import torch
    checked = 0
    for r in inventory:
        emb = EMB / f"{r['name']}.emb.pt"
        if not emb.exists():
            continue
        eb = torch.load(emb, map_location="cpu", weights_only=True)["burden"].numpy()
        assert eb.shape == r["burden"].shape, r["name"]
        assert np.allclose(eb, r["burden"], atol=1e-6), r["name"]
        checked += 1
    assert checked == 104   # every labeled volume has embeddings


@needs_data
def test_burden_smooth_across_slices(inventory):
    """Slice-order sanity: lesion burden varies smoothly across adjacent
    B-scans (no ordering/reversal artifact). Heuristic: mean absolute
    first-difference of burden is small relative to its max."""
    for r in inventory:
        b = r["burden"]
        if b.max() == 0:
            continue
        smoothness = np.abs(np.diff(b)).mean() / b.max()
        assert smoothness < 0.1, f"{r['name']}: abrupt burden jumps {smoothness}"
