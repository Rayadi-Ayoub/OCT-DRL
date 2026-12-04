"""Tests for app/core/datasets.py (builtin cohort + external validation).

The builtin tests are read-only smoke tests over the real train/val split
CSVs. The sealed test.csv is never opened — only the guard against it is
exercised. External-dataset tests build tiny synthetic npz volumes in
tmp_path.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from app.core.backend import AppServicesImpl
from app.core.datasets import (
    BUILTIN_DATASET_ID, BuiltinNpzDataset, ExternalNpzDataset,
    ensure_not_test_split,
)
from app.core.schemas import AppError, DatasetCompatibilityError

REPO_ROOT = Path(__file__).resolve().parents[2]


def _expected_labeled(split: str) -> pd.DataFrame:
    df = pd.read_csv(REPO_ROOT / "data" / "splits" / f"{split}.csv")
    return df[df.labeled].reset_index(drop=True)


def _write_volume(path: Path, n: int = 4, size: int = 8,
                  mask_scale: int = 2, with_mask: bool = True,
                  burden_len: int | None = None) -> None:
    arrays = {
        "imgs": np.zeros((n, size, size), dtype=np.uint8),
        "lesion_burden": np.zeros(
            (burden_len if burden_len is not None else n,), np.float32),
    }
    if with_mask:
        arrays["mask"] = np.zeros(
            (n, size // mask_scale, size // mask_scale), dtype=np.uint8)
    np.savez(path, **arrays)


# ----------------------------------------------------------------- builtin
def test_builtin_dataset_info():
    ds = BuiltinNpzDataset(REPO_ROOT)
    info = ds.info()
    assert info.dataset_id == BUILTIN_DATASET_ID
    assert info.is_builtin
    assert info.origin == "train+val"
    assert info.has_labels and info.has_masks
    assert info.n_volumes == len(ds.list_volumes()) > 0


def test_builtin_lists_train_and_val_labeled_only():
    ds = BuiltinNpzDataset(REPO_ROOT)
    volumes = ds.list_volumes()
    expected = pd.concat([_expected_labeled("train"),
                          _expected_labeled("val")])
    assert len(volumes) == len(expected)
    by_name = {v.volume_id: v for v in volumes}
    assert len(by_name) == len(volumes)  # unique volume ids
    for _, row in expected.iterrows():
        v = by_name[str(row["name"])]
        assert v.label == int(row["label"]) in (0, 1)
        assert v.disease == str(row["disease"])
        assert v.n_slices == int(row["n_slices"])
        assert v.max_burden == pytest.approx(float(row["max_burden"]))
        assert v.lesion_slices == int(row["lesion_slices"])
    splits = {name: v.split for name, v in by_name.items()}
    assert set(splits.values()) == {"train", "val"}
    assert splits["AMD0803"] == "val"


def test_builtin_env_locator_matches_enumeration():
    ds = BuiltinNpzDataset(REPO_ROOT)
    val = _expected_labeled("val")
    csv_path, idx = ds.env_locator("AMD0803")
    assert csv_path.endswith("val.csv")
    assert val.iloc[idx]["name"] == "AMD0803"


def test_test_csv_guard_raises_on_literal_name():
    with pytest.raises(AppError):
        ensure_not_test_split("test.csv")
    with pytest.raises(AppError):
        ensure_not_test_split("data/splits/test.csv")
    # train/val remain reachable
    assert ensure_not_test_split("data/splits/train.csv").name == "train.csv"
    assert ensure_not_test_split("data/splits/val.csv").name == "val.csv"


def test_external_metadata_named_test_csv_rejected(tmp_path):
    _write_volume(tmp_path / "vol001.npz")
    (tmp_path / "metadata.csv").write_text("name,label\nvol001,0\n")
    # sanity: well-formed otherwise
    ExternalNpzDataset(tmp_path, "external:ok")
    bad = tmp_path / "bad"
    bad.mkdir()
    _write_volume(bad / "vol001.npz")
    # a metadata file literally named test.csv must never be read as a split
    (bad / "metadata.csv").write_text("name,label\nvol001,0\n")
    (bad / "test.csv").write_text("name,label\nvol001,0\n")
    # registering the dir is fine (test.csv is ignored) ...
    ExternalNpzDataset(bad, "external:ok2")
    # ... but passing a test.csv path anywhere is a hard error
    with pytest.raises(AppError):
        ensure_not_test_split(bad / "test.csv")


# ---------------------------------------------------------------- external
def test_external_accepts_wellformed_dir(tmp_path):
    for i in range(1, 4):
        _write_volume(tmp_path / f"vol{i:03d}.npz")
    ds = ExternalNpzDataset(tmp_path, "external:t1")
    info = ds.info()
    assert info.n_volumes == 3
    assert not info.is_builtin
    assert info.origin == "external"
    assert info.has_masks
    assert not info.has_labels  # no metadata CSV
    vols = ds.list_volumes()
    assert [v.volume_id for v in vols] == ["vol001", "vol002", "vol003"]
    for v in vols:
        assert v.split == "external"
        assert v.label is None and v.disease == ""
        assert v.n_slices == 4
        assert v.has_mask


def test_external_with_metadata_labels(tmp_path):
    for i in range(1, 3):
        _write_volume(tmp_path / f"vol{i:03d}.npz")
    (tmp_path / "metadata.csv").write_text(
        "name,disease,label,max_burden,lesion_slices\n"
        "vol001,AMD,0,0.5,3\nvol002,DME,1,0.25,1\n")
    ds = ExternalNpzDataset(tmp_path, "external:t2")
    assert ds.info().has_labels
    v = ds.get_volume("vol002")
    assert v.label == 1 and v.disease == "DME"
    assert v.max_burden == pytest.approx(0.25) and v.lesion_slices == 1


def test_external_mask_absent_allowed_but_flagged(tmp_path):
    _write_volume(tmp_path / "vol001.npz", with_mask=True)
    _write_volume(tmp_path / "vol002.npz", with_mask=False)
    ds = ExternalNpzDataset(tmp_path, "external:t3")
    assert not ds.info().has_masks
    assert "mask" in ds.info().notes
    assert ds.get_volume("vol001").has_mask
    assert not ds.get_volume("vol002").has_mask


def test_external_collects_all_problems(tmp_path):
    # missing required array
    np.savez(tmp_path / "bad1.npz",
             imgs=np.zeros((4, 8, 8), np.uint8))
    # first-dim mismatch between imgs and lesion_burden
    _write_volume(tmp_path / "bad2.npz", burden_len=3)
    # non-square images
    np.savez(tmp_path / "bad3.npz",
             imgs=np.zeros((4, 8, 6), np.uint8),
             mask=np.zeros((4, 4, 3), np.uint8),
             lesion_burden=np.zeros(4, np.float32))
    # mask scale not an integer divisor of the image size
    np.savez(tmp_path / "bad4.npz",
             imgs=np.zeros((4, 8, 8), np.uint8),
             mask=np.zeros((4, 3, 3), np.uint8),
             lesion_burden=np.zeros(4, np.float32))
    # non-monotonic metadata names + csv/npz name mismatch
    (tmp_path / "metadata.csv").write_text("name\nbad2\nbad1\nzzz\n")
    with pytest.raises(DatasetCompatibilityError) as excinfo:
        ExternalNpzDataset(tmp_path, "external:bad")
    msg = str(excinfo.value)
    assert "bad1: missing required array 'lesion_burden'" in msg
    assert "bad2: lesion_burden length 3 != imgs depth 4" in msg
    assert "bad3: imgs must be square" in msg
    assert "bad4" in msg and "divide it evenly" in msg
    assert "monotonic" in msg
    assert "do not match the npz files" in msg


def test_external_empty_dir_rejected(tmp_path):
    with pytest.raises(DatasetCompatibilityError):
        ExternalNpzDataset(tmp_path, "external:empty")


def test_backend_registers_external_dataset(tmp_path):
    _write_volume(tmp_path / "vol001.npz")
    services = AppServicesImpl(REPO_ROOT)
    info = services.register_external_dataset(tmp_path)
    assert info.dataset_id.startswith("external:")
    ids = [d.dataset_id for d in services.list_datasets()]
    assert BUILTIN_DATASET_ID in ids and info.dataset_id in ids
    # idempotent re-registration of the same root
    assert services.register_external_dataset(tmp_path).dataset_id == \
        info.dataset_id
    v = services.get_volume(info.dataset_id, "vol001")
    assert v.n_slices == 4
    assert services.get_bscan(info.dataset_id, "vol001", 0).shape == (8, 8)
    # external datasets have no frozen embeddings: no agent input
    with pytest.raises(AppError):
        services.get_embedding(info.dataset_id, "vol001")
    with pytest.raises(AppError):
        services.run_episode(info.dataset_id, "vol001", "C4-S1")
