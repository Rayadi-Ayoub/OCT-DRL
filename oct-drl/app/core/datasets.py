"""Dataset adapters for OCT-DRL Studio.

Three adapter kinds:

- :class:`BuiltinNpzDataset` — the frozen research cohort. Exposes the
  *labeled* train+val volumes from ``data/splits/train.csv`` and
  ``data/splits/val.csv`` together with the processed volume arrays in
  ``data/processed/<name>.npz`` and the frozen embeddings in
  ``data/embeddings/<name>.emb.pt``. The sealed TEST split
  (``data/splits/test.csv``) is structurally unreachable: any path whose
  literal file name is ``test.csv`` raises before anything is read.
- :class:`BuiltinV21Dataset` — the V2.1 ("M1") development pool from the
  frozen v21_finalization tree (``data/folds/final_train.csv`` /
  ``final_val.csv``). Imagery/masks are the same source volumes from this
  repo's ``data/processed/<name>.npz`` (name match asserted); V2.1
  embeddings are worker-only and never served (different encoder than V2).
  Unlabeled pool volumes are listed but non-runnable.
- :class:`ExternalNpzDataset` — a user-supplied directory of
  ``<name>.npz`` volume arrays plus an optional ``metadata.csv``. Every
  volume is structurally validated and ALL problems are collected into a
  single :class:`DatasetCompatibilityError`. Absent labels/masks are
  allowed but flagged via ``DatasetInfo``/``VolumeInfo``.

All adapters are strictly read-only and lazy: volume arrays are loaded on
first access and kept in a small LRU cache.
"""

from __future__ import annotations

import threading
from abc import ABC, abstractmethod
from collections import OrderedDict
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from .schemas import (
    AppError, DatasetCompatibilityError, DatasetInfo, UnknownVolumeError,
    VolumeInfo,
)

BUILTIN_DATASET_ID = "builtin"
BUILTIN_V21_DATASET_ID = "builtin-v21"
METADATA_CSV_NAME = "metadata.csv"
TEST_SPLIT_NAME = "test.csv"

_VOLUME_CACHE_SIZE = 2
_EMB_CACHE_SIZE = 8


def ensure_not_test_split(path: str | Path) -> Path:
    """Hard guard: the sealed TEST split is unreachable from the app.

    Raises:
        AppError: if the literal file name of ``path`` is ``test.csv``.
    """
    p = Path(path)
    if p.name.lower() == TEST_SPLIT_NAME:
        raise AppError(
            "the sealed TEST split (test.csv) is unreachable from the "
            "application; only train/val (builtin) or external data may be "
            "used")
    return p


class DatasetAdapter(ABC):
    """Read-only access to one dataset of OCT volumes."""

    dataset_id: str

    def __init__(self) -> None:
        self._arrays_cache: OrderedDict[str, dict[str, np.ndarray]] = \
            OrderedDict()
        self._emb_cache: OrderedDict[str, np.ndarray] = OrderedDict()
        self._cache_lock = threading.Lock()

    # ------------------------------------------------------------ metadata
    @abstractmethod
    def info(self) -> DatasetInfo:
        """Dataset-level descriptor."""

    @abstractmethod
    def list_volumes(self) -> list[VolumeInfo]:
        """All volumes of this dataset, in a stable order."""

    def get_volume(self, volume_id: str) -> VolumeInfo:
        """One volume descriptor; raises UnknownVolumeError when absent."""
        for v in self.list_volumes():
            if v.volume_id == volume_id:
                return v
        raise UnknownVolumeError(
            f"volume {volume_id!r} not found in dataset {self.dataset_id!r}")

    # ------------------------------------------------------------- content
    @abstractmethod
    def _load_arrays(self, volume_id: str) -> dict[str, np.ndarray]:
        """Read the volume arrays from disk (uncached)."""

    def load_arrays(self, volume_id: str) -> dict[str, np.ndarray]:
        """Volume arrays (imgs / mask / lesion_burden), LRU-cached."""
        with self._cache_lock:
            cached = self._arrays_cache.get(volume_id)
            if cached is not None:
                self._arrays_cache.move_to_end(volume_id)
                return cached
        arrays = self._load_arrays(volume_id)
        with self._cache_lock:
            self._arrays_cache[volume_id] = arrays
            self._arrays_cache.move_to_end(volume_id)
            while len(self._arrays_cache) > _VOLUME_CACHE_SIZE:
                self._arrays_cache.popitem(last=False)
        return arrays

    @property
    def has_embeddings(self) -> bool:
        """Whether frozen encoder embeddings exist for this dataset."""
        return False

    def get_embedding(self, volume_id: str) -> np.ndarray:
        """Frozen encoder embeddings (N, 512) float32 — agent input."""
        raise AppError(
            f"dataset {self.dataset_id!r} has no frozen embeddings; "
            "episodes and embeddings are only available for the builtin "
            "research cohort")

    def env_locator(self, volume_id: str) -> Optional[tuple[str, int]]:
        """(split_csv, labeled-row index) for env construction, if any."""
        return None


class BuiltinNpzDataset(DatasetAdapter):
    """The frozen research cohort: labeled train+val volumes only."""

    def __init__(self, repo_root: str | Path) -> None:
        super().__init__()
        self.dataset_id = BUILTIN_DATASET_ID
        self._root = Path(repo_root)
        self._splits_dir = self._root / "data" / "splits"
        self._processed_dir = self._root / "data" / "processed"
        self._emb_dir = self._root / "data" / "embeddings"
        self._volumes: list[VolumeInfo] = []
        # volume name -> (split_csv_path, index within df[df.labeled])
        self._locators: dict[str, tuple[str, int]] = {}
        for split in ("train", "val"):
            csv_path = ensure_not_test_split(
                self._splits_dir / f"{split}.csv")
            df = pd.read_csv(csv_path)
            labeled = df[df.labeled].reset_index(drop=True)
            for idx, row in labeled.iterrows():
                name = str(row["name"])
                self._volumes.append(VolumeInfo(
                    volume_id=name,
                    dataset_id=self.dataset_id,
                    disease=str(row["disease"]),
                    label=int(row["label"]),
                    n_slices=int(row["n_slices"]),
                    has_mask=True,
                    max_burden=float(row["max_burden"]),
                    lesion_slices=int(row["lesion_slices"]),
                    split=split,
                ))
                self._locators[name] = (str(csv_path), int(idx))

    def info(self) -> DatasetInfo:
        return DatasetInfo(
            dataset_id=self.dataset_id,
            name="OCT-DRL research cohort (frozen)",
            root=str(self._root / "data"),
            n_volumes=len(self._volumes),
            has_labels=True,
            has_masks=True,
            is_builtin=True,
            origin="train+val",
            notes="Labeled train+val volumes only; the sealed TEST split is "
                  "never exposed.",
        )

    def list_volumes(self) -> list[VolumeInfo]:
        return list(self._volumes)

    def _load_arrays(self, volume_id: str) -> dict[str, np.ndarray]:
        self.get_volume(volume_id)  # raises UnknownVolumeError when absent
        path = self._processed_dir / f"{volume_id}.npz"
        if not path.is_file():
            raise AppError(f"processed volume arrays not found: {path}")
        with np.load(path) as d:
            return {k: d[k] for k in d.files}

    @property
    def has_embeddings(self) -> bool:
        return True

    def get_embedding(self, volume_id: str) -> np.ndarray:
        self.get_volume(volume_id)  # raises UnknownVolumeError when absent
        with self._cache_lock:
            cached = self._emb_cache.get(volume_id)
            if cached is not None:
                self._emb_cache.move_to_end(volume_id)
                return cached
        path = self._emb_dir / f"{volume_id}.emb.pt"
        if not path.is_file():
            raise AppError(f"frozen embedding not found: {path}")
        import torch  # local import: keeps `import app.core` torch-free
        emb = torch.load(path, weights_only=True)["emb"].numpy() \
            .astype(np.float32)
        with self._cache_lock:
            self._emb_cache[volume_id] = emb
            self._emb_cache.move_to_end(volume_id)
            while len(self._emb_cache) > _EMB_CACHE_SIZE:
                self._emb_cache.popitem(last=False)
        return emb

    def env_locator(self, volume_id: str) -> Optional[tuple[str, int]]:
        self.get_volume(volume_id)  # raises UnknownVolumeError when absent
        return self._locators[volume_id]


class BuiltinV21Dataset(DatasetAdapter):
    """The V2.1 ("M1") development pool: the 160-volume full pool of the
    frozen v21_finalization tree (``data/folds/final_train.csv`` ==
    ``final_val.csv``, asserted identical at construction).

    Structural separation (binding):

    - B-scan imagery and masks come from THIS repo's
      ``data/processed/<name>.npz`` — the same physical source volumes,
      matched by volume name (a missing npz fails construction, so the
      match is asserted, never assumed).
    - Embeddings are NEVER served here. V2.1 embeddings
      (``data/embeddings_final/``) come from a DIFFERENT encoder than V2's
      ``data/embeddings/`` and are read only inside the V2.1 worker
      process (v21 root). The two embedding stores can therefore never be
      swapped silently: this adapter holds no embedding path at all.
    - Only LABELED pool volumes are runnable (the V2.1 env enumerates
      ``df[df.labeled]``); unlabeled pool volumes are listed for browsing
      with ``label=None`` and refused at episode time with a clear reason.
    """

    POOL_CSV = ("data", "folds", "final_train.csv")
    POOL_CSV_CROSSCHECK = ("data", "folds", "final_val.csv")

    def __init__(self, repo_root: str | Path, v21_root: str | Path) -> None:
        super().__init__()
        self.dataset_id = BUILTIN_V21_DATASET_ID
        self._root = Path(repo_root)            # oct-drl (imagery)
        self._v21_root = Path(v21_root)         # v21_finalization (pool CSVs)
        self._processed_dir = self._root / "data" / "processed"
        train = pd.read_csv(self._v21_root.joinpath(*self.POOL_CSV))
        val = pd.read_csv(self._v21_root.joinpath(*self.POOL_CSV_CROSSCHECK))
        if list(train["name"]) != list(val["name"]):
            raise AppError(
                "V2.1 pool CSV mismatch: final_train.csv and final_val.csv "
                "list different volumes — refusing to expose the pool")
        self._volumes: list[VolumeInfo] = []
        missing_imagery: list[str] = []
        n_unlabeled = 0
        for _, row in train.iterrows():
            name = str(row["name"])
            labeled = bool(row["labeled"])
            npz = self._processed_dir / f"{name}.npz"
            if labeled and not npz.is_file():
                # name match is asserted: same source volumes, same names
                missing_imagery.append(name)
            if not labeled:
                n_unlabeled += 1
            self._volumes.append(VolumeInfo(
                volume_id=name,
                dataset_id=self.dataset_id,
                disease=str(row["disease"]),
                label=int(row["label"]) if labeled else None,
                n_slices=int(row["n_slices"]),
                has_mask=bool(npz.is_file()),
                max_burden=None,  # not recorded in the V2.1 pool CSVs
                lesion_slices=int(row["lesion_slices"]),
                split=str(row["v2_split"]),
            ))
        if missing_imagery:
            raise AppError(
                "V2.1 pool volumes without matching oct-drl processed "
                f"imagery (name match asserted): {missing_imagery}")
        self._n_unlabeled = n_unlabeled

    @property
    def runnable(self) -> set[str]:
        """Names of the LABELED (runnable) pool volumes."""
        return {v.volume_id for v in self._volumes if v.label is not None}

    def info(self) -> DatasetInfo:
        return DatasetInfo(
            dataset_id=self.dataset_id,
            name="OCT-DRL V2.1 development pool (frozen)",
            root=str(self._v21_root / "data"),
            n_volumes=len(self._volumes),
            has_labels=True,
            has_masks=True,
            is_builtin=True,
            origin="v21-pool",
            notes="V2.1 'M1' development pool (v21_finalization commit "
                  "40c5e3b). B-scan imagery/masks are the same source "
                  "volumes from data/processed/; V2.1 embeddings "
                  "(embeddings_final, different encoder than V2) are used "
                  "only inside the V2.1 worker process. "
                  f"{self._n_unlabeled} unlabeled pool volumes are "
                  "browsable but not runnable (the V2.1 env enumerates "
                  "labeled volumes only).",
        )

    def list_volumes(self) -> list[VolumeInfo]:
        return list(self._volumes)

    def _load_arrays(self, volume_id: str) -> dict[str, np.ndarray]:
        self.get_volume(volume_id)  # raises UnknownVolumeError when absent
        path = self._processed_dir / f"{volume_id}.npz"
        if not path.is_file():
            raise AppError(f"processed volume arrays not found: {path}")
        with np.load(path) as d:
            return {k: d[k] for k in d.files}

    @property
    def has_embeddings(self) -> bool:
        # V2.1 embeddings EXIST (data/embeddings_final in the v21 root) but
        # are worker-only; they are never served through this adapter.
        return False

    def get_embedding(self, volume_id: str) -> np.ndarray:
        raise AppError(
            "V2.1 embeddings live in the frozen v21_finalization tree "
            "(data/embeddings_final/, a DIFFERENT encoder than V2's "
            "data/embeddings/) and are read only inside the V2.1 worker "
            "process; they are never served through the app")

    def env_locator(self, volume_id: str) -> Optional[tuple[str, int]]:
        # V2.1 episodes are located by volume NAME inside the worker's own
        # env (built on the v21 pool CSV); there is no in-process env.
        return None


def _check_volume_npz(stem: str, path: Path) -> tuple[list[str], dict]:
    """Validate one external volume file.

    Returns:
        (problems, facts) where ``facts`` carries n_slices / img shape /
        has_mask for VolumeInfo construction when ``problems`` is empty.
    """
    problems: list[str] = []
    facts: dict = {"has_mask": False, "n_slices": None}
    try:
        with np.load(path) as d:
            keys = set(d.files)
            arrays = {k: d[k] for k in keys}
    except Exception as exc:  # unreadable file: one problem, no facts
        return [f"{stem}: unreadable npz ({exc})"], facts

    for required in ("imgs", "lesion_burden"):
        if required not in keys:
            problems.append(f"{stem}: missing required array {required!r}")
    if problems:
        return problems, facts

    imgs = arrays["imgs"]
    burden = arrays["lesion_burden"]
    if imgs.ndim != 3:
        problems.append(f"{stem}: imgs must be 3-D (N,H,W), got "
                        f"{imgs.ndim}-D")
    else:
        if imgs.dtype != np.uint8:
            problems.append(f"{stem}: imgs must be uint8, got {imgs.dtype}")
        if imgs.shape[1] != imgs.shape[2]:
            problems.append(f"{stem}: imgs must be square, got shape "
                            f"{tuple(imgs.shape[1:])}")
        facts["n_slices"] = int(imgs.shape[0])
    if burden.ndim != 1:
        problems.append(f"{stem}: lesion_burden must be 1-D (N,), got "
                        f"{burden.ndim}-D")
    elif imgs.ndim == 3 and burden.shape[0] != imgs.shape[0]:
        problems.append(f"{stem}: lesion_burden length {burden.shape[0]} "
                        f"!= imgs depth {imgs.shape[0]} (first dims must "
                        "match)")

    if "mask" in keys:
        mask = arrays["mask"]
        facts["has_mask"] = True
        if mask.ndim != 3:
            problems.append(f"{stem}: mask must be 3-D (N,h,w), got "
                            f"{mask.ndim}-D")
        elif imgs.ndim == 3:
            if mask.shape[0] != imgs.shape[0]:
                problems.append(f"{stem}: mask depth {mask.shape[0]} != "
                                f"imgs depth {imgs.shape[0]}")
            if mask.dtype != np.uint8:
                problems.append(f"{stem}: mask must be uint8, got "
                                f"{mask.dtype}")
            for axis, (m, i) in enumerate(
                    zip(mask.shape[1:], imgs.shape[1:]), start=1):
                if m > i or i % m != 0:
                    problems.append(
                        f"{stem}: mask axis {axis} size {m} must be <= img "
                        f"size {i} and divide it evenly")
    return problems, facts


class ExternalNpzDataset(DatasetAdapter):
    """A validated user-supplied directory of ``<name>.npz`` volumes.

    Structural rules (all problems collected into ONE
    DatasetCompatibilityError):

    - at least one ``*.npz`` file, stems unique (filesystem guarantee),
      volumes listed in sorted-stem order;
    - every npz carries ``imgs`` (3-D uint8, square) and
      ``lesion_burden`` (1-D, same first dim);
    - ``mask`` is optional; when present it must be 3-D uint8 with the same
      depth and axes smaller-or-equal with an integer downscale factor;
    - optional ``metadata.csv`` (a file literally named ``test.csv`` is
      never read — the sealed-split guard makes it unreachable): its
      ``name`` column must be monotonic non-decreasing and
      must match the npz stems exactly; it may add ``disease``, ``label``,
      ``max_burden``, ``lesion_slices`` columns.
    """

    def __init__(self, root: str | Path, dataset_id: str) -> None:
        super().__init__()
        self.dataset_id = dataset_id
        self._root = Path(root)
        self._volumes: list[VolumeInfo] = []
        self._paths: dict[str, Path] = {}
        self._validate()

    def _validate(self) -> None:
        problems: list[str] = []
        if not self._root.is_dir():
            raise DatasetCompatibilityError(
                f"external dataset root is not a directory: {self._root}")
        npz_paths = sorted(self._root.glob("*.npz"), key=lambda p: p.stem)
        if not npz_paths:
            raise DatasetCompatibilityError(
                f"external dataset root contains no *.npz volumes: "
                f"{self._root}")

        meta: dict[str, dict] = {}
        meta_path = self._root / METADATA_CSV_NAME
        if meta_path.is_file():
            ensure_not_test_split(meta_path)
            try:
                mdf = pd.read_csv(meta_path)
            except Exception as exc:
                problems.append(f"{METADATA_CSV_NAME}: unreadable ({exc})")
                mdf = None
            if mdf is not None:
                if "name" not in mdf.columns:
                    problems.append(
                        f"{METADATA_CSV_NAME}: missing required 'name' "
                        "column")
                else:
                    names = [str(n) for n in mdf["name"]]
                    if names != sorted(names):
                        problems.append(
                            f"{METADATA_CSV_NAME}: 'name' column must be "
                            "monotonic non-decreasing (sorted)")
                    if len(set(names)) != len(names):
                        problems.append(
                            f"{METADATA_CSV_NAME}: duplicate volume names")
                    stems = [p.stem for p in npz_paths]
                    if set(names) != set(stems):
                        problems.append(
                            f"{METADATA_CSV_NAME}: names do not match the "
                            "npz files exactly "
                            f"(csv-only: {sorted(set(names) - set(stems))}, "
                            f"npz-only: {sorted(set(stems) - set(names))})")
                    for _, row in mdf.iterrows():
                        meta[str(row["name"])] = row.to_dict()

        facts: dict[str, dict] = {}
        for p in npz_paths:
            vol_problems, vol_facts = _check_volume_npz(p.stem, p)
            problems.extend(vol_problems)
            facts[p.stem] = vol_facts

        if problems:
            raise DatasetCompatibilityError(
                f"external dataset {self._root} failed validation with "
                f"{len(problems)} problem(s):\n- " + "\n- ".join(problems),
                problems=problems)

        has_labels_all = bool(meta) and all(
            not pd.isna(meta[s].get("label", np.nan))
            for s in facts)
        has_masks_all = all(f["has_mask"] for f in facts.values())
        self._has_labels = has_labels_all
        self._has_masks = has_masks_all
        notes = []
        if not has_labels_all:
            notes.append("no diagnostic labels (evaluation-only info "
                         "unavailable)")
        if not has_masks_all:
            notes.append("no lesion masks for some volumes")
        self._notes = "; ".join(notes)

        for p in npz_paths:
            stem = p.stem
            row = meta.get(stem, {})
            label = row.get("label")
            label = None if label is None or pd.isna(label) else int(label)
            disease = row.get("disease")
            disease = "" if disease is None or pd.isna(disease) \
                else str(disease)
            max_burden = row.get("max_burden")
            max_burden = None if max_burden is None or pd.isna(max_burden) \
                else float(max_burden)
            lesion_slices = row.get("lesion_slices")
            lesion_slices = None if lesion_slices is None \
                or pd.isna(lesion_slices) else int(lesion_slices)
            self._volumes.append(VolumeInfo(
                volume_id=stem,
                dataset_id=self.dataset_id,
                disease=disease,
                label=label,
                n_slices=int(facts[stem]["n_slices"]),
                has_mask=bool(facts[stem]["has_mask"]),
                max_burden=max_burden,
                lesion_slices=lesion_slices,
                split="external",
            ))
            self._paths[stem] = p

    def info(self) -> DatasetInfo:
        return DatasetInfo(
            dataset_id=self.dataset_id,
            name=f"External: {self._root.name}",
            root=str(self._root),
            n_volumes=len(self._volumes),
            has_labels=self._has_labels,
            has_masks=self._has_masks,
            is_builtin=False,
            origin="external",
            notes=self._notes,
        )

    def list_volumes(self) -> list[VolumeInfo]:
        return list(self._volumes)

    def _load_arrays(self, volume_id: str) -> dict[str, np.ndarray]:
        self.get_volume(volume_id)  # raises UnknownVolumeError when absent
        with np.load(self._paths[volume_id]) as d:
            return {k: d[k] for k in d.files}
