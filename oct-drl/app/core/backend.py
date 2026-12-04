"""Concrete AppServices implementation over the frozen scientific pipeline.

Wires the dataset adapters, the frozen model registry and the greedy
episode runner into the facade defined in ``app/core/services.py``.
Read-only with respect to the scientific repo; the sealed TEST split is
unreachable (see ``app/core/datasets.py``); all model artifacts are
hash-verified before every load.

Thread-safety: model loading is serialized by one lock and all torch
inference (Q-values, terminal probabilities) by another, so the service is
safe to share between QThread workers.
"""

from __future__ import annotations

import re
import threading
from pathlib import Path
from typing import Optional

import numpy as np

from . import datasets as _datasets
from . import episode as _episode
from . import export as _export
from . import models as _models
from . import v21_client as _v21
from .datasets import DatasetAdapter
from .schemas import (
    AppError, DatasetInfo, EpisodeResult, ModelCard, ProvenanceInfo,
    StageInfo, UnknownDatasetError, VolumeInfo,
)
from .services import AppServices, StepCallback


class AppServicesImpl(AppServices):
    """The concrete application backend over the frozen OCT-DRL system."""

    def __init__(self, repo_root: str | Path | None = None) -> None:
        self._root = (Path(repo_root) if repo_root is not None
                      else _models.repo_root())
        self._builtin = _datasets.BuiltinNpzDataset(self._root)
        # The V2.1 pool dataset is exposed only when the frozen v21 tree is
        # present (env var OCT_DRL_V21_ROOT or the default location).
        self._builtin_v21: Optional[_datasets.BuiltinV21Dataset] = None
        if _v21.v21_available():
            self._builtin_v21 = _datasets.BuiltinV21Dataset(
                self._root, _v21.resolve_v21_root())
        self._externals: dict[str, _datasets.ExternalNpzDataset] = {}
        self._qnet_cache: dict[str, object] = {}
        self._classifier = None
        self._v21_worker: Optional[_v21.V21Worker] = None
        self._load_lock = threading.Lock()
        self._infer_lock = threading.Lock()

    # ------------------------------------------------------------ datasets
    def _dataset(self, dataset_id: str) -> DatasetAdapter:
        if dataset_id == self._builtin.dataset_id:
            return self._builtin
        if self._builtin_v21 is not None and \
                dataset_id == self._builtin_v21.dataset_id:
            return self._builtin_v21
        ext = self._externals.get(dataset_id)
        if ext is not None:
            return ext
        raise UnknownDatasetError(f"unknown dataset {dataset_id!r}")

    def list_datasets(self) -> list[DatasetInfo]:
        infos = [self._builtin.info()]
        if self._builtin_v21 is not None:
            infos.append(self._builtin_v21.info())
        return infos + [d.info() for d in self._externals.values()]

    def get_dataset(self, dataset_id: str) -> DatasetInfo:
        return self._dataset(dataset_id).info()

    def register_external_dataset(self, root: str | Path) -> DatasetInfo:
        root = Path(root)
        _datasets.ensure_not_test_split(root)
        slug = re.sub(r"[^A-Za-z0-9_.-]+", "_", root.name) or "dataset"
        dataset_id = f"external:{slug}"
        n = 2
        while dataset_id in self._externals and \
                self._externals[dataset_id]._root != root:
            dataset_id = f"external:{slug}-{n}"
            n += 1
        if dataset_id in self._externals:
            return self._externals[dataset_id].info()
        ds = _datasets.ExternalNpzDataset(root, dataset_id)
        self._externals[dataset_id] = ds
        return ds.info()

    def list_volumes(self, dataset_id: str) -> list[VolumeInfo]:
        return self._dataset(dataset_id).list_volumes()

    def get_volume(self, dataset_id: str, volume_id: str) -> VolumeInfo:
        return self._dataset(dataset_id).get_volume(volume_id)

    # ------------------------------------------------------- volume content
    def get_bscan(self, dataset_id: str, volume_id: str,
                  index: int) -> np.ndarray:
        volume = self.get_volume(dataset_id, volume_id)
        if not 0 <= int(index) < volume.n_slices:
            raise AppError(
                f"B-scan index {index} out of bounds for volume "
                f"{volume_id!r} (depth {volume.n_slices})")
        return np.array(
            self._dataset(dataset_id).load_arrays(volume_id)["imgs"]
            [int(index)])

    def get_mask(self, dataset_id: str, volume_id: str,
                 index: int) -> Optional[np.ndarray]:
        volume = self.get_volume(dataset_id, volume_id)
        if not volume.has_mask:
            return None
        if not 0 <= int(index) < volume.n_slices:
            raise AppError(
                f"B-scan index {index} out of bounds for volume "
                f"{volume_id!r} (depth {volume.n_slices})")
        return np.array(
            self._dataset(dataset_id).load_arrays(volume_id)["mask"]
            [int(index)])

    def get_burden_profile(self, dataset_id: str,
                           volume_id: str) -> Optional[np.ndarray]:
        self.get_volume(dataset_id, volume_id)
        arrays = self._dataset(dataset_id).load_arrays(volume_id)
        burden = arrays.get("lesion_burden")
        return None if burden is None else np.asarray(burden, np.float32)

    def get_embedding(self, dataset_id: str, volume_id: str) -> np.ndarray:
        self.get_volume(dataset_id, volume_id)
        return self._dataset(dataset_id).get_embedding(volume_id)

    def get_stages(self, dataset_id: str, volume_id: str) -> list[StageInfo]:
        ds = self._dataset(dataset_id)
        volume = ds.get_volume(volume_id)
        return [
            StageInfo(
                stage_id="raw", title="Raw B-scans", available=True,
                agent_visible=True,
                description="Raw OCT B-scan stack (agent-visible content)."),
            StageInfo(
                stage_id="mask", title="Lesion mask",
                available=volume.has_mask, agent_visible=False,
                description="Ground-truth lesion mask. EVALUATION-ONLY — "
                            "never part of the agent observation."),
            StageInfo(
                stage_id="burden", title="Lesion burden",
                available=True, agent_visible=False,
                description="Per-scan frozen lesion burden profile. "
                            "EVALUATION-ONLY — never part of the agent "
                            "observation."),
            StageInfo(
                stage_id="embedding", title="Frozen embeddings",
                available=ds.has_embeddings, agent_visible=True,
                description="Frozen encoder embeddings (N, 512) — the "
                            "agent's perceptual input."),
            StageInfo(
                stage_id="state", title="Agent state vector",
                available=ds.has_embeddings, agent_visible=True,
                description="1042-d agent observation: current embedding, "
                            "pooled selected evidence, position, budget, "
                            "visited histogram."),
        ]

    # -------------------------------------------------------------- models
    def list_models(self) -> list[ModelCard]:
        return _models.list_models()

    def _qnet(self, model_id: str):
        card = _models.get_model_spec(model_id)  # raises UnknownModelError
        with self._load_lock:
            qnet = self._qnet_cache.get(card.model_id)
            if qnet is None:
                qnet = _models.load_q_network(card)  # hash-verified load
                self._qnet_cache[card.model_id] = qnet
            return qnet

    def _get_classifier(self):
        with self._load_lock:
            if self._classifier is None:
                self._classifier = _models.load_classifier()  # MD5-verified
            return self._classifier

    # ------------------------------------------------------------ episodes
    def run_episode(
        self,
        dataset_id: str,
        volume_id: str,
        model_id: str,
        start_pos: Optional[int] = None,
        on_step: Optional[StepCallback] = None,
    ) -> EpisodeResult:
        card = _models.get_model_spec(model_id)  # raises UnknownModelError
        if card.system == "v21":
            return self._run_episode_v21(
                dataset_id, volume_id, card, start_pos, on_step)
        ds = self._dataset(dataset_id)
        volume = ds.get_volume(volume_id)
        locator = ds.env_locator(volume_id)
        if locator is None:
            raise AppError(
                f"dataset {dataset_id!r} has no frozen embeddings; greedy "
                "episodes are only available for the builtin research "
                "cohort (train+val)")
        split_csv, volume_idx = locator
        _datasets.ensure_not_test_split(split_csv)
        return _episode.run_episode(
            emb_dir=self._root / "data" / card.emb_subdir,
            split_csv=split_csv,
            classifier=self._get_classifier(),
            qnet=self._qnet(model_id),
            model=card,
            volume=volume,
            dataset_id=dataset_id,
            volume_idx=volume_idx,
            provenance=self.get_provenance(),
            start_pos=start_pos,
            on_step=on_step,
            inference_lock=self._infer_lock,
        )

    def _get_v21_worker(self) -> _v21.V21Worker:
        """The one persistent V2.1 worker (lazy start, crash-restart)."""
        with self._load_lock:
            if self._v21_worker is None:
                self._v21_worker = _v21.V21Worker()
            return self._v21_worker

    def _run_episode_v21(
        self,
        dataset_id: str,
        volume_id: str,
        card: ModelCard,
        start_pos: Optional[int],
        on_step: Optional[StepCallback],
    ) -> EpisodeResult:
        ds = self._dataset(dataset_id)
        volume = ds.get_volume(volume_id)
        if volume.label is None:
            raise AppError(
                f"volume {volume_id!r} is unlabeled in the V2.1 pool and "
                "therefore not runnable — the V2.1 env enumerates labeled "
                "volumes only (df[df.labeled])")
        return _episode.run_episode_v21(
            worker=self._get_v21_worker(),
            model=card,
            volume=volume,
            dataset_id=dataset_id,
            provenance=self.get_provenance(),
            start_pos=start_pos,
            on_step=on_step,
        )

    # ------------------------------------------------------------ lifecycle
    def shutdown(self) -> None:
        """Terminate the V2.1 worker child process (idempotent)."""
        with self._load_lock:
            worker, self._v21_worker = self._v21_worker, None
        if worker is not None:
            worker.shutdown()

    # ------------------------------------------------------------- exports
    def export_episode(self, result: EpisodeResult,
                       out_dir: str | Path) -> list[Path]:
        return _export.export_episode(result, out_dir)

    # ----------------------------------------------------------- provenance
    def get_provenance(self) -> ProvenanceInfo:
        return _models.get_provenance()


def create_services(repo_root: str | Path | None = None) -> AppServicesImpl:
    """Build the concrete application services for ``repo_root``."""
    return AppServicesImpl(repo_root)
