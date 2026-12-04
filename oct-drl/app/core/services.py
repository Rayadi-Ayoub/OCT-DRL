"""Service facade contract for OCT-DRL Studio.

``AppServices`` is the single seam between the frozen scientific system and
every consumer (desktop UI, FastAPI server, future tools). The concrete
implementation lives in ``app/core/backend.py``; tests and the API may bind
alternative implementations against this exact interface.

Contract rules (binding for all implementers):

- Read-only with respect to the scientific repo. No method may write to
  ``src/``, ``reports/``, ``results/``, ``runs/``, ``checkpoints/`` or
  ``data/``.
- The sealed TEST split is unreachable: the builtin dataset exposes train+val
  labeled volumes only, and no method accepts a path to ``test.csv``.
- Episode execution is greedy, CPU, frozen checkpoints verified by SHA-256
  before loading. No training, no tuning, no checkpoint selection.
- All methods raise the typed errors from ``app.core.schemas``
  (``UnknownDatasetError`` etc.) rather than leaking backend exceptions.
"""

from __future__ import annotations

from pathlib import Path
from typing import Callable, Optional

import numpy as np

from .schemas import (
    DatasetInfo, EpisodeResult, ModelCard, ProvenanceInfo, StageInfo,
    TrajectoryStep, VolumeInfo,
)

StepCallback = Callable[[TrajectoryStep], None]


class AppServices:
    """Interface every backend implementation must satisfy."""

    # ------------------------------------------------------------ datasets
    def list_datasets(self) -> list[DatasetInfo]:
        raise NotImplementedError

    def get_dataset(self, dataset_id: str) -> DatasetInfo:
        raise NotImplementedError

    def register_external_dataset(self, root: str | Path) -> DatasetInfo:
        """Validate and register a user-supplied OCT dataset directory.

        Must validate structure (npz contents, shapes, ordering, optional
        metadata CSV) and raise DatasetCompatibilityError listing every
        problem found. Never assumes compatibility silently.
        """
        raise NotImplementedError

    def list_volumes(self, dataset_id: str) -> list[VolumeInfo]:
        raise NotImplementedError

    def get_volume(self, dataset_id: str, volume_id: str) -> VolumeInfo:
        raise NotImplementedError

    # ------------------------------------------------------- volume content
    def get_bscan(self, dataset_id: str, volume_id: str, index: int) -> np.ndarray:
        """Raw B-scan as HxW uint8. Agent-visible content."""
        raise NotImplementedError

    def get_mask(self, dataset_id: str, volume_id: str, index: int) -> Optional[np.ndarray]:
        """Lesion mask (uint8 0/1) or None. EVALUATION-ONLY — never shown to
        the agent; the UI must badge it as such."""
        raise NotImplementedError

    def get_burden_profile(self, dataset_id: str, volume_id: str) -> Optional[np.ndarray]:
        """Per-scan frozen lesion burden (N,) float32 or None. EVALUATION-ONLY."""
        raise NotImplementedError

    def get_embedding(self, dataset_id: str, volume_id: str) -> np.ndarray:
        """Frozen encoder embeddings (N, 512) float32 — agent input."""
        raise NotImplementedError

    def get_stages(self, dataset_id: str, volume_id: str) -> list[StageInfo]:
        raise NotImplementedError

    # -------------------------------------------------------------- models
    def list_models(self) -> list[ModelCard]:
        """The three frozen C4 replicates. Never ranked, never 'best'."""
        raise NotImplementedError

    # ------------------------------------------------------------ episodes
    def run_episode(
        self,
        dataset_id: str,
        volume_id: str,
        model_id: str,
        start_pos: Optional[int] = None,
        on_step: Optional[StepCallback] = None,
    ) -> EpisodeResult:
        """Run ONE greedy episode of one frozen model on one volume.

        start_pos defaults to N // 2 (application default; not a scientific
        schedule). on_step, when given, is invoked after every environment
        step with the just-recorded TrajectoryStep (for live UI playback).
        """
        raise NotImplementedError

    # ------------------------------------------------------------- exports
    def export_episode(self, result: EpisodeResult, out_dir: str | Path) -> list[Path]:
        """Write episode JSON + trajectory CSV + summary text into out_dir
        (created if needed). Returns written paths. Never writes into the
        scientific results/ tree."""
        raise NotImplementedError

    # ----------------------------------------------------------- provenance
    def get_provenance(self) -> ProvenanceInfo:
        raise NotImplementedError

    # ------------------------------------------------------------ lifecycle
    def shutdown(self) -> None:
        """Release background resources (e.g. the V2.1 worker child
        process). Default no-op; implementations holding subprocesses must
        override. Idempotent and safe to call on app close."""
        return None
