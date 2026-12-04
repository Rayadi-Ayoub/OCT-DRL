"""API tests for OCT-DRL Studio.

Exercises ``app.api.server.create_app`` against an in-file ``FakeServices``
implementing the ``AppServices`` contract with tiny synthetic data. No
scientific code, checkpoints, or datasets are touched.
"""

from __future__ import annotations

import io
from pathlib import Path
from typing import Optional

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app import __version__
from app.api import create_app
from app.core.schemas import (
    DatasetCompatibilityError,
    DatasetInfo,
    EpisodeResult,
    MetricsBlock,
    ModelCard,
    Prediction,
    ProvenanceInfo,
    StageInfo,
    TrajectoryStep,
    UnknownDatasetError,
    UnknownModelError,
    UnknownVolumeError,
    VolumeInfo,
)
from app.core.services import AppServices

N_SLICES = 8
SCAN_HW = 8
CLASSIFIER_MD5 = "76b468f6c7690f2669bb39de64f77fcd"
FROZEN_CONCLUSIONS = (
    "Final TEST evaluation is closed; no TEST rerun is permitted.",
    "Section 14A is closed: adaptive acquisition is NOT demonstrated.",
)


def _scan(index: int) -> np.ndarray:
    base = np.arange(SCAN_HW * SCAN_HW, dtype=np.uint8).reshape(SCAN_HW, SCAN_HW)
    return (base.astype(np.uint16) + index).astype(np.uint8)


def _mask() -> np.ndarray:
    return (
        np.arange(SCAN_HW * SCAN_HW).reshape(SCAN_HW, SCAN_HW) % 3 == 0
    ).astype(np.uint8)


class FakeServices(AppServices):
    """Tiny synthetic AppServices: 2 datasets, 2 builtin volumes."""

    def __init__(self) -> None:
        self.datasets = {
            "fake-builtin": DatasetInfo(
                dataset_id="fake-builtin",
                name="Fake builtin cohort",
                root="data/fake",
                n_volumes=2,
                has_labels=True,
                has_masks=True,
                is_builtin=True,
                origin="train+val",
            ),
            "fake-external": DatasetInfo(
                dataset_id="fake-external",
                name="Fake external cohort",
                root="/tmp/fake-external",
                n_volumes=1,
                has_labels=False,
                has_masks=False,
                is_builtin=False,
                origin="external",
            ),
        }
        self.volumes = {
            ("fake-builtin", "VOL1"): VolumeInfo(
                volume_id="VOL1",
                dataset_id="fake-builtin",
                disease="AMD",
                label=0,
                n_slices=N_SLICES,
                has_mask=True,
                max_burden=0.75,
                lesion_slices=3,
                split="train",
            ),
            ("fake-builtin", "VOL2"): VolumeInfo(
                volume_id="VOL2",
                dataset_id="fake-builtin",
                disease="DME",
                label=1,
                n_slices=N_SLICES,
                has_mask=False,
                max_burden=None,
                lesion_slices=None,
                split="val",
            ),
            ("fake-external", "EXT1"): VolumeInfo(
                volume_id="EXT1",
                dataset_id="fake-external",
                disease="",
                label=None,
                n_slices=N_SLICES,
                has_mask=False,
                max_burden=None,
                lesion_slices=None,
                split="external",
            ),
        }
        self.models = [
            ModelCard(
                model_id=f"C4-S{seed}",
                training_seed=seed,
                checkpoint_episode=3000 + seed * 500,
                checkpoint_path=f"checkpoints/c4_s{seed}.pt",
                checkpoint_size=5376401,
                checkpoint_sha256=f"{seed:064x}",
                config={"reward": "v2", "frozen": True},
            )
            for seed in (1, 2, 3)
        ]
        # A V2.1 ("M1") fake exercising the new schema fields: system,
        # fractional action names, extended component keys, embeddings
        # subdir and the honest performance/provenance description.
        self.models.append(
            ModelCard(
                model_id="V21-S9",
                training_seed=9,
                checkpoint_episode=4100,
                checkpoint_path="results/final_model/seed9/ckpt_best.pt",
                checkpoint_size=5374535,
                checkpoint_sha256=f"{9:064x}",
                config={"name": "M1_fractional", "frozen": True},
                system="v21",
                action_names=("-1/16", "+1/16", "-1/64", "+1/64",
                              "-1", "+1", "SELECT", "STOP"),
                component_keys=("r_clinical", "r_lesion", "r_evidence",
                                "r_step", "r_revisit", "r_terminal",
                                "r_trunc", "r_invalid"),
                emb_subdir="embeddings_final",
                description=(
                    "V2.1 'M1' fractional-action model. Performance label: "
                    "development cross-validation 0.920±0.030; independent "
                    "external test not yet measured. Provenance: "
                    "v21_finalization commit 40c5e3b; sealed spec "
                    "reports/V21_FINAL_MODEL_SPEC.md."
                ),
            )
        )
        self.provenance = ProvenanceInfo(
            app_version=__version__,
            protocol_commit="0bbc550",
            implementation_commit="f39fe1d",
            results_commit="68d100c",
            classifier_path="checkpoints/classifier.pt",
            classifier_md5=CLASSIFIER_MD5,
            frozen_conclusions=FROZEN_CONCLUSIONS,
            disclaimer="Research Prototype — Not for Clinical Diagnostic Use",
        )

    # ------------------------------------------------------------ datasets
    def list_datasets(self) -> list[DatasetInfo]:
        return list(self.datasets.values())

    def get_dataset(self, dataset_id: str) -> DatasetInfo:
        try:
            return self.datasets[dataset_id]
        except KeyError:
            raise UnknownDatasetError(f"unknown dataset '{dataset_id}'")

    def register_external_dataset(self, root: str | Path) -> DatasetInfo:
        if "incompatible" in str(root):
            exc = DatasetCompatibilityError(
                f"external dataset '{root}' failed structural validation"
            )
            exc.problems = ["missing images.npz", "embeddings wrong dtype"]
            raise exc
        info = DatasetInfo(
            dataset_id="ext-registered",
            name="Registered external",
            root=str(root),
            n_volumes=1,
            has_labels=False,
            has_masks=False,
            is_builtin=False,
            origin="external",
        )
        self.datasets[info.dataset_id] = info
        return info

    def list_volumes(self, dataset_id: str) -> list[VolumeInfo]:
        self.get_dataset(dataset_id)
        return [v for (d, _), v in self.volumes.items() if d == dataset_id]

    def get_volume(self, dataset_id: str, volume_id: str) -> VolumeInfo:
        self.get_dataset(dataset_id)
        try:
            return self.volumes[(dataset_id, volume_id)]
        except KeyError:
            raise UnknownVolumeError(
                f"unknown volume '{volume_id}' in dataset '{dataset_id}'"
            )

    # ------------------------------------------------------- volume content
    def get_bscan(self, dataset_id: str, volume_id: str, index: int) -> np.ndarray:
        self.get_volume(dataset_id, volume_id)
        return _scan(index)

    def get_mask(
        self, dataset_id: str, volume_id: str, index: int
    ) -> Optional[np.ndarray]:
        volume = self.get_volume(dataset_id, volume_id)
        return _mask() if volume.has_mask else None

    def get_burden_profile(
        self, dataset_id: str, volume_id: str
    ) -> Optional[np.ndarray]:
        volume = self.get_volume(dataset_id, volume_id)
        if volume.max_burden is None:
            return None
        return np.linspace(0.0, volume.max_burden, N_SLICES).astype(np.float32)

    def get_embedding(self, dataset_id: str, volume_id: str) -> np.ndarray:
        self.get_volume(dataset_id, volume_id)
        return np.zeros((N_SLICES, 512), dtype=np.float32)

    def get_stages(self, dataset_id: str, volume_id: str) -> list[StageInfo]:
        self.get_volume(dataset_id, volume_id)
        return [
            StageInfo("raw", "Raw B-scans", True, True, "Agent-visible input"),
            StageInfo("mask", "Lesion mask", True, False, "Evaluation-only"),
            StageInfo("burden", "Lesion burden", True, False, "Evaluation-only"),
            StageInfo("embedding", "Frozen embeddings", True, True, "Agent input"),
            StageInfo("state", "Agent state", True, True, "Assembled observation"),
        ]

    # -------------------------------------------------------------- models
    def list_models(self) -> list[ModelCard]:
        return list(self.models)

    # ------------------------------------------------------------ episodes
    def run_episode(
        self,
        dataset_id: str,
        volume_id: str,
        model_id: str,
        start_pos: Optional[int] = None,
        on_step=None,
    ) -> EpisodeResult:
        volume = self.get_volume(dataset_id, volume_id)
        card = next((m for m in self.models if m.model_id == model_id), None)
        if card is None:
            raise UnknownModelError(f"unknown model '{model_id}'")
        start = N_SLICES // 2 if start_pos is None else start_pos
        steps = (
            TrajectoryStep(
                t=0,
                action=6,
                action_name="SELECT",
                position=start,
                reward=0.1,
                components={"select": 0.1},
                q_values=tuple(float(i) for i in range(8)),
                revisit=False,
                selected_new=True,
            ),
            TrajectoryStep(
                t=1,
                action=7,
                action_name="STOP",
                position=start,
                reward=1.0,
                components={"terminal": 1.0},
                q_values=tuple(float(i) for i in range(8)),
                revisit=True,
                selected_new=False,
                note="stop",
            ),
        )
        return EpisodeResult(
            model=card,
            volume=volume,
            dataset_id=dataset_id,
            start_pos=start,
            steps=steps,
            visited_indices=(start,),
            selected_indices=(start,),
            metrics=MetricsBlock(
                n_slices=N_SLICES,
                start_pos=start,
                n_steps=2,
                n_unique_visited=1,
                inspection_ratio=1.0 / N_SLICES,
                n_selected=1,
                selection_ratio=1.0 / N_SLICES,
                n_revisits=1,
                revisit_fraction=0.5,
                truncated=False,
                invalid_stop=False,
                termination="stop",
                stop_pos=start,
            ),
            prediction=Prediction(
                probs=(0.8, 0.2),
                predicted_label=0,
                predicted_name="AMD",
                true_label=volume.label,
                true_name=volume.disease or None,
                correct=True if volume.label == 0 else None,
            ),
            provenance=self.provenance,
        )

    # ----------------------------------------------------------- provenance
    def get_provenance(self) -> ProvenanceInfo:
        return self.provenance


@pytest.fixture()
def client() -> TestClient:
    return TestClient(create_app(FakeServices()))


# ---------------------------------------------------------------- metadata
def test_health(client: TestClient) -> None:
    resp = client.get("/api/health")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok", "app_version": __version__}


def test_provenance_contains_frozen_facts(client: TestClient) -> None:
    resp = client.get("/api/provenance")
    assert resp.status_code == 200
    body = resp.json()
    assert body["classifier_md5"] == CLASSIFIER_MD5
    assert body["protocol_commit"] == "0bbc550"
    assert body["implementation_commit"] == "f39fe1d"
    assert body["results_commit"] == "68d100c"
    assert "Not for Clinical Diagnostic Use" in body["disclaimer"]
    assert list(body["frozen_conclusions"]) == list(FROZEN_CONCLUSIONS)


def test_openapi_schema_reachable(client: TestClient) -> None:
    resp = client.get("/openapi.json")
    assert resp.status_code == 200
    info = resp.json()["info"]
    assert info["title"] == "OCT-DRL Studio API"
    assert info["version"] == __version__
    assert "Research prototype" in info["description"]


# ---------------------------------------------------------------- datasets
def test_list_datasets(client: TestClient) -> None:
    resp = client.get("/api/datasets")
    assert resp.status_code == 200
    ids = {d["dataset_id"] for d in resp.json()}
    assert ids == {"fake-builtin", "fake-external"}


def test_register_external_dataset_created(client: TestClient) -> None:
    resp = client.post("/api/datasets/external", json={"root": "/tmp/ok-dataset"})
    assert resp.status_code == 201
    body = resp.json()
    assert body["dataset_id"] == "ext-registered"
    assert body["is_builtin"] is False


def test_register_external_dataset_incompatible_422(client: TestClient) -> None:
    resp = client.post(
        "/api/datasets/external", json={"root": "/tmp/incompatible-dataset"}
    )
    assert resp.status_code == 422
    error = resp.json()["error"]
    assert error["type"] == "DatasetCompatibilityError"
    assert error["details"] == ["missing images.npz", "embeddings wrong dtype"]


# ----------------------------------------------------------------- volumes
def test_list_volumes(client: TestClient) -> None:
    resp = client.get("/api/datasets/fake-builtin/volumes")
    assert resp.status_code == 200
    assert {v["volume_id"] for v in resp.json()} == {"VOL1", "VOL2"}


def test_list_volumes_unknown_dataset_404(client: TestClient) -> None:
    resp = client.get("/api/datasets/nope/volumes")
    assert resp.status_code == 404
    assert resp.json()["error"]["type"] == "UnknownDatasetError"


def test_get_volume(client: TestClient) -> None:
    resp = client.get("/api/datasets/fake-builtin/volumes/VOL1")
    assert resp.status_code == 200
    body = resp.json()
    assert body["volume_id"] == "VOL1"
    assert body["n_slices"] == N_SLICES
    assert body["has_mask"] is True


def test_get_volume_unknown_404(client: TestClient) -> None:
    resp = client.get("/api/datasets/fake-builtin/volumes/NOPE")
    assert resp.status_code == 404
    assert resp.json()["error"]["type"] == "UnknownVolumeError"


# ------------------------------------------------------------------ scans
def test_get_scan_png(client: TestClient) -> None:
    resp = client.get("/api/datasets/fake-builtin/volumes/VOL1/scans/3")
    assert resp.status_code == 200
    assert resp.headers["content-type"] == "image/png"
    assert resp.headers["x-info-kind"] == "agent-visible"
    image = Image.open(io.BytesIO(resp.content))
    assert image.format == "PNG"
    assert image.mode == "L"
    assert image.size == (SCAN_HW, SCAN_HW)


def test_get_scan_unknown_volume_404(client: TestClient) -> None:
    resp = client.get("/api/datasets/fake-builtin/volumes/NOPE/scans/0")
    assert resp.status_code == 404
    assert resp.json()["error"]["type"] == "UnknownVolumeError"


def test_get_scan_index_out_of_range_422(client: TestClient) -> None:
    for index in (N_SLICES, -1):
        resp = client.get(f"/api/datasets/fake-builtin/volumes/VOL1/scans/{index}")
        assert resp.status_code == 422
        assert "out of range" in resp.json()["error"]["message"]


def test_get_scan_mask_rgba_overlay(client: TestClient) -> None:
    resp = client.get("/api/datasets/fake-builtin/volumes/VOL1/scans/2/mask")
    assert resp.status_code == 200
    assert resp.headers["content-type"] == "image/png"
    assert resp.headers["x-info-kind"] == "evaluation-only"
    image = Image.open(io.BytesIO(resp.content))
    assert image.mode == "RGBA"
    alpha = np.asarray(image)[..., 3]
    assert alpha.max() > 0  # tinted lesion pixels
    assert alpha.min() == 0  # transparent background


def test_get_scan_mask_none_404(client: TestClient) -> None:
    resp = client.get("/api/datasets/fake-builtin/volumes/VOL2/scans/0/mask")
    assert resp.status_code == 404
    assert "no lesion mask" in resp.json()["error"]["message"]


def test_get_burden(client: TestClient) -> None:
    resp = client.get("/api/datasets/fake-builtin/volumes/VOL1/burden")
    assert resp.status_code == 200
    assert resp.headers["x-info-kind"] == "evaluation-only"
    burden = resp.json()["burden"]
    assert len(burden) == N_SLICES
    assert burden[0] == pytest.approx(0.0)
    assert burden[-1] == pytest.approx(0.75)


def test_get_burden_unavailable_404(client: TestClient) -> None:
    resp = client.get("/api/datasets/fake-builtin/volumes/VOL2/burden")
    assert resp.status_code == 404


# ------------------------------------------------------------------ models
def test_list_models_three_equals(client: TestClient) -> None:
    resp = client.get("/api/models")
    assert resp.status_code == 200
    cards = resp.json()
    assert [c["model_id"] for c in cards][:3] == ["C4-S1", "C4-S2", "C4-S3"]
    for card in cards[:3]:
        assert len(card["checkpoint_sha256"]) == 64
        assert card["system"] == "v2"
        assert card["emb_subdir"] == "embeddings"
        assert "equals" in card["description"]
        assert "never ranked" in card["description"]


def test_list_models_includes_v21_card(client: TestClient) -> None:
    resp = client.get("/api/models")
    assert resp.status_code == 200
    v21 = [c for c in resp.json() if c["system"] == "v21"]
    assert [c["model_id"] for c in v21] == ["V21-S9"]
    card = v21[0]
    assert card["action_names"] == ["-1/16", "+1/16", "-1/64", "+1/64",
                                    "-1", "+1", "SELECT", "STOP"]
    assert card["emb_subdir"] == "embeddings_final"
    assert "r_evidence" in card["component_keys"]
    assert "r_trunc" in card["component_keys"]
    assert "0.920" in card["description"]
    assert "not yet measured" in card["description"]
    assert "40c5e3b" in card["description"]
    assert "best" not in card["description"]


def test_mask_tint_matches_desktop_amber() -> None:
    """The API overlay tint must equal the desktop canvas amber:
    app/ui/theme.py COLORS["mask_overlay"] #e0a458 at _MASK_ALPHA 0.35."""
    from app.api.server import MASK_TINT_RGBA
    assert MASK_TINT_RGBA == (0xE0, 0xA4, 0x58, int(0.35 * 255))


# ---------------------------------------------------------------- episodes
def test_run_episode_full_detail(client: TestClient) -> None:
    resp = client.post(
        "/api/episodes",
        json={"dataset_id": "fake-builtin", "volume_id": "VOL1", "model_id": "C4-S2"},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["start_pos"] == N_SLICES // 2
    assert len(body["steps"]) == 2
    assert body["steps"][0]["action_name"] == "SELECT"
    assert body["metrics"]["n_slices"] == N_SLICES
    assert body["metrics"]["termination"] == "stop"
    assert body["prediction"]["predicted_name"] == "AMD"
    assert body["model"]["checkpoint_sha256"] == f"{2:064x}"
    provenance = body["provenance"]
    assert provenance["classifier_md5"] == CLASSIFIER_MD5
    assert provenance["protocol_commit"] == "0bbc550"
    assert list(provenance["frozen_conclusions"]) == list(FROZEN_CONCLUSIONS)


def test_run_episode_explicit_start_pos(client: TestClient) -> None:
    resp = client.post(
        "/api/episodes",
        json={
            "dataset_id": "fake-builtin",
            "volume_id": "VOL1",
            "model_id": "C4-S1",
            "start_pos": 2,
        },
    )
    assert resp.status_code == 200
    assert resp.json()["start_pos"] == 2


def test_run_episode_missing_model_id_422(client: TestClient) -> None:
    resp = client.post(
        "/api/episodes",
        json={"dataset_id": "fake-builtin", "volume_id": "VOL1"},
    )
    assert resp.status_code == 422
    assert resp.json()["error"]["type"] == "RequestValidationError"


def test_run_episode_unknown_model_404(client: TestClient) -> None:
    resp = client.post(
        "/api/episodes",
        json={"dataset_id": "fake-builtin", "volume_id": "VOL1", "model_id": "NOPE"},
    )
    assert resp.status_code == 404
    assert resp.json()["error"]["type"] == "UnknownModelError"


def test_run_episode_unknown_volume_404(client: TestClient) -> None:
    resp = client.post(
        "/api/episodes",
        json={"dataset_id": "fake-builtin", "volume_id": "NOPE", "model_id": "C4-S1"},
    )
    assert resp.status_code == 404
    assert resp.json()["error"]["type"] == "UnknownVolumeError"


# ------------------------------------------------------------------ stages
def test_get_stages(client: TestClient) -> None:
    resp = client.get("/api/stages/fake-builtin/VOL1")
    assert resp.status_code == 200
    stages = resp.json()
    assert [s["stage_id"] for s in stages] == [
        "raw", "mask", "burden", "embedding", "state",
    ]
    eval_only = {s["stage_id"] for s in stages if not s["agent_visible"]}
    assert eval_only == {"mask", "burden"}


def test_get_stages_unknown_volume_404(client: TestClient) -> None:
    resp = client.get("/api/stages/fake-builtin/NOPE")
    assert resp.status_code == 404
