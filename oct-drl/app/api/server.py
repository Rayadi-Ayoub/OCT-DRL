"""FastAPI application wrapping an ``AppServices`` instance.

The factory is dependency-injected: it never constructs the scientific
backend at import time. The desktop launcher and the test-suite pass in
whatever ``AppServices`` implementation they want served.

Scientific-honesty rules enforced here (see app/ARCHITECTURE.md):

- No route accepts a split CSV; ``register_external_dataset`` passes through
  the core structural validator, so ``data/splits/test.csv`` is unreachable.
- Episode responses embed the full provenance block (model card with
  SHA-256, classifier MD5, frozen commits). No interpretive claims are added.
- Agent-visible vs evaluation-only content is distinguished via the
  ``X-Info-Kind`` response header (masks/burden are evaluation-only).
"""

from __future__ import annotations

import io
from dataclasses import asdict
from typing import Any, Optional

import numpy as np
import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, Response
from PIL import Image
from pydantic import BaseModel, Field

from app import __version__
from app.core.schemas import (
    AppError,
    DatasetCompatibilityError,
    UnknownDatasetError,
    UnknownModelError,
    UnknownVolumeError,
)
from app.core.services import AppServices

API_DESCRIPTION = (
    "Research prototype over the frozen OCT-DRL system. Inference only "
    "(greedy, CPU, hash-verified frozen checkpoints); no training, tuning, "
    "or checkpoint selection. The sealed TEST split is unreachable. "
    "Research Prototype — Not for Clinical Diagnostic Use."
)

MODELS_DESCRIPTION = (
    "Frozen C4 replicate (seed {seed}, checkpoint episode {episode}). The "
    "three C4 seeds (C4-S1, C4-S2, C4-S3) are equals: they are presented "
    "together, never ranked, and none is 'best'."
)

# Unified with the desktop canvas lesion tint (app/ui/theme.py
# COLORS["mask_overlay"] = "#e0a458", app/ui/widgets/oct_canvas.py
# _MASK_ALPHA = 0.35): amber RGB at 35% alpha (int(0.35 * 255) = 89).
MASK_TINT_RGBA = (224, 164, 88, 89)  # evaluation-only lesion overlay


class ExternalDatasetRequest(BaseModel):
    """Body for POST /api/datasets/external."""

    root: str


class EpisodeRequest(BaseModel):
    """Body for POST /api/episodes."""

    dataset_id: str
    volume_id: str
    model_id: str
    start_pos: Optional[int] = Field(default=None, ge=0)


def _error_response(
    status_code: int,
    error_type: str,
    message: str,
    details: Any = None,
) -> JSONResponse:
    """Build the uniform error envelope {"error": {type, message, details}}."""
    return JSONResponse(
        status_code=status_code,
        content={
            "error": {"type": error_type, "message": message, "details": details}
        },
    )


def _png_response(image: Image.Image, info_kind: str) -> Response:
    """Serialize a PIL image as PNG with the info-kind provenance header."""
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return Response(
        content=buffer.getvalue(),
        media_type="image/png",
        headers={"X-Info-Kind": info_kind},
    )


def _grayscale_png(scan: np.ndarray) -> Response:
    image = Image.fromarray(np.asarray(scan, dtype=np.uint8), mode="L")
    return _png_response(image, "agent-visible")


def _mask_overlay_png(mask: np.ndarray) -> Response:
    mask = np.asarray(mask)
    overlay = np.zeros((*mask.shape, 4), dtype=np.uint8)
    overlay[mask > 0] = MASK_TINT_RGBA
    image = Image.fromarray(overlay, mode="RGBA")
    return _png_response(image, "evaluation-only")


def create_app(services: AppServices) -> FastAPI:
    """Build the FastAPI application around an injected services facade.

    Args:
        services: Any implementation of the ``AppServices`` contract
            (concrete backend, test fake, …). Used as-is; never constructed.

    Returns:
        A configured FastAPI app exposing the ``/api`` routes.
    """
    app = FastAPI(
        title="OCT-DRL Studio API",
        version=__version__,
        description=API_DESCRIPTION,
    )

    # ------------------------------------------------------- error mapping
    @app.exception_handler(UnknownDatasetError)
    @app.exception_handler(UnknownVolumeError)
    @app.exception_handler(UnknownModelError)
    async def unknown_entity_handler(request: Request, exc: AppError) -> JSONResponse:
        return _error_response(404, type(exc).__name__, str(exc))

    @app.exception_handler(DatasetCompatibilityError)
    async def compatibility_handler(request: Request, exc: DatasetCompatibilityError) -> JSONResponse:
        problems = getattr(exc, "problems", None)
        details = list(problems) if problems else str(exc)
        return _error_response(422, type(exc).__name__, str(exc), details)

    @app.exception_handler(AppError)
    async def app_error_handler(request: Request, exc: AppError) -> JSONResponse:
        return _error_response(400, type(exc).__name__, str(exc))

    @app.exception_handler(HTTPException)
    async def http_exception_handler(request: Request, exc: HTTPException) -> JSONResponse:
        if isinstance(exc.detail, str):
            return _error_response(exc.status_code, "HTTPError", exc.detail)
        return _error_response(exc.status_code, "HTTPError", "Request failed", exc.detail)

    @app.exception_handler(RequestValidationError)
    async def validation_handler(request: Request, exc: RequestValidationError) -> JSONResponse:
        return _error_response(
            422,
            "RequestValidationError",
            "Request validation failed",
            jsonable_encoder(exc.errors()),
        )

    # ------------------------------------------------------------ metadata
    @app.get("/api/health")
    def health() -> dict:
        return {"status": "ok", "app_version": __version__}

    @app.get("/api/provenance")
    def provenance() -> dict:
        return asdict(services.get_provenance())

    # ------------------------------------------------------------ datasets
    @app.get("/api/datasets")
    def list_datasets() -> list[dict]:
        return [asdict(d) for d in services.list_datasets()]

    @app.post("/api/datasets/external", status_code=201)
    def register_external_dataset(body: ExternalDatasetRequest) -> dict:
        # Passes through the core structural validator; raises
        # DatasetCompatibilityError (-> 422 with the problem list) on failure.
        return asdict(services.register_external_dataset(body.root))

    @app.get("/api/datasets/{dataset_id}/volumes")
    def list_volumes(dataset_id: str) -> list[dict]:
        return [asdict(v) for v in services.list_volumes(dataset_id)]

    @app.get("/api/datasets/{dataset_id}/volumes/{volume_id}")
    def get_volume(dataset_id: str, volume_id: str) -> dict:
        return asdict(services.get_volume(dataset_id, volume_id))

    # ------------------------------------------------------- volume content
    @app.get("/api/datasets/{dataset_id}/volumes/{volume_id}/scans/{index}")
    def get_scan(dataset_id: str, volume_id: str, index: int) -> Response:
        volume = services.get_volume(dataset_id, volume_id)  # 404 on unknown
        if not 0 <= index < volume.n_slices:
            raise HTTPException(
                status_code=422,
                detail=(
                    f"scan index {index} out of range for volume "
                    f"'{volume_id}' with {volume.n_slices} slices"
                ),
            )
        scan = services.get_bscan(dataset_id, volume_id, index)
        return _grayscale_png(scan)

    @app.get("/api/datasets/{dataset_id}/volumes/{volume_id}/scans/{index}/mask")
    def get_scan_mask(dataset_id: str, volume_id: str, index: int) -> Response:
        volume = services.get_volume(dataset_id, volume_id)  # 404 on unknown
        if not 0 <= index < volume.n_slices:
            raise HTTPException(
                status_code=422,
                detail=(
                    f"scan index {index} out of range for volume "
                    f"'{volume_id}' with {volume.n_slices} slices"
                ),
            )
        mask = services.get_mask(dataset_id, volume_id, index)
        if mask is None:
            raise HTTPException(
                status_code=404,
                detail=f"volume '{volume_id}' has no lesion mask",
            )
        return _mask_overlay_png(mask)

    @app.get("/api/datasets/{dataset_id}/volumes/{volume_id}/burden")
    def get_burden(dataset_id: str, volume_id: str) -> JSONResponse:
        services.get_volume(dataset_id, volume_id)  # 404 on unknown
        burden = services.get_burden_profile(dataset_id, volume_id)
        if burden is None:
            raise HTTPException(
                status_code=404,
                detail=f"volume '{volume_id}' has no frozen burden profile",
            )
        return JSONResponse(
            content={"burden": [float(x) for x in np.asarray(burden).tolist()]},
            headers={"X-Info-Kind": "evaluation-only"},
        )

    # -------------------------------------------------------------- models
    @app.get("/api/models")
    def list_models() -> list[dict]:
        cards = []
        for card in services.list_models():
            payload = asdict(card)
            # V2.1 cards carry their own description (M1 config identity +
            # honest performance label + v21_finalization provenance); the
            # template below is the fallback for cards without one.
            payload["description"] = card.description or \
                MODELS_DESCRIPTION.format(
                    seed=card.training_seed, episode=card.checkpoint_episode
                )
            cards.append(payload)
        return cards

    # ------------------------------------------------------------ episodes
    @app.post("/api/episodes")
    def run_episode(body: EpisodeRequest) -> dict:
        # Synchronous greedy CPU inference on one frozen replicate.
        result = services.run_episode(
            dataset_id=body.dataset_id,
            volume_id=body.volume_id,
            model_id=body.model_id,
            start_pos=body.start_pos,
        )
        return result.to_dict()

    # ------------------------------------------------------------- stages
    @app.get("/api/stages/{dataset_id}/{volume_id}")
    def get_stages(dataset_id: str, volume_id: str) -> list[dict]:
        return [asdict(s) for s in services.get_stages(dataset_id, volume_id)]

    return app


def run_server(
    services: AppServices,
    host: str = "127.0.0.1",
    port: int = 8765,
) -> None:
    """Serve an injected ``AppServices`` over uvicorn (blocking).

    Args:
        services: Services facade to expose; injected, never constructed here.
        host: Bind address; loopback by default (desktop prototype).
        port: TCP port.
    """
    uvicorn.run(create_app(services), host=host, port=port)
