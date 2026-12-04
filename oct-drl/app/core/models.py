"""Frozen model registry and hash-verified loading for OCT-DRL Studio.

Two frozen systems coexist:

- V2: exactly three frozen C4 replicates — C4-S1, C4-S2, C4-S3 — and they
  are equals: none is ever ranked or called "best". Checkpoints are verified
  (size + SHA-256) before EVERY load; the frozen classifier probe is
  verified by MD5 before every load. Any mismatch raises, never silently
  proceeds. V2 episodes run in-process.
- V2.1 ("M1"): three equal-status seeds V21-S0/S1/S2 living in the separate
  frozen ``v21_finalization`` tree. Its top-level ``src`` package collides
  with this repo's, so V2.1 episodes run in a subprocess worker
  (``app/core/v21_worker.py`` via ``app/core/v21_client.py``); the worker
  verifies size + SHA-256 of every artifact before loading it. V2.1 cards
  carry the honest label "development cross-validation 0.920±0.030;
  independent external test not yet measured" — no SOTA claims.

Scientific components are imported, never copied: ``C4_ENV_KWARGS`` from
``src.evaluation.adaptivity_analysis``, ``_md5`` / ``_load_classifier``
from ``src.training.baselines``, ``QNet`` from ``src.models.dqn``.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import torch

from src.evaluation.adaptivity_analysis import C4_ENV_KWARGS
from src.models.dqn import DuelingQNet, QNet
from src.training.baselines import _load_classifier, _md5

from app import __version__
from .schemas import (
    ACTION_NAMES, ACTION_NAMES_V21, AppError, ModelCard, ProvenanceInfo,
    UnknownModelError,
)

# state = [ z_t (512) | g_t (512) | p_t (1) | budget_left (1) | hist (16) ]
STATE_DIM = 512 + 512 + 1 + 1 + 16

CLASSIFIER_PATH = "checkpoints/classifier.pt"
CLASSIFIER_MD5 = "76b468f6c7690f2669bb39de64f77fcd"

_CHECKPOINT_SIZE = 5376401

FROZEN_CONCLUSIONS = (
    "Final TEST evaluation CLOSED (commit fb31953/68d100c)",
    "§14A adaptivity analysis CLOSED — adaptive acquisition not demonstrated",
    "No diagnostic-superiority claim",
)
DISCLAIMER = "Research Prototype — Not for Clinical Diagnostic Use"

# The three frozen C4 replicates. Equals — never ranked, never "best".
V2_DESCRIPTION = (
    "Frozen V2 C4 replicate (frozen TEST 0.825±0.137 (n=21), historical "
    "reference). The three C4 seeds (C4-S1, C4-S2, C4-S3) are equals: they "
    "are presented together, never ranked, and none is 'best'."
)

MODEL_REGISTRY: tuple[ModelCard, ...] = (
    ModelCard(
        model_id="C4-S1",
        training_seed=1,
        checkpoint_episode=3000,
        checkpoint_path="runs/5c_level6/C4_step_high/seed1/checkpoints/"
                        "agent_ep3000.pt",
        checkpoint_size=_CHECKPOINT_SIZE,
        checkpoint_sha256="7dd9c56958226430500f59d3efbb5c7498146a22a3754097"
                          "f4b883ef9f5b7609",
        config=dict(C4_ENV_KWARGS),
        description=V2_DESCRIPTION,
    ),
    ModelCard(
        model_id="C4-S2",
        training_seed=2,
        checkpoint_episode=4500,
        checkpoint_path="runs/5c_level6/C4_step_high/seed2/checkpoints/"
                        "agent_ep4500.pt",
        checkpoint_size=_CHECKPOINT_SIZE,
        checkpoint_sha256="cdd7844517dbfaf9603e8dc8745a347a86cc059af2d05305c"
                          "e32c0bb70c28d00",
        config=dict(C4_ENV_KWARGS),
        description=V2_DESCRIPTION,
    ),
    ModelCard(
        model_id="C4-S3",
        training_seed=3,
        checkpoint_episode=4000,
        checkpoint_path="runs/5c_level6/C4_step_high/seed3/checkpoints/"
                        "agent_ep4000.pt",
        checkpoint_size=_CHECKPOINT_SIZE,
        checkpoint_sha256="b4bc1724324a4f9e29519eb201d156763c291d2d705193223e"
                          "8203677e0479ef",
        config=dict(C4_ENV_KWARGS),
        description=V2_DESCRIPTION,
    ),
)


def repo_root() -> Path:
    """Repository root (this file lives at <root>/app/core/models.py)."""
    return Path(__file__).resolve().parents[2]


# ------------------------------------------------------------- V2.1 ("M1")
# The V2.1 system lives in a SEPARATE frozen tree (v21_finalization) whose
# top-level `src` package collides with this repo's — V2.1 episodes run in a
# subprocess worker (app/core/v21_worker.py), never in this process. The
# pinned hashes below must match app/core/v21_worker.py exactly (the worker
# re-verifies size + SHA-256 before every load inside the child); the test
# suite asserts the two copies agree.
V21_SYSTEM = "v21"
V21_CONFIG_NAME = "M1_fractional"
V21_CONFIG_PATH = "configs/m1_fractional.json"      # v21-root-relative
V21_CHECKPOINT_SIZE = 5374535
V21_EMB_SUBDIR = "embeddings_final"
# Display copy of the V2.1 reward trace keys (the scientific constant lives
# in the v21 tree and cannot be imported here — namespace collision).
V21_COMPONENT_KEYS = ("r_clinical", "r_lesion", "r_evidence", "r_step",
                      "r_revisit", "r_terminal", "r_trunc", "r_invalid")
V21_PROVENANCE = ("v21_finalization commit 40c5e3b; sealed spec "
                  "reports/V21_FINAL_MODEL_SPEC.md")
V21_ACCURACY_LABEL = ("development cross-validation 0.920±0.030 (3-seed "
                      "mean±SD, 83 labeled volumes); independent external "
                      "test not yet measured")
# Frozen M1 configuration identity (configs/m1_fractional.json @ 40c5e3b).
V21_CONFIG = {
    "name": "M1_fractional",
    "env": {
        "fractional": True, "full_mask": False, "state_sel": False,
        "legacy_penalties": True, "phi_terminal_zero": False,
        "w_clinical": 1.0, "w_lesion": 5.0, "beta": 0.05,
        "step_cost": 0.01, "revisit_pen": 0.05, "w_term_q": 1.0,
        "kappa": 0.03, "trunc_pen": 2.0, "invalid_pen": 0.05,
        "gamma": 0.99,
    },
    "agent": {
        "state_dim": 1042, "gamma": 0.99, "double": True, "dueling": True,
        "lr": 1e-4, "batch": 64, "buffer": 50000, "target_sync": 500,
        "eps_start": 1.0, "eps_end": 0.05, "eps_decay": 0.9995,
    },
    "max_steps": 64,
    "seeds": [0, 1, 2],
}


def _v21_description(seed: int) -> str:
    return (
        f"V2.1 'M1' fractional-action model (config {V21_CONFIG_NAME}, "
        f"{V21_CONFIG_PATH}), seed {seed}. Equal-status seed — the three "
        f"V2.1 seeds are presented together, never ranked, none is 'best'. "
        f"Performance label: {V21_ACCURACY_LABEL}. "
        f"Provenance: {V21_PROVENANCE}."
    )


V21_MODEL_REGISTRY: tuple[ModelCard, ...] = (
    ModelCard(
        model_id="V21-S0",
        training_seed=0,
        checkpoint_episode=4100,
        checkpoint_path="results/final_model/seed0/ckpt_best.pt",
        checkpoint_size=V21_CHECKPOINT_SIZE,
        checkpoint_sha256="e0490b642a01720a26f7baf010d6861e8126556072b5b92"
                          "21f0843ec27ac9ffe",
        config=dict(V21_CONFIG),
        system=V21_SYSTEM,
        action_names=ACTION_NAMES_V21,
        component_keys=V21_COMPONENT_KEYS,
        emb_subdir=V21_EMB_SUBDIR,
        description=_v21_description(0),
    ),
    ModelCard(
        model_id="V21-S1",
        training_seed=1,
        checkpoint_episode=3000,
        checkpoint_path="results/final_model/seed1/ckpt_best.pt",
        checkpoint_size=V21_CHECKPOINT_SIZE,
        checkpoint_sha256="84c488a251712c416a0664a07e0fdc53ef02f2c7cd9d5b"
                          "42e1b63ef888e45543",
        config=dict(V21_CONFIG),
        system=V21_SYSTEM,
        action_names=ACTION_NAMES_V21,
        component_keys=V21_COMPONENT_KEYS,
        emb_subdir=V21_EMB_SUBDIR,
        description=_v21_description(1),
    ),
    ModelCard(
        model_id="V21-S2",
        training_seed=2,
        checkpoint_episode=3700,
        checkpoint_path="results/final_model/seed2/ckpt_best.pt",
        checkpoint_size=V21_CHECKPOINT_SIZE,
        checkpoint_sha256="b10006c0f7789726a42c4669a5ec6b563989a2b74d61dd"
                          "83bbbddb32afa78c0f",
        config=dict(V21_CONFIG),
        system=V21_SYSTEM,
        action_names=ACTION_NAMES_V21,
        component_keys=V21_COMPONENT_KEYS,
        emb_subdir=V21_EMB_SUBDIR,
        description=_v21_description(2),
    ),
)


def list_models() -> list[ModelCard]:
    """All frozen replicates of both systems, in registry order."""
    return list(MODEL_REGISTRY) + list(V21_MODEL_REGISTRY)


def all_models() -> list[ModelCard]:
    """Alias for :func:`list_models` (both registries)."""
    return list_models()


def get_model_spec(model_id: str) -> ModelCard:
    """Registry entry for ``model_id``; raises UnknownModelError."""
    for card in list_models():
        if card.model_id == model_id:
            return card
    raise UnknownModelError(
        f"unknown model {model_id!r}; the frozen registries contain exactly: "
        + ", ".join(c.model_id for c in list_models()))


def get_model(model_id: str) -> ModelCard:
    """Alias for :func:`get_model_spec` (both registries)."""
    return get_model_spec(model_id)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _verify_checkpoint(path: Path, size: int, sha256: str, what: str) -> None:
    """Verify size + SHA-256 of a frozen artifact; raise on any mismatch."""
    if not path.is_file():
        raise AppError(f"{what} not found: {path}")
    actual_size = path.stat().st_size
    if actual_size != size:
        raise AppError(
            f"{what} size mismatch: expected {size} bytes, found "
            f"{actual_size} — the frozen artifact is not intact ({path})")
    actual_sha = _sha256(path)
    if actual_sha != sha256:
        raise AppError(
            f"{what} SHA-256 mismatch: expected {sha256}, found "
            f"{actual_sha} — refusing to load an unverified checkpoint "
            f"({path})")


def load_q_network(spec: str | ModelCard):
    """Load one frozen C4 replicate as an eval-mode, frozen, CPU Q-network.

    The checkpoint file is verified (size + SHA-256) before loading, and the
    recorded training episode must match the registry entry. The Q-network
    architecture (plain vs. dueling head) is taken from the checkpoint's
    state-dict keys. Inference only: parameters frozen, network on CPU.
    """
    card = get_model_spec(spec) if isinstance(spec, str) else spec
    if card.system != "v2":
        raise AppError(
            f"{card.model_id} is a V2.1 model: its Q-network lives in the "
            "v21_finalization tree and is loaded only inside the V2.1 "
            "worker process, never in-process")
    path = repo_root() / card.checkpoint_path
    _verify_checkpoint(path, card.checkpoint_size, card.checkpoint_sha256,
                       f"checkpoint for {card.model_id}")
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    episode = int(ckpt.get("episode", -1))
    if episode != card.checkpoint_episode:
        raise AppError(
            f"checkpoint episode mismatch for {card.model_id}: registry "
            f"expects episode {card.checkpoint_episode}, file records "
            f"{episode}")
    state_dict = ckpt["q"]
    # The frozen C4 checkpoints were trained with the dueling head; select
    # the architecture from the state-dict keys rather than assuming one.
    arch = DuelingQNet if "body.0.weight" in state_dict else QNet
    qnet = arch(state_dim=STATE_DIM)
    try:
        qnet.load_state_dict(state_dict)
    except RuntimeError as exc:
        raise AppError(
            f"checkpoint architecture mismatch for {card.model_id}: {exc}") \
            from exc
    qnet.eval()
    for p in qnet.parameters():
        p.requires_grad_(False)
    return qnet


def load_classifier():
    """Load the frozen classifier probe after verifying its MD5 digest."""
    path = repo_root() / CLASSIFIER_PATH
    if not path.is_file():
        raise AppError(f"frozen classifier not found: {path}")
    actual_md5 = _md5(path)
    if actual_md5 != CLASSIFIER_MD5:
        raise AppError(
            f"frozen classifier MD5 mismatch: expected {CLASSIFIER_MD5}, "
            f"found {actual_md5} — refusing to load ({path})")
    return _load_classifier(path)


def get_provenance() -> ProvenanceInfo:
    """Static provenance record for the frozen scientific system."""
    return ProvenanceInfo(
        app_version=__version__,
        protocol_commit="0bbc550",
        implementation_commit="f39fe1d",
        results_commit="68d100c",
        classifier_path=CLASSIFIER_PATH,
        classifier_md5=CLASSIFIER_MD5,
        frozen_conclusions=FROZEN_CONCLUSIONS,
        disclaimer=DISCLAIMER,
    )
