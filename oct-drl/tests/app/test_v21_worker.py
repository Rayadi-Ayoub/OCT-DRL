"""Tests for the V2.1 ("M1") subprocess worker integration.

(a) Unit tests of the JSON-lines protocol against a FAKE child process: a
real subprocess running a tiny stdlib-only Python script that speaks the
worker protocol without torch or the scientific trees. This exercises the
actual pipe/spawn machinery of ``app/core/v21_client.V21Worker``.

(b) A real-worker episode test on one labeled V2.1 pool volume
(v2_split == "val") with V21-S0, SKIPPED when the frozen v21_finalization
tree is absent (OCT_DRL_V21_ROOT unset and the default root missing).
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

import app.core.v21_worker as v21_worker_mod
from app.core import episode as episode_mod
from app.core import models as models_mod
from app.core import v21_client as _v21
from app.core.backend import AppServicesImpl
from app.core.schemas import (
    ACTION_NAMES_V21, AppError, EpisodeResult, VolumeInfo,
)

REPO_ROOT = Path(__file__).resolve().parents[2]

FAKE_WORKER = r"""
import json, sys

def emit(o):
    sys.stdout.write(json.dumps(o) + "\n")
    sys.stdout.flush()

for line in sys.stdin:
    line = line.strip()
    if not line:
        continue
    cmd = json.loads(line)
    op = cmd.get("cmd")
    if op == "init":
        emit({"type": "ready", "n_volumes": 1, "fake": True})
    elif op == "run_episode":
        volume = cmd.get("volume")
        if volume == "BOOM":
            emit({"type": "error", "message": "synthetic failure"})
            continue
        if volume == "CRASH":
            sys.exit(3)  # hard crash mid-episode: no done line
        start = cmd.get("start_pos")
        start = 100 if start is None else start
        for t in range(3):
            emit({"type": "step", "step": {
                "t": t, "action": 4, "action_name": "-1",
                "position": start - t, "reward": -0.01,
                "components": {"r_step": -0.01},
                "q_values": [float(i) for i in range(8)],
                "mask": [True] * 8,
                "revisit": False, "selected_new": t == 1,
                "note": "", "n_slices": 200}})
        emit({"type": "done", "result": {
            "volume_id": volume, "disease": "AMD", "true_label": 0,
            "n_slices": 200, "start_pos": start, "n_steps": 3,
            "visited_indices": [start, start - 1, start - 2],
            "selected_indices": [start - 1],
            "n_unique_visited": 3, "inspection_ratio": 3 / 200,
            "n_selected": 1, "selection_ratio": 1 / 200,
            "n_revisits": 0, "revisit_fraction": 0.0,
            "truncated": False, "invalid_stop": False,
            "termination": "stop", "stop_pos": start - 2,
            "probs": [0.8, 0.2], "predicted_label": 0,
            "forced_at_truncation": False,
            "diagnostic_source": "stop",
            "episode_reward": 1.0, "reward_version": "v3-r12-legacy"}})
    elif op == "shutdown":
        sys.exit(0)
    else:
        emit({"type": "error", "message": "unknown cmd"})
"""


@pytest.fixture()
def fake_worker(tmp_path):
    """A V21Worker whose child runs the stdlib-only fake protocol script."""
    script = tmp_path / "fake_worker.py"
    script.write_text(FAKE_WORKER, encoding="utf-8")

    def fake_popen(cmd, **kwargs):
        # Swap the real worker script for the fake one; keep everything
        # else (cwd/env/pipes/text mode) exactly as the client set it up.
        return subprocess.Popen([cmd[0], "-u", str(script)], **kwargs)

    worker = _v21.V21Worker(root=tmp_path, popen=fake_popen)
    yield worker
    worker.shutdown()


# ------------------------------------------------------- (a) fake protocol
def test_lazy_start_and_init_handshake(fake_worker):
    assert not fake_worker.running
    result = fake_worker.run_episode("V21-S0", "AMD0000")
    assert fake_worker.running
    assert result["volume_id"] == "AMD0000"
    assert result["termination"] == "stop"


def test_run_episode_streams_steps_in_order(fake_worker):
    streamed = []
    result = fake_worker.run_episode("V21-S1", "AMD0000", start_pos=42,
                                     on_step=streamed.append)
    assert [s["t"] for s in streamed] == [0, 1, 2]
    assert all(len(s["q_values"]) == 8 for s in streamed)
    assert all(len(s["mask"]) == 8 for s in streamed)
    assert result["n_steps"] == 3
    assert result["start_pos"] == 42


def test_worker_error_raises_app_error(fake_worker):
    with pytest.raises(AppError, match="synthetic failure"):
        fake_worker.run_episode("V21-S0", "BOOM")
    assert fake_worker.running  # error did not kill the child


def test_crash_raises_and_next_call_restarts(fake_worker):
    with pytest.raises(AppError, match="terminated unexpectedly"):
        fake_worker.run_episode("V21-S0", "CRASH")
    assert not fake_worker.running
    # lazy restart on the next call
    result = fake_worker.run_episode("V21-S0", "AMD0000")
    assert result["termination"] == "stop"


def test_shutdown_terminates_child(fake_worker):
    fake_worker.run_episode("V21-S0", "AMD0000")
    assert fake_worker.running
    fake_worker.shutdown()
    assert not fake_worker.running
    fake_worker.shutdown()  # idempotent


def test_worker_pins_match_models_registry():
    """The standalone worker cannot import app.core.models; its pinned
    artifact table MUST equal the registry's (drift = unverified loads)."""
    for card in models_mod.V21_MODEL_REGISTRY:
        spec = v21_worker_mod.V21_CHECKPOINTS[card.model_id]
        assert spec["seed"] == card.training_seed
        assert spec["episode"] == card.checkpoint_episode
        assert spec["path"] == card.checkpoint_path
        assert spec["size"] == card.checkpoint_size
        assert spec["sha256"] == card.checkpoint_sha256
        assert len(spec["sha256"]) == 64
    probe = v21_worker_mod.V21_PROBE
    assert probe["size"] == 45024205
    assert len(probe["sha256"]) == 64


def test_episode_result_translation(fake_worker):
    """Worker step/result dicts -> TrajectoryStep/EpisodeResult shapes."""
    card = models_mod.get_model_spec("V21-S0")
    volume = VolumeInfo(
        volume_id="AMD0000", dataset_id="builtin-v21", disease="AMD",
        label=0, n_slices=200, has_mask=True, max_burden=None,
        lesion_slices=3, split="val")
    streamed = []
    result = episode_mod.run_episode_v21(
        worker=fake_worker, model=card, volume=volume,
        dataset_id="builtin-v21",
        provenance=models_mod.get_provenance(),
        start_pos=None, on_step=streamed.append)
    assert isinstance(result, EpisodeResult)
    assert result.system == "v21"
    assert result.action_names == ACTION_NAMES_V21
    assert len(result.steps) == 3 == len(streamed)
    assert streamed[0].action_name == "-1"
    assert streamed[1].selected_new is True
    assert result.metrics.n_slices == 200
    assert result.metrics.start_pos == 100  # N // 2 default
    assert result.prediction.probs == (0.8, 0.2)
    assert result.prediction.predicted_name == "AMD"
    assert result.prediction.forced_at_truncation is False
    assert result.selected_indices == (99,)


def test_episode_result_translation_rejects_v2_card(fake_worker):
    card = models_mod.get_model_spec("C4-S1")
    volume = VolumeInfo(
        volume_id="AMD0000", dataset_id="builtin", disease="AMD", label=0,
        n_slices=200, has_mask=True, max_burden=None, lesion_slices=3,
        split="val")
    with pytest.raises(AppError, match="V2.1 model card"):
        episode_mod.run_episode_v21(
            worker=fake_worker, model=card, volume=volume,
            dataset_id="builtin",
            provenance=models_mod.get_provenance())


def test_registry_covers_both_systems():
    ids = [c.model_id for c in models_mod.list_models()]
    assert ids == ["C4-S1", "C4-S2", "C4-S3", "V21-S0", "V21-S1", "V21-S2"]
    assert models_mod.all_models() == models_mod.list_models()
    for mid in ("V21-S0", "V21-S1", "V21-S2"):
        card = models_mod.get_model(mid)
        assert card.system == "v21"
        assert card.action_names == ACTION_NAMES_V21
        assert "r_evidence" in card.component_keys
        assert "r_trunc" in card.component_keys
        assert card.emb_subdir == "embeddings_final"
        assert "0.920±0.030" in card.description
        assert "not yet measured" in card.description
        assert "none is 'best'" in card.description
    with pytest.raises(AppError):
        models_mod.load_q_network("V21-S0")  # V2.1 nets never load in-process


# --------------------------------------------------------- (b) real worker
V21_VAL_VOLUME = "AMD0101"  # labeled pool volume, v2_split == "val"
_V21_AVAILABLE = _v21.v21_available()
needs_v21 = pytest.mark.skipif(
    not _V21_AVAILABLE,
    reason="v21_finalization tree absent (set OCT_DRL_V21_ROOT)")


@needs_v21
def test_builtin_v21_dataset_lists_pool_and_marks_unlabeled():
    services = AppServicesImpl(REPO_ROOT)
    try:
        info = services.get_dataset("builtin-v21")
        assert info.is_builtin and info.origin == "v21-pool"
        volumes = services.list_volumes("builtin-v21")
        labeled = [v for v in volumes if v.label is not None]
        unlabeled = [v for v in volumes if v.label is None]
        assert len(labeled) == 83 and len(unlabeled) == 77
        assert all(v.volume_id.endswith("_unlabeled") for v in unlabeled)
        # unlabeled pool volumes are non-runnable with a clear reason
        with pytest.raises(AppError, match="not runnable"):
            services.run_episode("builtin-v21", unlabeled[0].volume_id,
                                 "V21-S0")
        # V2.1 embeddings are worker-only: never served by the adapter
        with pytest.raises(AppError, match="worker"):
            services.get_embedding("builtin-v21", V21_VAL_VOLUME)
    finally:
        services.shutdown()


@needs_v21
def test_real_worker_episode_v21_s0_deterministic():
    services = AppServicesImpl(REPO_ROOT)
    try:
        streamed = []
        result = services.run_episode("builtin-v21", V21_VAL_VOLUME,
                                      "V21-S0", on_step=streamed.append)
        assert result.system == "v21"
        assert result.model.model_id == "V21-S0"
        assert result.action_names == ACTION_NAMES_V21
        assert len(streamed) == result.metrics.n_steps == len(result.steps)
        assert all(len(s.q_values) == 8 for s in result.steps)
        assert result.metrics.n_slices > 0
        assert result.metrics.termination in ("stop", "truncated")
        # zero-select invariant: prediction None iff nothing selected;
        # truncated-with-selection -> forced prediction flagged
        if result.metrics.n_selected == 0:
            assert result.prediction.probs is None
        elif result.metrics.termination == "truncated":
            assert result.prediction.probs is not None
            assert result.prediction.forced_at_truncation is True
        else:
            assert result.prediction.probs is not None
            assert result.prediction.forced_at_truncation is False
        # determinism (the shutdown above forces a fresh worker process)
        services.shutdown()
        again = services.run_episode("builtin-v21", V21_VAL_VOLUME,
                                     "V21-S0")
        assert result.to_dict() == again.to_dict()
    finally:
        services.shutdown()


@needs_v21
def test_real_worker_unknown_volume_and_bad_start_pos():
    services = AppServicesImpl(REPO_ROOT)
    try:
        with pytest.raises(AppError, match="out of bounds"):
            services.run_episode("builtin-v21", V21_VAL_VOLUME, "V21-S0",
                                 start_pos=-1)
        with pytest.raises(AppError, match="out of bounds"):
            services.run_episode("builtin-v21", V21_VAL_VOLUME, "V21-S0",
                                 start_pos=10 ** 6)
        # unknown to the dataset adapter -> UnknownVolumeError (404 class)
        from app.core.schemas import UnknownVolumeError
        with pytest.raises(UnknownVolumeError):
            services.run_episode("builtin-v21", "NOPE", "V21-S0")
    finally:
        services.shutdown()
