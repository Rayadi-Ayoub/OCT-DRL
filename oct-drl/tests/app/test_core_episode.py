"""Tests for app/core/episode.py.

One real greedy episode of a frozen model on a validation volume
(inference on validation data — explicitly allowed for the app; the sealed
test split is never touched), plus a fully synthetic episode over a
monkeypatched environment.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

import app.core.episode as episode_mod
from app.core import models as models_mod
from app.core.backend import AppServicesImpl
from app.core.schemas import (
    AppError, EpisodeResult, LABEL_NAMES, N_ACTIONS, UnknownModelError,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
VAL_VOLUME = "AMD0803"
MODEL_ID = "C4-S1"


@pytest.fixture(scope="module")
def services() -> AppServicesImpl:
    return AppServicesImpl(REPO_ROOT)


@pytest.fixture(scope="module")
def episode_result(services) -> EpisodeResult:
    return services.run_episode("builtin", VAL_VOLUME, MODEL_ID)


# -------------------------------------------------------------- real run
def test_real_episode_is_deterministic(services, episode_result):
    again = services.run_episode("builtin", VAL_VOLUME, MODEL_ID)
    assert episode_result.to_dict() == again.to_dict()


def test_real_episode_serializes_to_json(services, episode_result):
    """EpisodeResult.to_dict() must be JSON-serializable end to end.

    Guards the export path and the FastAPI episode endpoint against numpy
    scalar leaks (np.float32/np.int64 are not JSON-serializable).
    """
    import json
    payload = json.dumps(episode_result.to_dict())
    assert '"model_id"' in payload


def test_real_episode_structure(services, episode_result):
    r = episode_result
    vol = services.get_volume("builtin", VAL_VOLUME)
    n = vol.n_slices
    m = r.metrics

    assert r.dataset_id == "builtin"
    assert r.volume.volume_id == VAL_VOLUME
    assert r.model.model_id == MODEL_ID
    assert m.n_slices == n
    assert m.start_pos == n // 2 == r.start_pos

    # trajectory consistency
    assert m.n_steps == len(r.steps) > 0
    for s in r.steps:
        assert 0 <= s.action < N_ACTIONS
        assert len(s.q_values) == N_ACTIONS
        assert 0 <= s.position < n
    # on_step callback sees exactly the recorded steps, in order
    seen = []
    services.run_episode("builtin", VAL_VOLUME, MODEL_ID,
                         on_step=seen.append)
    assert [(s.t, s.position) for s in seen] == \
        [(s.t, s.position) for s in r.steps]

    # VISITED != SELECTED: tracked as separate sets
    visited = set(r.visited_indices)
    selected = set(r.selected_indices)
    assert len(r.visited_indices) == len(visited) == m.n_unique_visited
    assert len(r.selected_indices) == len(selected) == m.n_selected
    assert selected <= visited
    assert m.start_pos in visited
    # visit order preserved
    assert r.visited_indices[0] == m.start_pos

    # ratios in [0, 1] and consistent with the traces
    assert 0.0 < m.inspection_ratio <= 1.0
    assert 0.0 <= m.selection_ratio <= 1.0
    assert m.inspection_ratio == pytest.approx(m.n_unique_visited / n)
    assert m.selection_ratio == pytest.approx(m.n_selected / n)
    assert m.n_revisits == sum(s.revisit for s in r.steps)
    assert m.revisit_fraction == pytest.approx(m.n_revisits / m.n_steps)
    assert m.n_selected == sum(s.selected_new for s in r.steps)

    assert m.termination in ("stop", "truncated")
    assert m.truncated == (m.termination == "truncated")
    if m.termination == "stop":
        assert m.stop_pos == r.steps[-1].position
        assert r.steps[-1].action_name == "STOP"
    else:
        assert "truncated" in r.steps[-1].note

    # prediction: classifier softmax over SELECTED evidence, or None
    p = r.prediction
    if p.probs is None:
        assert m.n_selected == 0
        assert p.predicted_label is None and p.correct is None
    else:
        assert len(p.probs) == 2
        assert sum(p.probs) == pytest.approx(1.0)
        assert p.predicted_label == int(np.argmax(p.probs))
        assert p.predicted_name == LABEL_NAMES[p.predicted_label]
        assert p.correct == (p.predicted_label == p.true_label)
    assert p.true_label == vol.label

    # provenance attached
    prov = r.provenance
    assert prov.app_version
    assert prov.protocol_commit == "0bbc550"
    assert prov.results_commit == "68d100c"
    assert "Not for Clinical Diagnostic Use" in prov.disclaimer
    assert any("CLOSED" in c for c in prov.frozen_conclusions)


def test_user_start_pos_override(services):
    r = services.run_episode("builtin", VAL_VOLUME, MODEL_ID, start_pos=7)
    assert r.start_pos == 7 == r.metrics.start_pos
    assert r.visited_indices[0] == 7
    with pytest.raises(AppError):
        services.run_episode("builtin", VAL_VOLUME, MODEL_ID,
                             start_pos=10 ** 6)


def test_unknown_model_raises(services):
    with pytest.raises(UnknownModelError):
        services.run_episode("builtin", VAL_VOLUME, "C4-S9")


def test_registry_and_provenance(services):
    cards = services.list_models()
    assert [c.model_id for c in cards] == \
        ["C4-S1", "C4-S2", "C4-S3", "V21-S0", "V21-S1", "V21-S2"]
    v2 = [c for c in cards if c.system == "v2"]
    assert [c.model_id for c in v2] == ["C4-S1", "C4-S2", "C4-S3"]
    for c in v2:
        assert c.checkpoint_size == 5376401
        assert c.config["reward_version"] == "v2"
        assert c.config["max_steps"] == 64
    v21 = [c for c in cards if c.system == "v21"]
    assert [c.model_id for c in v21] == ["V21-S0", "V21-S1", "V21-S2"]
    for c in v21:
        assert c.checkpoint_size == 5374535
        assert c.config["name"] == "M1_fractional"
        assert c.config["max_steps"] == 64
        assert c.state_dim == 1042
    assert services.get_provenance().classifier_md5 == \
        "76b468f6c7690f2669bb39de64f77fcd"


# ----------------------------------------------------------- synthetic run
class _FakeEnv:
    """Minimal deterministic stand-in for OCTNavigationEnv.

    Depth N != 512 on purpose (exercises actual-depth handling). SELECT
    commits the current position once; STOP with a selection terminates;
    movement walks +1 (clipped); truncation at max_steps.
    """

    def __init__(self, **kwargs):
        self.cls = kwargs.get("classifier")
        self.max_steps = kwargs.get("max_steps", 64)

    def reset(self, seed=None, options=None):
        self.n = 12
        self.pos = int(options["start_pos"])
        self.t = 0
        self.label = 1
        self.g = np.zeros(512, dtype=np.float32)
        self.selected = []
        self.visited_positions = [self.pos]
        self.unique_visited = {self.pos}
        self.n_revisits = 0
        self.reward_history = []
        self.termination_type = None
        self.stop_pos = None
        self.terminated_flag = False
        self.truncated_flag = False
        return np.zeros(models_mod.STATE_DIM, np.float32), {}

    def _trace(self, action, name, reward, components, note=None):
        entry = {"t": self.t, "action": int(action), "action_name": name,
                 "pos": self.pos, "reward": float(reward),
                 "components": dict(components)}
        if note:
            entry["note"] = note
        self.reward_history.append(entry)

    def step(self, action):
        self.t += 1
        terminated = truncated = False
        if action == 6 and self.pos not in self.selected:
            self.selected.append(self.pos)
            self.g = np.ones(512, dtype=np.float32) * len(self.selected)
            self._trace(action, "SELECT", 0.5, {"r_clinical": 0.5})
        elif action == 7 and self.selected:
            terminated = True
            self.terminated_flag = True
            self.termination_type = "stop"
            self.stop_pos = self.pos
            self._trace(action, "STOP", 1.0, {"r_terminal": 1.0})
        elif action == 7:
            self._trace(action, "STOP", -0.05, {"r_invalid": -0.05},
                        note="invalid_stop_empty_selection")
        else:
            new_pos = min(self.n - 1, self.pos + 1)
            revisit = new_pos in self.unique_visited
            if revisit:
                self.n_revisits += 1
            self.pos = new_pos
            self.visited_positions.append(new_pos)
            self.unique_visited.add(new_pos)
            self._trace(action, "+1", -0.02,
                        {"r_step": -0.02,
                         "r_revisit": -0.05 if revisit else 0.0})
        if not terminated and self.t >= self.max_steps:
            truncated = True
            self.truncated_flag = True
            self.termination_type = "truncated"
        return np.zeros(models_mod.STATE_DIM, np.float32), \
            self.reward_history[-1]["reward"], terminated, truncated, {}


def test_synthetic_episode(monkeypatch):
    monkeypatch.setattr(episode_mod, "OCTNavigationEnv", _FakeEnv)
    torch.manual_seed(0)
    qnet = models_mod.QNet(state_dim=models_mod.STATE_DIM).eval()
    card = models_mod.get_model_spec(MODEL_ID)
    services = AppServicesImpl(REPO_ROOT)
    volume = services.get_volume("builtin", VAL_VOLUME)
    result = episode_mod.run_episode(
        emb_dir="unused", split_csv="unused", classifier=None, qnet=qnet,
        model=card, volume=volume, dataset_id="builtin", volume_idx=0,
        provenance=models_mod.get_provenance(), start_pos=3)

    assert result.start_pos == 3
    assert result.visited_indices[0] == 3
    assert result.metrics.n_slices == 12  # actual env depth, not 512
    assert result.metrics.n_steps == len(result.steps)
    assert result.metrics.termination in ("stop", "truncated")
    assert result.metrics.n_revisits == \
        sum(s.revisit for s in result.steps)
    assert result.metrics.n_selected == len(result.selected_indices)
    # no classifier -> zero-select invariant: no fabricated diagnosis
    assert result.prediction.probs is None
    assert result.prediction.predicted_label is None
    assert result.prediction.correct is None
    assert result.prediction.true_label == 1


def test_synthetic_episode_default_start(monkeypatch):
    monkeypatch.setattr(episode_mod, "OCTNavigationEnv", _FakeEnv)
    torch.manual_seed(0)
    qnet = models_mod.QNet(state_dim=models_mod.STATE_DIM).eval()
    card = models_mod.get_model_spec(MODEL_ID)
    services = AppServicesImpl(REPO_ROOT)
    volume = services.get_volume("builtin", VAL_VOLUME)
    result = episode_mod.run_episode(
        emb_dir="unused", split_csv="unused", classifier=None, qnet=qnet,
        model=card, volume=volume, dataset_id="builtin", volume_idx=0,
        provenance=models_mod.get_provenance())
    assert result.start_pos == 6  # N // 2 with N = 12
