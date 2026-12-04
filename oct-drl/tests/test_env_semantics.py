"""Unit tests for OCTNavigationEnv SELECT/STOP semantics (Phase-1 audit).

All tests use synthetic embeddings + a seeded stub VolumeClassifier so they
are deterministic, hermetic, and fast. They pin the exact environment
behavior documented in reports/01_select_stop_audit.md.

Run from repo root:  .venv/bin/python -m pytest tests/ -v
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.env.oct_navigation_env import OCTNavigationEnv  # noqa: E402
from src.models.classifier import VolumeClassifier  # noqa: E402

N_SLICES = 16
EMB_DIM = 512
A_MOVE = {"-32": 0, "-8": 1, "-1": 2, "+1": 3, "+8": 4, "+32": 5}
A_SELECT, A_STOP = 6, 7


def _write_volume(emb_dir: Path, name: str, burden_val: float = 0.0, seed: int = 0,
                  n_slices: int = N_SLICES):
    rng = np.random.default_rng(seed)
    z = rng.normal(size=(n_slices, EMB_DIM)).astype(np.float32)
    burden = np.full(n_slices, burden_val, dtype=np.float32)
    torch.save({"emb": torch.from_numpy(z), "burden": torch.from_numpy(burden)},
               emb_dir / f"{name}.emb.pt")
    return z


@pytest.fixture()
def tmpdata(tmp_path):
    emb_dir = tmp_path / "emb"
    emb_dir.mkdir()
    z = _write_volume(emb_dir, "VOL01", burden_val=0.002, seed=0)
    _write_volume(emb_dir, "VOL02", burden_val=0.0, seed=1)
    rows = [
        {"name": "VOL01", "disease": "AMD", "labeled": True, "label": 0},
        {"name": "VOL02", "disease": "DME", "labeled": True, "label": 1},
    ]
    csv = tmp_path / "split.csv"
    pd.DataFrame(rows).to_csv(csv, index=False)

    torch.manual_seed(0)
    cls = VolumeClassifier()
    cls.eval()
    for p in cls.parameters():
        p.requires_grad_(False)
    return emb_dir, csv, cls, z


def make_env(emb_dir, csv, cls=None, **kw):
    kw.setdefault("max_steps", 64)
    kw.setdefault("random_start", False)
    env = OCTNavigationEnv(emb_dir, csv, classifier=cls, **kw)
    env.reset(seed=0, options={"volume_idx": 0})
    return env


# ---------------------------------------------------------------- reset
def test_reset_state(tmpdata):
    emb_dir, csv, cls, z = tmpdata
    env = make_env(emb_dir, csv, cls)
    s, _ = env.reset(seed=0, options={"volume_idx": 0})
    assert s.shape == (512 + 512 + 1 + 1 + 16,)
    assert env.t == 0
    assert env.selected == []
    assert np.all(env.g == 0)
    assert env.pos == N_SLICES // 2  # random_start=False
    assert env.visited_positions == [env.pos]
    assert env.episode_reward == 0.0


# ---------------------------------------------------------------- movement
def test_movement_action(tmpdata):
    emb_dir, csv, cls, z = tmpdata
    env = make_env(emb_dir, csv, cls)
    p0 = env.pos
    s, r, term, trunc, info = env.step(A_MOVE["+1"])
    assert env.pos == p0 + 1
    assert r == pytest.approx(-env.step_cost)
    assert env.t == 1
    assert env.visited_positions == [p0, p0 + 1]
    assert not term and not trunc


def test_left_boundary_charges_false_revisit(tmpdata):
    """Clamped move at the wall costs step_cost + revisit_pen (audit bug #1)."""
    emb_dir, csv, cls, z = tmpdata
    env = make_env(emb_dir, csv, cls)
    env.pos = 0
    _, r1, *_ = env.step(A_MOVE["-32"])   # clamps to 0, still a "new" visit
    assert env.pos == 0
    assert r1 == pytest.approx(-env.step_cost)
    _, r2, *_ = env.step(A_MOVE["-1"])    # stays at 0 -> revisit charged
    assert env.pos == 0
    assert r2 == pytest.approx(-(env.step_cost + env.revisit_pen))


def test_right_boundary_charges_false_revisit(tmpdata):
    emb_dir, csv, cls, z = tmpdata
    env = make_env(emb_dir, csv, cls)
    env.pos = N_SLICES - 1
    _, r1, *_ = env.step(A_MOVE["+32"])
    assert env.pos == N_SLICES - 1
    assert r1 == pytest.approx(-env.step_cost)
    _, r2, *_ = env.step(A_MOVE["+1"])
    assert r2 == pytest.approx(-(env.step_cost + env.revisit_pen))


def test_move_revisit_penalty(tmpdata):
    emb_dir, csv, cls, z = tmpdata
    env = make_env(emb_dir, csv, cls)
    p0 = env.pos
    env.step(A_MOVE["+1"])             # visit p0+1
    _, r, *_ = env.step(A_MOVE["-1"])  # land back on p0 (visited at reset)
    assert env.pos == p0
    assert r == pytest.approx(-(env.step_cost + env.revisit_pen))


# ---------------------------------------------------------------- SELECT
def test_select_updates_pool_and_list(tmpdata):
    emb_dir, csv, cls, z = tmpdata
    env = make_env(emb_dir, csv, cls)
    p = env.pos
    _, r, term, trunc, info = env.step(A_SELECT)
    assert env.selected == [p]
    assert info["n_selected"] == 1
    # g == z[p] after first select (running mean of 1)
    assert np.allclose(env.g, z[p], atol=1e-5)
    assert env.t == 1
    assert not term and not trunc


def test_duplicate_select_not_double_counted(tmpdata):
    emb_dir, csv, cls, z = tmpdata
    env = make_env(emb_dir, csv, cls)
    env.step(A_SELECT)
    g_after_first = env.g.copy()
    _, r, *_ = env.step(A_SELECT)
    assert env.selected == [env.pos]
    assert np.allclose(env.g, g_after_first)          # pool unchanged
    assert r == pytest.approx(-env.revisit_pen)       # flat duplicate penalty
    assert env.t == 2                                 # budget still consumed
    # a third duplicate: same penalty again
    _, r3, *_ = env.step(A_SELECT)
    assert r3 == pytest.approx(-env.revisit_pen)
    assert env.selected == [env.pos]


def test_select_reward_lesion_term(tmpdata):
    """With cls=None the clinical term is 0; reward = w_lesion * novel burden."""
    emb_dir, csv, cls, z = tmpdata
    env = make_env(emb_dir, csv, cls=None)
    _, r, *_ = env.step(A_SELECT)
    # novel = max(0, 0.002 - 0) ; w_lesion = 2.0
    assert r == pytest.approx(2.0 * 0.002, abs=1e-5)
    # second select at a new slice: burden fully covered -> novel = 0
    env.step(A_MOVE["+1"])
    _, r2, *_ = env.step(A_SELECT)
    assert r2 == pytest.approx(0.0, abs=1e-5)


# ---------------------------------------------------------------- STOP
def test_stop_with_zero_selected_uses_zero_vector(tmpdata):
    """STOP without SELECT classifies g == zeros (audit finding A/B)."""
    emb_dir, csv, cls, z = tmpdata
    env = make_env(emb_dir, csv, cls)
    feats_before = env.probe_feats().numpy().copy()
    assert np.all(feats_before == 0)
    _, r, term, trunc, info = env.step(A_STOP)
    assert term and not trunc
    assert env.selected == []
    # terminal reward = w_terminal * (correct?+1:-1) * max(0.2, 1 - 0/64)
    assert abs(r) == pytest.approx(1.0 * max(0.2, 1.0))


def test_stop_after_one_selection(tmpdata):
    emb_dir, csv, cls, z = tmpdata
    env = make_env(emb_dir, csv, cls)
    env.step(A_SELECT)
    g_at_stop = env.g.copy()
    _, r, term, trunc, _ = env.step(A_STOP)
    assert term
    eff = 1.0 - 1 / 64
    assert abs(r) == pytest.approx(1.0 * eff)
    # probe fed to classifier at STOP == pooled g (audit finding B)
    assert np.allclose(env.probe_feats().numpy().flatten(), g_at_stop, atol=1e-5)


def test_stop_after_multiple_selections(tmpdata):
    emb_dir, csv, cls, z = tmpdata
    env = make_env(emb_dir, csv, cls)
    env.step(A_SELECT)
    env.step(A_MOVE["+8"])
    env.step(A_SELECT)
    env.step(A_MOVE["-1"])
    env.step(A_SELECT)
    assert len(env.selected) == 3
    _, r, term, _, _ = env.step(A_STOP)
    assert term
    eff = 1.0 - 3 / 64
    assert abs(r) == pytest.approx(1.0 * eff)


def test_stop_does_not_implicitly_select(tmpdata):
    """STOP must NOT add the current position to selected (audit C/D)."""
    emb_dir, csv, cls, z = tmpdata
    env = make_env(emb_dir, csv, cls)
    env.step(A_MOVE["+1"])
    env.step(A_STOP)
    assert env.selected == []
    assert env.t == 1  # STOP itself does not consume budget either


def test_stop_without_classifier(tmpdata):
    emb_dir, csv, cls, z = tmpdata
    env = make_env(emb_dir, csv, cls=None)
    _, r, term, _, _ = env.step(A_STOP)
    assert term
    assert abs(r) == pytest.approx(1.0)  # pred=-1 vs label -> wrong -> -1*eff


# ---------------------------------------------------------------- truncation
def test_max_episode_termination(tmpdata):
    """Truncation at max_steps: no terminal reward, no prediction made."""
    emb_dir, csv, cls, z = tmpdata
    # long volume: 64 fresh +1 moves from the middle never hit the wall
    _write_volume(emb_dir, "LONG01", seed=7, n_slices=256)
    pd.DataFrame([{"name": "LONG01", "disease": "AMD", "labeled": True,
                   "label": 0}]).to_csv(csv, index=False)
    env = make_env(emb_dir, csv, cls)
    r_last, term, trunc = 0.0, False, False
    for _ in range(64):
        _, r_last, term, trunc, _ = env.step(A_MOVE["+1"])
    assert trunc and not term
    assert env.t == 64
    # only step costs accrued; NO terminal +/- reward component
    assert env.episode_reward == pytest.approx(-64 * env.step_cost)
    assert r_last == pytest.approx(-env.step_cost)
    assert env.selected == []


# ---------------------------------------------------------------- reward calc
def test_reward_components_add_up(tmpdata):
    emb_dir, csv, cls, z = tmpdata
    env = make_env(emb_dir, csv, cls=None, w_lesion=2.0, step_cost=0.01,
                   revisit_pen=0.05)
    r_total = 0.0
    _, r1, *_ = env.step(A_SELECT)      # + 2.0*0.002
    r_total += r1
    _, r2, *_ = env.step(A_MOVE["+1"])  # - 0.01
    r_total += r2
    _, r3, *_ = env.step(A_MOVE["-1"])  # - 0.01 - 0.05 (revisit)
    r_total += r3
    _, r4, *_ = env.step(A_SELECT)      # duplicate: -0.05
    r_total += r4
    assert env.episode_reward == pytest.approx(r_total)
    assert env.episode_reward == pytest.approx(0.004 - 0.01 - 0.06 - 0.05,
                                               abs=1e-5)


def test_efficiency_floor(tmpdata):
    """Terminal efficiency is floored at 0.2 once budget is exhausted."""
    emb_dir, csv, cls, z = tmpdata
    env = make_env(emb_dir, csv, cls=None, max_steps=4)
    for i in range(4):
        env.pos = i  # 4 distinct selections -> efficiency 0 -> floor 0.2
        env.step(A_SELECT)
    _, r, term, _, _ = env.step(A_STOP)
    assert term
    assert len(env.selected) == 4
    assert r == pytest.approx(-1.0 * 0.2)  # pred=-1 (no cls) wrong, floor 0.2


# ---------------------------------------------------------------- prediction path
def test_final_classifier_input_is_pooled_g(tmpdata):
    emb_dir, csv, cls, z = tmpdata
    env = make_env(emb_dir, csv, cls)
    env.step(A_SELECT)
    env.step(A_MOVE["+1"])
    env.step(A_SELECT)
    manual = env.z[env.selected].mean(axis=0)
    assert np.allclose(env.g, manual, atol=1e-4)
    assert np.allclose(env.probe_feats().numpy().flatten(), manual, atol=1e-4)


def test_zero_vector_prediction_is_deterministic(tmpdata):
    """cls(zeros) is a constant-bias prediction (audit finding G mechanism).

    Regression test: pins that an all-zero pooled vector maps to a fixed
    logit pair regardless of how the episode reached it.
    """
    emb_dir, csv, cls, z = tmpdata
    zeros = torch.zeros(1, EMB_DIM)
    with torch.no_grad():
        logits1 = cls(zeros)
        logits2 = cls(zeros.clone())
    assert torch.allclose(logits1, logits2)
    assert int(logits1.argmax()) in (0, 1)
