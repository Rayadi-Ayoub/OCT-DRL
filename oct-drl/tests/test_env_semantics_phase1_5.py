"""Unit tests for the Phase-1.5 corrected OCTNavigationEnv semantics.

Pins the corrected behavior implemented after the Phase-1 SELECT/STOP audit
(reports/01_select_stop_audit.md, not part of the upload):

A. STOP with zero selections is invalid (no termination, no zero-vector
   classification); a valid STOP requires n_selected >= 1.
B. STOP never implicitly selects the current B-scan.
C. Boundary-clipped non-moves cost step_cost only and are not revisits.
D. Truncation is recorded as termination_type="truncated", never as a
   learned STOP, and produces no terminal reward/prediction.
E. Visited vs selected are tracked separately with InspectionRatio and
   SelectionRatio.

The historical V1 suite (tests/test_env_semantics.py) is kept unchanged as
the record of the audited V1 behavior; tests there that pin the corrected
flaws fail BY DESIGN now and are listed in
reports/01_5_environment_correction.md.

Run from repo root:  python -m pytest tests/test_env_semantics_phase1_5.py -v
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


class RecordingClassifier:
    """Wraps VolumeClassifier and records every input it receives."""

    def __init__(self, cls):
        self.cls = cls
        self.inputs = []

    def __call__(self, x):
        self.inputs.append(x.detach().clone())
        return self.cls(x)

    def eval(self):
        self.cls.eval()
        return self


# ------------------------------------------------------- 1-3: empty STOP
def test_reset_then_stop_zero_selection_does_not_terminate(tmpdata):
    """(1) reset -> STOP with zero selections must not end the episode."""
    emb_dir, csv, cls, z = tmpdata
    env = make_env(emb_dir, csv, cls)
    assert env.selected == []
    _, r, term, trunc, info = env.step(A_STOP)
    assert not term
    assert info.get("invalid_stop") is True


def test_zero_selection_stop_cannot_succeed(tmpdata):
    """(2) empty STOP: no terminal reward, no prediction, penalty, budget consumed."""
    emb_dir, csv, cls, z = tmpdata
    env = make_env(emb_dir, csv, cls)
    _, r, term, trunc, info = env.step(A_STOP)
    assert not term
    assert r == pytest.approx(-env.invalid_pen)
    assert "pred" not in info
    assert env.t == 1                       # budget consumed (truncation backstop)
    assert env.episode_reward == pytest.approx(-env.invalid_pen)
    assert env.termination_type != "stop"


def test_zero_vector_shortcut_is_impossible(tmpdata):
    """(3) repeated empty STOPs never yield a terminal classification; the
    classifier is never called on the all-zero pooled vector."""
    emb_dir, csv, cls, z = tmpdata
    rec = RecordingClassifier(cls)
    env = make_env(emb_dir, csv, rec, max_steps=8)
    for _ in range(8):
        _, r, term, trunc, info = env.step(A_STOP)
        assert not term
        assert "pred" not in info
    assert trunc                            # backstopped by truncation
    assert env.termination_type == "truncated"
    assert env.selected == []
    # every classifier call happened on a NON-empty pool (there were none here)
    assert rec.inputs == []


# ------------------------------------------------------- 4-5: valid STOP
def test_select_then_stop_succeeds(tmpdata):
    """(4) n_selected >= 1 makes STOP a valid voluntary termination."""
    emb_dir, csv, cls, z = tmpdata
    env = make_env(emb_dir, csv, cls)
    env.step(A_SELECT)
    _, r, term, trunc, info = env.step(A_STOP)
    assert term and not trunc
    assert info["termination_type"] == "stop"
    assert "pred" in info


def test_stop_does_not_implicitly_select(tmpdata):
    """(5) STOP never adds the current position to the selection."""
    emb_dir, csv, cls, z = tmpdata
    env = make_env(emb_dir, csv, cls)
    p0 = env.pos
    env.step(A_SELECT)               # selects p0
    env.step(A_MOVE["+1"])           # move to p0+1 (not selected)
    _, _, term, _, info = env.step(A_STOP)
    assert term
    assert env.selected == [p0]      # p0+1 was visited but NOT selected
    assert info["n_selected"] == 1
    assert env.pos == p0 + 1


# ------------------------------------------------------- 6: repeated SELECT
def test_repeated_select_behavior(tmpdata):
    """(6) duplicate SELECT: pool unchanged, flat penalty, budget consumed."""
    emb_dir, csv, cls, z = tmpdata
    env = make_env(emb_dir, csv, cls)
    env.step(A_SELECT)
    g_after_first = env.g.copy()
    _, r, *_ = env.step(A_SELECT)
    assert env.selected == [env.pos]
    assert np.allclose(env.g, g_after_first)
    assert r == pytest.approx(-env.revisit_pen)
    assert env.t == 2
    assert env.n_revisits == 0       # duplicate SELECT is not a navigation revisit


# ------------------------------------------------------- 7-9: boundaries
def test_left_boundary_move(tmpdata):
    """(7) moving off the left wall keeps position and costs step_cost only."""
    emb_dir, csv, cls, z = tmpdata
    env = make_env(emb_dir, csv, cls)
    env.pos = 0
    _, r, *_ = env.step(A_MOVE["-32"])
    assert env.pos == 0
    assert r == pytest.approx(-env.step_cost)


def test_right_boundary_move(tmpdata):
    """(8) moving off the right wall keeps position and costs step_cost only."""
    emb_dir, csv, cls, z = tmpdata
    env = make_env(emb_dir, csv, cls)
    env.pos = N_SLICES - 1
    _, r, *_ = env.step(A_MOVE["+32"])
    assert env.pos == N_SLICES - 1
    assert r == pytest.approx(-env.step_cost)


def test_boundary_clip_is_not_a_false_revisit(tmpdata):
    """(9) repeated boundary clamps never accrue revisit penalties/counts."""
    emb_dir, csv, cls, z = tmpdata
    env = make_env(emb_dir, csv, cls)
    env.pos = 0
    env.visited_positions = [0]
    env.unique_visited = {0}
    for _ in range(3):
        _, r, *_ = env.step(A_MOVE["-1"])
        assert r == pytest.approx(-env.step_cost)          # no revisit_pen
    assert env.n_revisits == 0
    assert env.unique_visited == {0}
    assert env.visited_positions == [0]                    # no phantom visits
    assert env.t == 3                                      # budget still consumed


# ------------------------------------------------------- 10-11: truncation
def test_truncation_at_max_steps(tmpdata):
    """(10) reaching max_steps truncates with no terminal reward/prediction."""
    emb_dir, csv, cls, z = tmpdata
    _write_volume(emb_dir, "LONG01", seed=7, n_slices=256)
    pd.DataFrame([{"name": "LONG01", "disease": "AMD", "labeled": True,
                   "label": 0}]).to_csv(csv, index=False)
    env = make_env(emb_dir, csv, cls)
    r_last, term, trunc, info = 0.0, False, False, {}
    for _ in range(64):
        _, r_last, term, trunc, info = env.step(A_MOVE["+1"])
    assert trunc and not term
    assert env.t == 64
    assert env.episode_reward == pytest.approx(-64 * env.step_cost)
    assert r_last == pytest.approx(-env.step_cost)
    assert "pred" not in info


def test_truncation_is_not_learned_stop(tmpdata):
    """(11) truncation is labeled 'truncated', never 'stop'."""
    emb_dir, csv, cls, z = tmpdata
    _write_volume(emb_dir, "LONG01", seed=7, n_slices=256)
    pd.DataFrame([{"name": "LONG01", "disease": "AMD", "labeled": True,
                   "label": 0}]).to_csv(csv, index=False)
    env = make_env(emb_dir, csv, cls)
    info = {}
    for _ in range(64):
        _, _, term, trunc, info = env.step(A_MOVE["+1"])
    assert trunc
    assert info["termination_type"] == "truncated"
    assert info["termination_type"] != "stop"
    # contrast: a voluntary STOP after selecting is labeled 'stop'
    env.reset(seed=0, options={"volume_idx": 0})
    env.step(A_SELECT)
    _, _, term, _, info = env.step(A_STOP)
    assert term and info["termination_type"] == "stop"


# ------------------------------------------------------- 12-15: counters
def test_visited_count(tmpdata):
    """(12) n_visited counts every landing position (reset start + moves)."""
    emb_dir, csv, cls, z = tmpdata
    env = make_env(emb_dir, csv, cls)
    env.step(A_MOVE["+1"])
    env.step(A_MOVE["+1"])
    env.step(A_MOVE["-1"])           # revisit of the start position
    info = env._info()
    assert info["n_visited"] == 4    # start + 3 landings
    assert info["n_visited"] == len(env.visited_positions)


def test_unique_visited_count(tmpdata):
    """(13) unique visited excludes revisits."""
    emb_dir, csv, cls, z = tmpdata
    env = make_env(emb_dir, csv, cls)
    p0 = env.pos
    env.step(A_MOVE["+1"])
    env.step(A_MOVE["-1"])           # back to p0
    info = env._info()
    assert info["n_unique_visited"] == 2
    assert env.unique_visited == {p0, p0 + 1}


def test_selected_count(tmpdata):
    """(14) n_selected counts explicitly selected distinct B-scans."""
    emb_dir, csv, cls, z = tmpdata
    env = make_env(emb_dir, csv, cls)
    env.step(A_SELECT)
    env.step(A_MOVE["+8"])
    env.step(A_SELECT)
    info = env._info()
    assert info["n_selected"] == 2
    assert len(env.selected) == 2


def test_revisit_count(tmpdata):
    """(15) n_revisits counts genuine revisits (landing on a visited slice)."""
    emb_dir, csv, cls, z = tmpdata
    env = make_env(emb_dir, csv, cls)
    env.step(A_MOVE["+1"])
    _, r, *_ = env.step(A_MOVE["-1"])
    assert env.n_revisits == 1
    assert r == pytest.approx(-(env.step_cost + env.revisit_pen))


# ------------------------------------------------------- 16-17: ratios
def test_inspection_ratio(tmpdata):
    """(16) InspectionRatio = n_unique_visited / n_slices (primary efficiency)."""
    emb_dir, csv, cls, z = tmpdata
    env = make_env(emb_dir, csv, cls)
    env.step(A_MOVE["+1"])
    env.step(A_MOVE["+1"])
    env.step(A_MOVE["-1"])           # revisit: ratio must NOT grow
    info = env._info()
    assert info["n_unique_visited"] == 3
    assert info["inspection_ratio"] == pytest.approx(3 / N_SLICES)


def test_selection_ratio(tmpdata):
    """(17) SelectionRatio = n_selected / n_slices (compactness of retained set)."""
    emb_dir, csv, cls, z = tmpdata
    env = make_env(emb_dir, csv, cls)
    env.step(A_SELECT)
    env.step(A_MOVE["+1"])
    env.step(A_SELECT)
    env.step(A_MOVE["+1"])
    env.step(A_MOVE["+1"])           # visited but not selected
    info = env._info()
    assert info["selection_ratio"] == pytest.approx(2 / N_SLICES)
    # visited > selected: the agent inspected more than it retained
    assert info["inspection_ratio"] > info["selection_ratio"]


# ------------------------------------------------------- 18: no empty pool at STOP
def test_classifier_never_receives_empty_selection_at_terminal_stop(tmpdata):
    """(18) every classifier input at a valid terminal STOP comes from
    n_selected >= 1 explicitly selected B-scans (never the zero vector)."""
    emb_dir, csv, cls, z = tmpdata
    rec = RecordingClassifier(cls)
    env = make_env(emb_dir, csv, rec, max_steps=8)
    # episode 1: spam empty STOPs, then select, then STOP
    env.step(A_STOP)
    env.step(A_STOP)
    env.step(A_SELECT)
    _, _, term, _, info = env.step(A_STOP)
    assert term and info["termination_type"] == "stop"
    # episode 2: select twice at distinct positions, then STOP
    env.reset(seed=1, options={"volume_idx": 1})
    env.step(A_SELECT)
    env.step(A_MOVE["+1"])
    env.step(A_SELECT)
    _, _, term, _, info = env.step(A_STOP)
    assert term and info["termination_type"] == "stop"
    # every recorded classifier input is a pooled vector of >=1 selection:
    # non-zero (real embeddings) and produced only at select/terminal stages
    assert len(rec.inputs) > 0
    for x in rec.inputs:
        assert x.shape == (1, EMB_DIM)
        assert torch.any(x != 0), "classifier received the all-zero vector"


# ------------------------------------------------------- 1/23/24: reset, state, actions
def test_reset_state_and_dimensions(tmpdata):
    """(1, 23) reset returns the 1042-D state and clean episode bookkeeping."""
    emb_dir, csv, cls, z = tmpdata
    env = make_env(emb_dir, csv, cls)
    s, info = env.reset(seed=0, options={"volume_idx": 0})
    assert s.shape == (512 + 512 + 1 + 1 + 16,)
    assert s.dtype == np.float32
    assert env.t == 0
    assert env.selected == []
    assert np.all(env.g == 0)
    assert env.pos == N_SLICES // 2
    assert env.visited_positions == [env.pos]
    assert env.unique_visited == {env.pos}
    assert env.n_revisits == 0
    assert env.termination_type is None
    assert env.episode_reward == 0.0
    assert info["label"] == 0


def test_action_space_behavior(tmpdata):
    """(24) 6 moves shift by their exact deltas; SELECT/STOP are distinct."""
    emb_dir, csv, cls, z = tmpdata
    env = make_env(emb_dir, csv, cls)
    p0 = env.pos                       # 8 (middle of 16)
    for name, delta in [("-32", -32), ("-8", -8), ("-1", -1),
                        ("+1", 1), ("+8", 8), ("+32", 32)]:
        env.reset(seed=0, options={"volume_idx": 0})
        env.step(A_MOVE[name])
        expected = int(np.clip(p0 + delta, 0, N_SLICES - 1))
        assert env.pos == expected, f"move {name}: pos={env.pos}, expected {expected}"
    # SELECT retains, STOP (after a selection) terminates; they are separate
    env.reset(seed=0, options={"volume_idx": 0})
    _, _, term, _, _ = env.step(A_SELECT)
    assert not term and env.selected == [env.pos]
    env.step(A_MOVE["+1"])
    _, _, term, _, info = env.step(A_STOP)
    assert term and info["termination_type"] == "stop"
    assert env.pos not in env.selected     # STOP did not select the new position
