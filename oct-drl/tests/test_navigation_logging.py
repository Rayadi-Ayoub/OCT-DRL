"""Phase-2 tests: complete navigation logging (instrumentation only).

Verifies env.episode_log() and src/evaluation/navigation_log.py against
scripted synthetic episodes: trace completeness, visited/selected separation,
counters, ratios, STOP-vs-truncation, variable episode lengths, reward
component sums, JSONL round-trip, and that no empty-selection classification
path exists in the logs.

Run from repo root:  python -m pytest tests/test_navigation_logging.py -v
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.env.oct_navigation_env import (  # noqa: E402
    ACTION_NAMES, A_SELECT, A_STOP, OCTNavigationEnv,
)
from src.evaluation.navigation_log import (  # noqa: E402
    random_policy, read_jsonl, run_episode, run_episodes, write_jsonl,
)
from src.models.classifier import VolumeClassifier  # noqa: E402

N_SLICES = 16
EMB_DIM = 512
A_MOVE = {"-32": 0, "-8": 1, "-1": 2, "+1": 3, "+8": 4, "+32": 5}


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


def test_trace_complete_scripted_episode(tmpdata):
    """Scripted MOVE/SELECT/STOP episode: every log field matches ground truth."""
    emb_dir, csv, cls, z = tmpdata
    env = make_env(emb_dir, csv, cls)
    p0 = env.pos                              # 8
    env.step(A_MOVE["+1"])                    # 9
    env.step(A_SELECT)                        # select 9
    env.step(A_MOVE["+8"])                    # clip? 9+8=17 -> 15 (genuine move)
    env.step(A_SELECT)                        # select 15
    env.step(A_MOVE["-1"])                    # 14
    env.step(A_STOP)
    log = env.episode_log()
    assert log["volume_id"] == "VOL01"
    assert log["disease"] == "AMD" and log["label"] == 0
    assert log["n_slices"] == N_SLICES
    assert log["starting_position"] == p0
    assert log["actions"] == [A_MOVE["+1"], A_SELECT, A_MOVE["+8"],
                              A_SELECT, A_MOVE["-1"], A_STOP]
    assert log["action_names"] == ["+1", "SELECT", "+8", "SELECT", "-1", "STOP"]
    assert log["visited_indices"] == [p0, 9, 15, 14]
    assert log["unique_visited_indices"] == sorted({p0, 9, 15, 14})
    assert log["selected_indices"] == [9, 15]
    assert log["n_steps"] == 5                # STOP consumes no budget
    assert log["n_visited"] == 4
    assert log["n_unique_visited"] == 4
    assert log["n_selected"] == 2
    assert log["n_revisits"] == 0
    assert log["inspection_ratio"] == pytest.approx(4 / N_SLICES)
    assert log["selection_ratio"] == pytest.approx(2 / N_SLICES)
    assert log["termination_type"] == "stop"
    assert log["stop_position"] == 14
    assert log["terminated"] is True and log["truncated"] is False
    assert log["prediction"] is not None
    assert 0.0 <= log["prob_pred"] <= 1.0
    assert 0.0 <= log["prob_correct"] <= 1.0
    assert isinstance(log["correct"], bool)
    # reward bookkeeping: components sum to per-step rewards and to total
    assert len(log["steps"]) == 6
    for entry in log["steps"]:
        assert entry["reward"] == pytest.approx(sum(entry["components"].values()))
    assert sum(e["reward"] for e in log["steps"]) == pytest.approx(log["total_reward"])
    assert sum(log["reward_components"].values()) == pytest.approx(log["total_reward"])


def test_revisits_and_unique_counts_in_log(tmpdata):
    emb_dir, csv, cls, z = tmpdata
    env = make_env(emb_dir, csv, cls)
    p0 = env.pos
    env.step(A_MOVE["+1"])     # p0+1
    env.step(A_MOVE["-1"])     # back to p0 -> revisit
    env.step(A_MOVE["+1"])     # p0+1 again -> revisit
    log = env.episode_log()
    assert log["n_visited"] == 4
    assert log["n_unique_visited"] == 2
    assert log["n_revisits"] == 2
    assert log["visited_indices"] == [p0, p0 + 1, p0, p0 + 1]
    assert log["unique_visited_indices"] == sorted({p0, p0 + 1})
    revisit_pen_total = log["reward_components"]["r_revisit"]
    assert revisit_pen_total == pytest.approx(-2 * env.revisit_pen)


def test_boundary_clip_logged_without_false_revisit(tmpdata):
    emb_dir, csv, cls, z = tmpdata
    env = make_env(emb_dir, csv, cls)
    env.pos = 0
    env.visited_positions = [0]
    env.unique_visited = {0}
    env.step(A_MOVE["-32"])
    log = env.episode_log()
    assert log["n_revisits"] == 0
    assert log["visited_indices"] == [0]
    assert log["steps"][-1]["note"] == "boundary_clip"
    comps = log["steps"][-1]["components"]
    assert comps["r_step"] == pytest.approx(-env.step_cost)
    assert all(comps[k] == 0.0 for k in comps if k != "r_step")


def test_truncation_log_distinguishable_from_stop(tmpdata):
    emb_dir, csv, cls, z = tmpdata
    _write_volume(emb_dir, "LONG01", seed=7, n_slices=256)
    pd.DataFrame([{"name": "LONG01", "disease": "AMD", "labeled": True,
                   "label": 0}]).to_csv(csv, index=False)
    env = make_env(emb_dir, csv, cls, max_steps=8)
    for _ in range(8):
        _, _, term, trunc, _ = env.step(A_MOVE["+1"])
    log = env.episode_log()
    assert trunc
    assert log["termination_type"] == "truncated"
    assert log["truncated"] is True and log["terminated"] is False
    assert log["stop_position"] is None
    assert log["prediction"] is None
    assert log["prob_pred"] is None and log["prob_correct"] is None
    assert log["correct"] is None
    assert log["reward_components"]["r_terminal"] == 0.0  # no terminal on truncation


def test_variable_episode_lengths(tmpdata):
    """Logs are correct for episodes of different lengths."""
    emb_dir, csv, cls, z = tmpdata
    env = make_env(emb_dir, csv, cls)
    env.step(A_SELECT)
    env.step(A_STOP)
    log1 = env.episode_log()
    env.reset(seed=1, options={"volume_idx": 0})
    for _ in range(5):
        env.step(A_MOVE["+1"])
    env.step(A_SELECT)
    env.step(A_MOVE["-1"])
    env.step(A_SELECT)
    env.step(A_STOP)
    log2 = env.episode_log()
    assert log1["n_steps"] == 1 and len(log1["actions"]) == 2
    assert log2["n_steps"] == 8 and len(log2["actions"]) == 9
    assert log2["n_selected"] == 2
    assert log2["selected_indices"] == [13, 12]
    assert log1["selected_indices"] != log2["selected_indices"]


def test_empty_selection_never_produces_prediction(tmpdata):
    """Episode that spams STOP with nothing selected: truncated, no prediction,
    invalid penalties logged, classifier never invoked."""
    emb_dir, csv, cls, z = tmpdata
    calls = []
    orig_forward = cls.forward
    cls.forward = lambda x: (calls.append(x), orig_forward(x))[1]
    env = make_env(emb_dir, csv, cls, max_steps=6)
    for _ in range(6):
        _, _, term, trunc, info = env.step(A_STOP)
    log = env.episode_log()
    assert trunc and log["termination_type"] == "truncated"
    assert log["prediction"] is None
    assert log["n_selected"] == 0
    assert log["reward_components"]["r_invalid"] == pytest.approx(
        -6 * env.invalid_pen)
    assert all(e.get("note") == "invalid_stop_empty_selection"
               for e in log["steps"])
    assert calls == []        # classifier never ran


def test_jsonl_round_trip(tmpdata, tmp_path):
    emb_dir, csv, cls, z = tmpdata
    env = OCTNavigationEnv(emb_dir, csv, classifier=None, max_steps=16,
                           random_start=True)
    rng = np.random.default_rng(0)
    logs = run_episodes(env, random_policy(rng), n_episodes=5, seed=0)
    out = write_jsonl(logs, tmp_path / "log.jsonl")
    lines = out.read_text().strip().split("\n")
    assert len(lines) == 5
    loaded = read_jsonl(out)
    assert loaded == logs     # exact round-trip
    for log in loaded:
        for key in ("volume_id", "label", "starting_position", "actions",
                    "visited_indices", "unique_visited_indices",
                    "selected_indices", "n_steps", "n_visited",
                    "n_unique_visited", "n_selected", "n_revisits",
                    "inspection_ratio", "selection_ratio", "termination_type",
                    "stop_position", "reward_components", "total_reward"):
            assert key in log
        # ratios recomputed from logged indices match logged ratios
        assert log["inspection_ratio"] == pytest.approx(
            len(set(log["visited_indices"])) / log["n_slices"])
        assert log["selection_ratio"] == pytest.approx(
            len(log["selected_indices"]) / log["n_slices"])
        # no episode classified an empty selection
        if log["termination_type"] == "stop":
            assert log["n_selected"] >= 1
        else:
            assert log["prediction"] is None


def test_run_episode_with_random_start_records_true_start(tmpdata):
    emb_dir, csv, cls, z = tmpdata
    env = OCTNavigationEnv(emb_dir, csv, classifier=None, max_steps=4,
                           random_start=True)
    log = run_episode(env, lambda s, e: 3, seed=3, volume_idx=0)
    assert log["starting_position"] == log["visited_indices"][0]
    assert 0 <= log["starting_position"] < log["n_slices"]
    assert log["termination_type"] == "truncated"   # 4 moves, never STOP
