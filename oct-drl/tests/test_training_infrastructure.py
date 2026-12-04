"""Phase 5C-B2 tests: reproducible training + validation infrastructure.

Hermetic: synthetic embeddings/CSV fixtures in tmp dirs, scripted fake
policies/classifiers. No real dataset, no real splits, no TEST access, no
model training (the 2-episode micro-run is wiring verification only).

Run from repo root:  python -m pytest tests/test_training_infrastructure.py -q
"""

import json
import random
import subprocess
import sys
from inspect import signature
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.agents.dqn_agent import DQNAgent  # noqa: E402
from src.env.oct_navigation_env import (  # noqa: E402
    E_MIN, OCTNavigationEnv,
)
from src.training.validation import (  # noqa: E402
    build_val_schedule, validate_agent,
)

REPO = Path(__file__).resolve().parent.parent
EMB_DIM = 512
A_SELECT, A_STOP = 6, 7


# ---------------------------------------------------------------- fixtures
def _write_volume(emb_dir: Path, name: str, n_slices: int, burden: float = 0.0):
    z = np.zeros((n_slices, EMB_DIM), dtype=np.float32)
    z[:, 0] = 1.0
    torch.save({"emb": torch.from_numpy(z),
                "burden": torch.full((n_slices,), burden)},
               emb_dir / f"{name}.emb.pt")


@pytest.fixture()
def synth(tmp_path):
    """Synthetic cohort: VOLA(AMD,10 slices), VOLB(DME,7), VOLC(AMD,12).

    Returns (emb_dir, splits_dir) with synthetic train.csv + val.csv.
    """
    emb = tmp_path / "emb"
    emb.mkdir()
    _write_volume(emb, "VOLA", 10)
    _write_volume(emb, "VOLB", 7)
    _write_volume(emb, "VOLC", 12)
    rows = [
        {"name": "VOLA", "disease": "AMD", "labeled": True, "label": 0},
        {"name": "VOLB", "disease": "DME", "labeled": True, "label": 1},
        {"name": "VOLC", "disease": "AMD", "labeled": True, "label": 0},
    ]
    splits = tmp_path / "splits"
    splits.mkdir()
    for name in ("train.csv", "val.csv"):
        pd.DataFrame(rows).to_csv(splits / name, index=False)
    return emb, splits


class Probe(torch.nn.Module):
    """Deterministic classifier stand-in: always predicts class 0 (AMD)."""

    def forward(self, z):
        m = z.reshape(-1, EMB_DIM).mean(0)
        return torch.stack([m[0], torch.zeros_like(m[0])])


class SelectStopQ(torch.nn.Module):
    """Scripted policy: SELECT once, then STOP (per episode, 2 steps)."""

    def __init__(self):
        super().__init__()
        self.calls = 0

    def forward(self, s):
        self.calls += 1
        a = A_SELECT if self.calls % 2 == 1 else A_STOP
        return torch.tensor([[0.0] * a + [1.0] + [0.0] * (7 - a)])


class StopQ(torch.nn.Module):
    """Scripted policy: always STOP -> invalid-stop loop, never SELECTs."""

    def forward(self, s):
        return torch.tensor([[0.0] * 7 + [1.0]])


class FakeAgent:
    def __init__(self, q):
        self.q = q
        self.device = "cpu"
        self.eps = 0.37


def run_harness(synth, agent, max_steps=8, **kw):
    emb, splits = synth
    kw.setdefault("env_kwargs", {"max_steps": max_steps})
    return validate_agent(agent, emb, splits / "val.csv",
                          classifier=Probe(), **kw)


# -------------------------------------- 1. seeded determinism
def _make_seeded_agent(agent_seed, torch_seed=0):
    torch.manual_seed(torch_seed)          # identical init conditions
    return DQNAgent(state_dim=8, batch=4, buffer=100, seed=agent_seed)


def _drive_agent(agent, n_trans=40, n_learn=12):
    rng = np.random.default_rng(99)        # identical synthetic transitions
    states = rng.normal(size=(n_trans, 8)).astype(np.float32)
    for i in range(n_trans):
        a = agent.act(states[i])           # exercises epsilon RNG
        agent.buf.push(states[i], a, 0.5, states[(i + 1) % n_trans], False)
    for _ in range(n_learn):
        agent.learn()                      # exercises replay RNG + optimizer
    return agent


def test_seeded_agent_reproducible():
    a1 = _drive_agent(_make_seeded_agent(7))
    a2 = _drive_agent(_make_seeded_agent(7))
    for p1, p2 in zip(a1.q.state_dict().values(), a2.q.state_dict().values()):
        assert torch.equal(p1, p2)         # identical learned parameters
    assert a1.eps == a2.eps and a1.steps == a2.steps


def test_different_seed_differs():
    a1 = _drive_agent(_make_seeded_agent(7))
    a3 = _drive_agent(_make_seeded_agent(8))
    assert any(not torch.equal(p1, p3)
               for p1, p3 in zip(a1.q.state_dict().values(),
                                 a3.q.state_dict().values()))


# -------------------------------------- 2. legacy seed=None behavior
def test_seed_none_uses_legacy_global_random():
    agent = DQNAgent(state_dim=8, seed=None)
    assert agent.rng_eps is random          # global module, legacy path
    assert agent.buf.rng is random          # replay sampling legacy/global
    buf = DQNAgent(state_dim=8).buf
    from src.agents.dqn_agent import ReplayBuffer
    assert ReplayBuffer(10).rng is random


# -------------------------------------- 3. independent RNG streams
def test_eps_and_buffer_rng_independent():
    a1, a2 = _make_seeded_agent(5), _make_seeded_agent(5)
    for a in (a1, a2):
        for i in range(100):
            a.buf.push(np.zeros(8, dtype=np.float32), 0, 0.0,
                       np.zeros(8, dtype=np.float32), False)
    # consume epsilon draws on a1 only; replay sampling must be unaffected
    for _ in range(50):
        a1.rng_eps.random()
    s1 = a1.buf.sample(4, "cpu")
    s2 = a2.buf.sample(4, "cpu")
    assert torch.equal(s1[1], s2[1])        # same sampled actions
    # consume buffer draws on a2 only; epsilon sequence must be unaffected
    a1, a2 = _make_seeded_agent(5), _make_seeded_agent(5)
    for a in (a1, a2):
        for i in range(100):
            a.buf.push(np.zeros(8, dtype=np.float32), 0, 0.0,
                       np.zeros(8, dtype=np.float32), False)
    a2.buf.sample(4, "cpu")
    assert a1.rng_eps.random() == a2.rng_eps.random()


# -------------------------------------- 4. checkpoint round trip
def test_checkpoint_round_trip(tmp_path):
    agent = _make_seeded_agent(3)
    _drive_agent(agent)
    meta = {"reward_version": "v2", "seed": 3, "note": "round-trip"}
    path = tmp_path / "ck.pt"
    agent.save(path, episode=7, meta=meta)

    raw = torch.load(path, weights_only=True)
    assert isinstance(raw["q"], dict)       # top-level q is a plain state_dict
    assert {"q", "target", "opt", "eps", "steps", "episode", "meta"} \
        <= set(raw.keys())

    fresh = DQNAgent(state_dim=8)
    got_meta = fresh.load(path)
    for p_new, p_old in zip(fresh.q.state_dict().values(),
                            agent.q.state_dict().values()):
        assert torch.equal(p_new, p_old)
    for p_new, p_old in zip(fresh.q_target.state_dict().values(),
                            agent.q_target.state_dict().values()):
        assert torch.equal(p_new, p_old)
    assert fresh.eps == agent.eps and fresh.steps == agent.steps
    assert got_meta == meta
    # optimizer state loadable: state entries restored (non-empty after learn)
    assert len(fresh.opt.state_dict()["state"]) == \
        len(agent.opt.state_dict()["state"]) > 0


# -------------------------------------- 5. historical checkpoint compat
def test_legacy_checkpoint_loads(tmp_path):
    agent = _make_seeded_agent(4)
    legacy = {"q": agent.q.state_dict(), "eps": 0.5, "steps": 123}
    path = tmp_path / "legacy.pt"
    torch.save(legacy, path)

    fresh = DQNAgent(state_dim=8)
    got_meta = fresh.load(path)             # must not fail on missing keys
    for p_new, p_old in zip(fresh.q.state_dict().values(),
                            legacy["q"].values()):
        assert torch.equal(p_new, p_old)
    # target safely synchronized from q per Step-1 design
    for p_t, p_q in zip(fresh.q_target.state_dict().values(),
                        legacy["q"].values()):
        assert torch.equal(p_t, p_q)
    assert fresh.eps == 0.5 and fresh.steps == 123
    assert got_meta == {}                   # empty/default metadata


# -------------------------------------- 6. env explicit start_pos
def _env(synth, random_start=True):
    emb, splits = synth
    return OCTNavigationEnv(emb, splits / "train.csv", classifier=None,
                            random_start=random_start)


def test_start_pos_explicit_and_overrides_random_start(synth):
    for rs in (True, False):
        env = _env(synth, random_start=rs)
        env.reset(seed=0, options={"volume_idx": 1, "start_pos": 4})
        assert env.pos == 4 and env.start_pos == 4   # VOLB depth 7


def test_start_pos_bounds_use_actual_depth(synth):
    env = _env(synth)
    with pytest.raises(ValueError):
        env.reset(seed=0, options={"volume_idx": 1, "start_pos": -1})
    with pytest.raises(ValueError):
        env.reset(seed=0, options={"volume_idx": 1, "start_pos": 7})  # depth 7
    env.reset(seed=0, options={"volume_idx": 2, "start_pos": 11})     # depth 12
    assert env.pos == 11                     # no hardcoded 512/16 assumption


def test_start_pos_absent_historical_branch(synth):
    env = _env(synth, random_start=False)
    env.reset(seed=3, options={"volume_idx": 0})
    assert env.pos == 5                      # center: 10 // 2
    env_r = _env(synth, random_start=True)
    env_r.reset(seed=3, options={"volume_idx": 0})
    first = env_r.pos
    env_r.reset(seed=3, options={"volume_idx": 0})
    assert env_r.pos == first                # seeded random draw reproducible


# -------------------------------------- 7. validation split safety
def test_non_val_splits_rejected_before_read(synth, tmp_path):
    emb, splits = synth
    agent = FakeAgent(SelectStopQ())
    for bad in (splits / "train.csv", tmp_path / "arbitrary.csv"):
        with pytest.raises(ValueError):
            validate_agent(agent, emb, bad, classifier=Probe())
    # nonexistent synthetic test.csv: ValueError (reject), not FileNotFoundError
    with pytest.raises(ValueError):
        validate_agent(agent, emb, tmp_path / "nope" / "test.csv",
                       classifier=Probe())
    # val.csv accepted (runs)
    assert validate_agent(agent, emb, splits / "val.csv",
                          classifier=Probe())["summary"]


# -------------------------------------- 8. schedule determinism
def test_schedule_deterministic_and_depth_bounded():
    depths = [10, 7, 12]
    s1 = build_val_schedule(depths, val_seed=0, restarts=3)
    s2 = build_val_schedule(depths, val_seed=0, restarts=3)
    assert s1 == s2
    s3 = build_val_schedule(depths, val_seed=1, restarts=3)
    assert s1 != s3
    for e in s1:
        assert 0 <= e["start_pos"] < depths[e["volume_idx"]]
    assert len(s1) == 9


# -------------------------------------- 9. enumerates all volumes
def test_validation_enumerates_all_volumes(synth):
    res = run_harness(synth, FakeAgent(SelectStopQ()))
    assert len(res["traces"]) == 3 * 3       # 3 volumes x 3 restarts
    by_vol = {}
    for t in res["traces"]:
        by_vol.setdefault(t["volume_idx"], []).append(t)
    assert sorted(by_vol) == [0, 1, 2]       # every volume, no sampling
    assert all(len(v) == 3 for v in by_vol.values())
    names = {0: "VOLA", 1: "VOLB", 2: "VOLC"}
    for i, ts in by_vol.items():
        assert all(t["volume_id"] == names[i] for t in ts)
        assert all(t["volume_depth"] == d for t, d in
                   zip(ts, [10, 7, 12][i:i + 1] * 3))


# -------------------------------------- 10. 3 restarts -> 1 prediction
def test_volume_level_diagnostic_aggregation(synth):
    emb, splits = synth
    rows = [{"name": "VOLA", "disease": "AMD", "labeled": True, "label": 0},
            {"name": "VOLB", "disease": "DME", "labeled": True, "label": 1}]
    pd.DataFrame(rows).to_csv(splits / "val.csv", index=False)
    res = run_harness(synth, FakeAgent(SelectStopQ()))
    assert len(res["traces"]) == 6           # 2 volumes x 3 restarts
    d = res["summary"]["diagnostic"]
    assert d["n_volumes"] == 2 and d["accuracy_denominator"] == 2
    assert d["diagnostic_complete"] and d["n_evaluable_volumes"] == 2
    # Probe always predicts AMD: VOLA correct, VOLB wrong
    assert d["accuracy"] == pytest.approx(0.5)
    assert d["amd_recall"] == 1.0 and d["dme_recall"] == 0.0
    assert d["pred_amd_count"] == 2 and d["pred_dme_count"] == 0
    vol = res["volumes"][0]
    assert vol["n_valid_diagnostic_restarts"] == 3
    assert vol["volume_pred"] == 0           # one argmax of mean probs
    assert abs(sum(vol["mean_terminal_probs"]) - 1.0) < 1e-5


# -------------------------------------- 11. zero-select invariant
def test_zero_select_truncation_yields_no_prediction(synth):
    res = run_harness(synth, FakeAgent(StopQ()))
    for t in res["traces"]:
        assert t["n_selected"] == 0
        assert t["termination_type"] == "truncated"
        assert t["terminal_probs"] is None and t["terminal_pred"] is None
        assert t["selected_indices"] == []   # no implicit SELECT
        assert set(t["action_sequence"]) == {A_STOP}
    for v in res["volumes"]:
        assert v["n_valid_diagnostic_restarts"] == 0
        assert v["volume_pred"] is None and v["mean_terminal_probs"] is None
    d = res["summary"]["diagnostic"]
    assert d["diagnostic_complete"] is False
    assert d["accuracy"] is None             # never fabricated


# -------------------------------------- 12. frozen rate denominators
def test_frozen_rate_denominators(synth):
    res = run_harness(synth, FakeAgent(StopQ()))
    traces = res["traces"]
    rates = res["summary"]["protocol_rates"]
    exp_invalid = (sum(t["invalid_stop_count"] for t in traces)
                   / sum(t["n_steps"] for t in traces))
    assert rates["invalid_stop_rate"] == pytest.approx(exp_invalid)
    assert rates["invalid_stop_rate"] == pytest.approx(1.0)
    exp_trunc = np.mean([t["termination_type"] == "truncated" for t in traces])
    assert rates["truncation_rate"] == pytest.approx(exp_trunc)
    assert rates["truncation_rate"] == 1.0
    # supplementary volume-level view exists but does not replace the rate
    assert "volume_truncation_fraction_mean" in rates
    res2 = run_harness(synth, FakeAgent(SelectStopQ()))
    assert res2["summary"]["protocol_rates"]["invalid_stop_rate"] == 0.0
    assert res2["summary"]["protocol_rates"]["truncation_rate"] == 0.0


# -------------------------------------- 13. greedy validation
def test_validation_is_greedy_and_eps_untouched(synth):
    torch.manual_seed(0)
    emb, splits = synth
    agent = DQNAgent(state_dim=1042, seed=0)
    agent.eps = 1.0                          # would always explore if used
    r1 = validate_agent(agent, emb, splits / "val.csv", classifier=Probe(),
                        env_kwargs={"max_steps": 8})
    r2 = validate_agent(agent, emb, splits / "val.csv", classifier=Probe(),
                        env_kwargs={"max_steps": 8})
    assert r1["traces"] == r2["traces"]      # pure argmax: fully repeatable
    assert agent.eps == 1.0                  # eps never mutated


# -------------------------------------- 14. training/validation seed separation
def test_validation_seed_separation(synth):
    params = signature(validate_agent).parameters
    assert "seed" not in params and "val_seed" in params
    emb, splits = synth
    # different training agents/seeds -> identical validation schedule
    torch.manual_seed(0)
    a1 = DQNAgent(state_dim=1042, seed=0)
    torch.manual_seed(1)
    a2 = DQNAgent(state_dim=1042, seed=12345)
    s1 = validate_agent(a1, emb, splits / "val.csv", classifier=Probe(),
                        env_kwargs={"max_steps": 8})["schedule"]
    s2 = validate_agent(a2, emb, splits / "val.csv", classifier=Probe(),
                        env_kwargs={"max_steps": 8})["schedule"]
    assert s1 == s2


# -------------------------------------- 15. reward config propagation
def test_reward_config_defaults_and_propagation(synth):
    emb, splits = synth
    env = OCTNavigationEnv(emb, splits / "train.csv", classifier=None)
    assert env.reward_version == "v1"        # default stays historical V1
    assert (env.w_clinical, env.w_lesion, env.step_cost, env.revisit_pen,
            env.w_terminal, env.invalid_pen, env.evidence_noise,
            env.max_steps) == (1.0, 2.0, 0.01, 0.05, 1.0, 0.05, 0.0, 64)
    env2 = OCTNavigationEnv(emb, splits / "train.csv", classifier=None,
                            reward_version="v2")
    assert env2.reward_version == "v2"
    assert E_MIN == 0.2
    assert "e_min" not in signature(OCTNavigationEnv.__init__).parameters


def test_cli_has_no_e_min_tunable():
    out = subprocess.run([sys.executable, "-m", "src.training.train_rl",
                          "--help"], cwd=REPO, capture_output=True, text=True)
    assert out.returncode == 0
    assert "--e-min" not in out.stdout and "--e_min" not in out.stdout


# -------------------------------------- 16. CLI backward compatibility
def test_cli_defaults_and_validate_requirements():
    out = subprocess.run([sys.executable, "-m", "src.training.train_rl",
                          "--help"], cwd=REPO, capture_output=True, text=True)
    assert out.returncode == 0
    assert "default v1 = historical reward" in out.stdout
    assert "None = legacy unseeded" in out.stdout
    assert "--no-validate" in out.stdout     # validation OFF by default
    assert "--out" in out.stdout             # legacy --out remains
    # --validate without --val-split -> parser failure
    r = subprocess.run([sys.executable, "-m", "src.training.train_rl",
                        "--validate"], cwd=REPO, capture_output=True, text=True)
    assert r.returncode != 0 and "--val-split" in r.stderr
    # --validate with val-split but without run-dir -> parser failure
    r = subprocess.run([sys.executable, "-m", "src.training.train_rl",
                        "--validate", "--val-split", "x/val.csv"],
                       cwd=REPO, capture_output=True, text=True)
    assert r.returncode != 0 and "--run-dir" in r.stderr


# -------------------------------------- 17. synthetic micro-run
def test_micro_run_wiring(tmp_path, synth):
    emb, splits = synth
    clf_path = tmp_path / "clf.pt"
    from src.models.classifier import VolumeClassifier
    torch.save({"classifier": VolumeClassifier().state_dict()}, clf_path)
    run_dir = tmp_path / "run"
    cmd = [sys.executable, "-m", "src.training.train_rl",
           "--emb-dir", str(emb), "--splits", str(splits),
           "--classifier", str(clf_path), "--episodes", "2",
           "--max-steps", "8", "--device", "cpu",
           "--reward-version", "v2", "--seed", "0",
           "--validate", "--val-split", str(splits / "val.csv"),
           "--val-seed", "0", "--val-every", "2",
           "--run-dir", str(run_dir)]
    r = subprocess.run(cmd, cwd=REPO, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-2000:]

    cfg = json.loads((run_dir / "run_config.json").read_text())
    assert cfg["reward_version"] == "v2"
    assert cfg["seed"] == 0 and cfg["val_seed"] == 0
    assert cfg["e_min"] == 0.2 and cfg["validate"] is True
    assert cfg["train_split"].endswith("train.csv")
    assert cfg["val_split"].endswith("val.csv")
    assert "test.csv" not in json.dumps(cfg)

    hist = (run_dir / "val_history.jsonl").read_text().strip().splitlines()
    assert len(hist) == 1                    # one validation event (ep 2),
    rec = json.loads(hist[0])                # final reuses it, no duplicate
    assert rec["episode"] == 2 and rec["val_seed"] == 0
    assert rec["n_volumes"] == 3
    assert "diagnostic_complete" in rec

    traces = (run_dir / "val_traces_ep0002.jsonl").read_text() \
        .strip().splitlines()
    assert len(traces) == 9                  # 3 volumes x 3 restarts
    t0 = json.loads(traces[0])
    for key in ("volume_id", "true_label", "restart_id", "start_pos",
                "action_sequence", "selected_indices", "termination_type",
                "terminal_probs", "n_steps", "inspection_ratio",
                "reward_component_totals", "reward_version"):
        assert key in t0
    assert t0["reward_version"] == "v2"

    ck = torch.load(run_dir / "checkpoints" / "agent_final.pt",
                    weights_only=True)
    assert {"q", "eps", "steps", "target", "opt", "episode", "meta"} \
        <= set(ck.keys())
    assert ck["episode"] == 2
    assert ck["meta"]["reward_version"] == "v2"
    assert ck["meta"]["latest_val_summary"] is not None
    assert (run_dir / "checkpoints" / "agent_ep0002.pt").exists()
