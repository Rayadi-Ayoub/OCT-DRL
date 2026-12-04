"""Phase-5B tests: Reward V2 implementation + anti-reward-hacking pins.

Implements the 15 anti-reward-hacking tests and the component-level numeric
tests specified in reports/05_reward_v2_design.md (sections 11 and 5B
directive 14/15). All tests are hermetic: synthetic embeddings written to a
tmp dir + a deterministic LinearProbe classifier stand-in. No dataset, no
checkpoints, no training.

Run from repo root:  python -m pytest tests/test_reward_v2.py -v
"""

import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.env.oct_navigation_env import (  # noqa: E402
    COMPONENT_KEYS, E_MIN, OCTNavigationEnv,
)

EMB_DIM = 512
A_MOVE = {"-32": 0, "-8": 1, "-1": 2, "+1": 3, "+8": 4, "+32": 5}
A_SELECT, A_STOP = 6, 7
X08 = math.log(4.0)   # softmax([X08, 0])[0] = 0.8 exactly


class LinearProbe(torch.nn.Module):
    """Deterministic binary probe: logits = [scale * mean(z)[0], 0].

    With z[:, 0] = 1 and scale = +ln4, the true-class probability of a
    label-0 volume is exactly 0.8 for any non-empty selection (pooling is a
    mean of identical rows). scale = -ln4 gives p_true = 0.8 for label 1.
    """

    def __init__(self, scale: float):
        super().__init__()
        self.scale = float(scale)

    def forward(self, z):
        m = z.reshape(-1, EMB_DIM).mean(dim=0)
        x = self.scale * m[0]
        return torch.stack([x, torch.zeros_like(x)])


def _write_volume(emb_dir: Path, name: str, burdens, emb0: float = 1.0):
    burdens = np.asarray(burdens, dtype=np.float32)
    z = np.zeros((len(burdens), EMB_DIM), dtype=np.float32)
    z[:, 0] = emb0
    torch.save({"emb": torch.from_numpy(z), "burden": torch.from_numpy(burdens)},
               emb_dir / f"{name}.emb.pt")


@pytest.fixture()
def tmpdata(tmp_path):
    """Labeled AMD01 (B_v=1.0, p_true=0.8), labeled DME01 (B_v=0, p_true=0.8),
    one UNLABELED zero-mask row (must be excluded from episodes), and three
    depth-check volumes (512/350/305 slices)."""
    emb_dir = tmp_path / "emb"
    emb_dir.mkdir()
    _write_volume(emb_dir, "AMD01", [0.0] * 12 + [0.1, 0.2, 0.3, 0.4])
    _write_volume(emb_dir, "DME01", [0.0] * 16)
    _write_volume(emb_dir, "UNL01", [0.0] * 16)
    for n in (512, 350, 305):
        _write_volume(emb_dir, f"DEPTH{n}", [0.001] * n)
    rows = [
        {"name": "AMD01", "disease": "AMD", "labeled": True, "label": 0},
        {"name": "DME01", "disease": "DME", "labeled": True, "label": 1},
        {"name": "UNL01", "disease": "AMD", "labeled": False, "label": 0},
        {"name": "DEPTH512", "disease": "AMD", "labeled": True, "label": 0},
        {"name": "DEPTH350", "disease": "DME", "labeled": True, "label": 1},
        {"name": "DEPTH305", "disease": "DME", "labeled": True, "label": 1},
    ]
    csv = tmp_path / "split.csv"
    pd.DataFrame(rows).to_csv(csv, index=False)
    return emb_dir, csv


def make_env(tmpdata, volume="AMD01", version="v2", cls_scale=X08, **kw):
    emb_dir, csv = tmpdata
    kw.setdefault("max_steps", 64)
    kw.setdefault("random_start", False)
    kw.setdefault("reward_version", version)
    cls = LinearProbe(cls_scale) if cls_scale is not None else None
    env = OCTNavigationEnv(emb_dir, csv, classifier=cls, **kw)
    idx = int(env.df.index[env.df.name == volume][0])
    env.reset(seed=0, options={"volume_idx": idx})
    return env


def _go(env, pos):
    """Teleport helper for scripted scenarios (not an env action)."""
    env.pos = pos


# ================================================================ anti-hacking
# TEST 1 — STOP before any SELECT cannot successfully terminate.
def test_01_stop_before_select_is_invalid(tmpdata):
    env = make_env(tmpdata)
    _, r, term, trunc, info = env.step(A_STOP)
    assert not term and not trunc
    assert env.termination_type is None
    assert r == pytest.approx(-(env.step_cost + env.invalid_pen))  # -lambda-iota
    assert info["invalid_stop"] is True
    assert env.reward_history[-1]["note"] == "invalid_stop_empty_selection"
    assert env.pred is None
    assert env.t == 1                       # budget consumed, episode continues


# TEST 2 — STOP does not implicitly SELECT.
def test_02_stop_does_not_implicitly_select(tmpdata):
    env = make_env(tmpdata)
    env.step(A_SELECT)
    env.step(A_MOVE["+1"])
    _, _, term, _, _ = env.step(A_STOP)
    assert term
    assert len(env.selected) == 1           # the explicit SELECT only
    assert env.pos not in env.selected      # current position NOT added


# TEST 3 — duplicate SELECT cannot earn repeated lesion coverage reward.
def test_03_duplicate_select_no_repeated_lesion_reward(tmpdata):
    env = make_env(tmpdata)
    _go(env, 12)                            # burden 0.1, B_v = 1.0
    env.step(A_SELECT)
    cov_after_first = env.coverage
    _, r2, _, _, _ = env.step(A_SELECT)     # duplicate
    assert r2 == pytest.approx(-(env.step_cost + env.revisit_pen))
    assert env.reward_history[-1]["components"]["r_lesion"] == 0.0
    assert env.reward_history[-1]["components"]["r_clinical"] == 0.0
    assert env.coverage == cov_after_first  # unchanged
    assert len(env.selected) == 1


# TEST 4 — repeated visits do not create positive information reward.
def test_04_repeated_visits_no_positive_reward(tmpdata):
    env = make_env(tmpdata)
    rewards = []
    for _ in range(4):
        rewards.append(env.step(A_MOVE["+1"])[1])
        rewards.append(env.step(A_MOVE["-1"])[1])
    assert all(r < 0 for r in rewards)
    assert env.episode_reward == pytest.approx(sum(rewards))


# TEST 5 — boundary-clipped movement is not counted as a normal revisit.
def test_05_boundary_clip_not_a_revisit(tmpdata):
    env = make_env(tmpdata)
    _go(env, 0)
    _, r, _, _, _ = env.step(A_MOVE["-32"])  # clips to 0
    assert r == pytest.approx(-env.step_cost)          # -lambda only
    assert env.n_revisits == 0
    assert env.reward_history[-1]["note"] == "boundary_clip"
    assert env.reward_history[-1]["components"]["r_revisit"] == 0.0


# TEST 6 — lesion coverage is monotonic non-decreasing.
def test_06_coverage_monotonic_non_decreasing(tmpdata):
    env = make_env(tmpdata)
    covs = []
    for pos in (12, 13, 14, 15):
        _go(env, pos)
        env.step(A_SELECT)
        covs.append(env.coverage)
    assert covs == sorted(covs)
    assert all(c >= 0 for c in covs)


# TEST 7 — lesion coverage never exceeds 1.
def test_07_coverage_never_exceeds_one(tmpdata):
    env = make_env(tmpdata)
    for pos in (12, 13, 14, 15):
        _go(env, pos)
        env.step(A_SELECT)
    assert env.coverage == pytest.approx(1.0)   # all burden covered exactly
    _go(env, 0)                                  # zero-burden slice
    env.step(A_SELECT)
    assert env.coverage == pytest.approx(1.0)   # clipped, never above 1


# TEST 8 — unlabeled volumes cannot produce fake lesion-ground-truth reward.
def test_08_unlabeled_volumes_never_episodes(tmpdata):
    env = make_env(tmpdata)
    assert set(env.df.name) == {"AMD01", "DME01", "DEPTH512",
                                "DEPTH350", "DEPTH305"}
    assert "UNL01" not in set(env.df.name)      # filtered by df[df.labeled]
    # the unlabeled zero-mask volume is unreachable as an episode, so it can
    # never enter lesion-reward logic.


# TEST 9 — mask/burden does not enter the agent observation.
def test_09_burden_not_in_observation(tmpdata, tmp_path):
    # identical embeddings, different burdens -> identical observations
    emb2 = tmp_path / "emb2"
    emb2.mkdir()
    _write_volume(emb2, "ZERO", [0.0] * 16)
    _write_volume(emb2, "RICH", [0.5] * 16)
    csv2 = tmp_path / "split2.csv"
    pd.DataFrame([
        {"name": "ZERO", "disease": "AMD", "labeled": True, "label": 0},
        {"name": "RICH", "disease": "AMD", "labeled": True, "label": 0},
    ]).to_csv(csv2, index=False)
    env = OCTNavigationEnv(emb2, csv2, classifier=None, random_start=False,
                           reward_version="v2")
    s0a, _ = env.reset(seed=0, options={"volume_idx": 0})
    env.step(A_SELECT)
    s1a = env._state()
    env.reset(seed=0, options={"volume_idx": 1})
    s0b = env._state()
    env.step(A_SELECT)
    s1b = env._state()
    assert np.array_equal(s0a, s0b)
    assert np.array_equal(s1a, s1b)   # g/state identical despite burden 0 vs 0.5


# TEST 10 — truncation is different from learned STOP.
def test_10_truncation_distinct_from_stop(tmpdata):
    env = make_env(tmpdata, max_steps=4)
    for _ in range(4):
        _, _, term, trunc, _ = env.step(A_MOVE["+1"])
    assert trunc and not term
    assert env.termination_type == "truncated"
    assert env.pred is None
    assert env.episode_log()["reward_components"]["r_terminal"] == 0.0
    # ...whereas a valid STOP:
    env2 = make_env(tmpdata)
    env2.step(A_SELECT)
    env2.step(A_STOP)
    assert env2.termination_type == "stop"
    assert env2.episode_log()["reward_components"]["r_terminal"] != 0.0


# TEST 11 — excessive wandering accumulates exploration cost.
def test_11_wandering_accumulates_cost(tmpdata):
    env = make_env(tmpdata)                  # pos starts center (8), n=16
    for _ in range(7):
        env.step(A_MOVE["+1"])               # 8 -> 15 (wall), then clipped
    assert env.episode_reward <= -7 * env.step_cost
    assert env.episode_reward == pytest.approx(
        sum(e["reward"] for e in env.reward_history))


# TEST 12 — diagnostically useful zero-burden DME slice earns clinical reward.
def test_12_zero_burden_dme_slice_earns_clinical_reward(tmpdata):
    env = make_env(tmpdata, volume="DME01", cls_scale=-X08)  # p_true(1) = 0.8
    _, r, _, _, _ = env.step(A_SELECT)
    comps = env.reward_history[-1]["components"]
    expected = math.log(0.8) - math.log(0.5)  # = ln 1.6 > 0
    assert comps["r_clinical"] == pytest.approx(expected, abs=1e-5)
    assert comps["r_lesion"] == 0.0           # B_v = 0: no lesion reward
    assert r == pytest.approx(expected - env.step_cost, abs=1e-5)


# TEST 13 — training/tuning/model-selection code never uses the test split.
def test_13_no_test_split_in_training_or_tuning():
    """Executable pin of the binding rule (design sections 7/14), scoped to
    the code paths the rule actually forbids:

    - training code (src/training/) must not reference test.csv;
    - reward-tuning / hyperparameter / model-selection modules (identified
      by filename markers) must not reference test.csv;
    - the training entry point builds its environment from train.csv.

    Evaluation-only scripts (e.g. eval_agent.py) are allowed to reference
    the sealed test split and are deliberately out of scope here. The
    remainder of the rule is process discipline, documented in the
    Phase-5A design: coefficient selection (Phase 5C+, not implemented
    here) may use train+val only; the test split is sealed for final
    evaluation.
    """
    root = Path(__file__).resolve().parent.parent
    training_dir = root / "src" / "training"

    # (1) training code must not use test.csv
    offenders = [
        str(f)
        for f in training_dir.rglob("*.py")
        if "test.csv" in f.read_text(encoding="utf-8")
    ]
    assert offenders == []

    # (2) training entry point uses train.csv
    train_rl = (training_dir / "train_rl.py").read_text(encoding="utf-8")
    assert "train.csv" in train_rl

    # (3) tuning / model-selection modules must not use test.csv
    markers = ("tuning", "hyperparam", "model_selection", "coefficient",
               "grid_search", "sweep")
    candidates = []
    for f in list((root / "src").rglob("*.py")) + list((root / "scripts").rglob("*.py")):
        if f.is_relative_to(training_dir):
            continue
        if any(m in f.name.lower() for m in markers):
            candidates.append(f)
    offenders = [
        str(f) for f in candidates
        if "test.csv" in f.read_text(encoding="utf-8")
    ]
    assert offenders == []


# TEST 14 — B_v = 0 safeguard: r_lesion = 0, no NaN/Inf, coverage undefined.
def test_14_zero_total_burden_safeguard(tmpdata):
    env = make_env(tmpdata, volume="DME01", cls_scale=-X08)
    assert env.b_total == 0.0
    assert env.coverage is None
    for _ in range(3):
        _go(env, 3)
        _, r, _, _, info = env.step(A_SELECT)
        comps = env.reward_history[-1]["components"]
        assert comps["r_lesion"] == 0.0
        assert math.isfinite(r)
        assert info["lesion_coverage"] is None  # "not informative", not 0.0
    env.step(A_STOP)
    log = env.episode_log()
    assert log["lesion_coverage"] is None
    assert math.isfinite(log["total_reward"])


# TEST 15 — InspectionRatio uses actual volume depth, not max_steps.
@pytest.mark.parametrize("n", (512, 350, 305))
def test_15_inspection_ratio_uses_actual_depth(tmpdata, n):
    env = make_env(tmpdata, volume=f"DEPTH{n}")
    assert env.n == n
    env.step(A_MOVE["+1"])
    env.step(A_MOVE["+1"])                    # 3 unique visited
    _, _, _, _, info = env.step(A_SELECT)
    assert info["inspection_ratio"] == pytest.approx(3 / n)
    assert info["inspection_ratio"] != pytest.approx(3 / env.max_steps)
    _, r_term, term, _, _ = env.step(A_STOP)
    assert term
    # terminal factor = max(e_min, 1 - n_unique_visited / N_volume)
    assert abs(r_term) == pytest.approx(max(E_MIN, 1 - 3 / n), abs=1e-5)


# ============================================================ numeric (sec.15)
def test_first_select_baseline_is_log_half(tmpdata):
    """V2: first-SELECT clinical gain = logp_true - log(0.5), exactly."""
    env = make_env(tmpdata)                   # AMD01, p_true = 0.8
    env.step(A_SELECT)
    comps = env.reward_history[-1]["components"]
    assert comps["r_clinical"] == pytest.approx(
        math.log(0.8) - math.log(0.5), abs=1e-5)


def test_v1_baseline_preserved_zero(tmpdata):
    """V1 historical behavior intact: first-SELECT baseline prev_logp = 0.0."""
    env = make_env(tmpdata, version="v1")
    env.step(A_SELECT)
    comps = env.reward_history[-1]["components"]
    assert comps["r_clinical"] == pytest.approx(math.log(0.8) - 0.0, abs=1e-5)


def test_v1_terminal_efficiency_uses_n_selected(tmpdata):
    """V1 historical terminal factor: max(0.2, 1 - n_selected/max_steps)."""
    env = make_env(tmpdata, version="v1")
    env.step(A_SELECT)
    _, r, term, _, _ = env.step(A_STOP)
    assert term
    assert r == pytest.approx(1.0 * max(E_MIN, 1 - 1 / 64), abs=1e-5)


def test_v1_lesion_running_max_preserved(tmpdata):
    """V1 lesion novelty = max(0, burden - running max); V2 = coverage delta."""
    env = make_env(tmpdata, version="v1")
    _go(env, 14)                              # burden 0.3
    env.step(A_SELECT)
    assert env.reward_history[-1]["components"]["r_lesion"] == \
        pytest.approx(2.0 * 0.3)
    _go(env, 13)                              # burden 0.2 < running max
    env.step(A_SELECT)
    assert env.reward_history[-1]["components"]["r_lesion"] == 0.0
    env2 = make_env(tmpdata, version="v2")    # V2: same sequence -> coverage
    _go(env2, 14)
    env2.step(A_SELECT)
    assert env2.reward_history[-1]["components"]["r_lesion"] == \
        pytest.approx(2.0 * 0.3 / 1.0)
    _go(env2, 13)
    env2.step(A_SELECT)
    assert env2.reward_history[-1]["components"]["r_lesion"] == \
        pytest.approx(2.0 * 0.2 / 1.0)        # novel coverage, not max-diff


def test_coverage_delta_exact_synthetic(tmpdata):
    env = make_env(tmpdata)
    _go(env, 12)                              # burden 0.1, B_v = 1.0
    env.step(A_SELECT)
    assert env.coverage == pytest.approx(0.1)
    assert env.reward_history[-1]["components"]["r_lesion"] == \
        pytest.approx(2.0 * 0.1)
    _go(env, 15)                              # burden 0.4
    env.step(A_SELECT)
    assert env.coverage == pytest.approx(0.5)


def test_components_sum_equals_step_reward(tmpdata):
    """Every traced step: sum of canonical components == returned reward."""
    env = make_env(tmpdata)
    _go(env, 0)
    env.step(A_MOVE["-1"])                    # boundary clip
    env.step(A_MOVE["+1"])
    env.step(A_MOVE["-1"])                    # revisit
    env.step(A_STOP)                          # invalid (empty selection)
    _go(env, 12)
    env.step(A_SELECT)                        # clinical + lesion + step
    env.step(A_SELECT)                        # duplicate: step + revisit
    env.step(A_STOP)                          # terminal
    for entry in env.reward_history:
        assert set(entry["components"]) == set(COMPONENT_KEYS)
        assert sum(entry["components"].values()) == \
            pytest.approx(entry["reward"], abs=1e-6)
    assert env.episode_reward == pytest.approx(
        sum(e["reward"] for e in env.reward_history))
    log = env.episode_log()
    assert sum(log["reward_components"].values()) == \
        pytest.approx(log["total_reward"])


def test_rewards_finite_and_ranges(tmpdata):
    env = make_env(tmpdata)
    rng = np.random.default_rng(0)
    for _ in range(30):
        _, r, term, trunc, _ = env.step(int(rng.integers(0, 8)))
        assert math.isfinite(r)
        if term or trunc:
            break
    for entry in env.reward_history:
        c = entry["components"]
        assert all(math.isfinite(v) for v in c.values())
        assert c["r_step"] in (0.0, -env.step_cost)
        assert c["r_revisit"] in (0.0, -env.revisit_pen)
        assert c["r_invalid"] in (0.0, -env.invalid_pen)
        assert 0.0 <= c["r_lesion"] <= env.w_lesion
        assert abs(c["r_terminal"]) <= env.w_terminal + 1e-6


def test_clinical_logp_numerically_stable(tmpdata):
    """Extreme logits: log_softmax path stays finite, no clamping needed."""
    env = make_env(tmpdata, cls_scale=1e4)
    _, r, _, _, _ = env.step(A_SELECT)
    assert math.isfinite(r)
    comps = env.reward_history[-1]["components"]
    # p_true ~ 1 -> logp ~ 0 -> gain = 0 - log(0.5) = log 2
    assert comps["r_clinical"] == pytest.approx(math.log(2.0), abs=1e-3)


def test_invalid_reward_version_raises(tmpdata):
    emb_dir, csv = tmpdata
    with pytest.raises(ValueError):
        OCTNavigationEnv(emb_dir, csv, reward_version="v3")


def test_v1_default_and_reported_in_log(tmpdata):
    """reward_version defaults to v1 (historical) and is logged."""
    emb_dir, csv = tmpdata
    env = OCTNavigationEnv(emb_dir, csv, classifier=None, random_start=False)
    env.reset(seed=0, options={"volume_idx": 0})
    assert env.reward_version == "v1"
    assert env.episode_log()["reward_version"] == "v1"
    env2 = make_env(tmpdata)                  # v2 via helper
    env2.step(A_SELECT)
    assert env2.episode_log()["reward_version"] == "v2"
