"""Unit tests for OCTNavigationEnvV2 (Phase E, amendments 3, 5, 6, 7).

Mirrors tests/test_env_semantics.py style: synthetic embeddings + seeded stub
probes, deterministic, hermetic, fast. Pins the V2 semantics documented in
src/env/oct_navigation_env_v2.py:

  * Amendment 5: STOP terminates / time-limit truncates (flags distinct,
    logged separately); invalid STOP (k=0) does not terminate.
  * Amendment 7: action_mask() blocks exactly the immediate-reversal movement
    (advisory only — step() still executes it).
  * Amendment 3: r_clinical = w_clinical·ℓ_s per-scan signed evidence (exact,
    positive AND negative), accumulated unboundedly with no clamp/running-max
    (cumulative > w_clinical·log 2 ≈ 0.6932 reachable); r_lesion = exact
    γ-aware PBRS w_lesion·(γ·Cov_t − Cov_{t−1}) (identity for γ=0.99 and
    γ=1.0); escalating revisit ∝ prior visits to the target; r_evidence =
    +beta; r_step per action.
  * Amendment 6: truncation carries r_terminal(current evidence) − trunc_pen
    EXACTLY (Pardo-style forced-terminal value, terminated stays False), logs
    a forced classification; terminal = w_term_q·Δlogp − κ·k exactly.
  * Observation stays 1042-dim with no label/mask/burden channel;
    evidence_noise defaults to 0.0.

Run from repo root:  PYTHONPATH=. python -m pytest tests/test_env_v2.py -v
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.env.oct_navigation_env_v2 import (  # noqa: E402
    LOGP_PRIOR, OCTNavigationEnvV2)

N_SLICES = 16
EMB_DIM = 512
A_MOVE = {"-32": 0, "-8": 1, "-1": 2, "+1": 3, "+8": 4, "+32": 5}
A_SELECT, A_STOP = 6, 7


def _write_volume(emb_dir: Path, name: str, burden=0.0, seed: int = 0,
                  n_slices: int = N_SLICES, z: np.ndarray | None = None):
    if z is None:
        rng = np.random.default_rng(seed)
        z = rng.normal(size=(n_slices, EMB_DIM)).astype(np.float32)
    if np.isscalar(burden):
        burden = np.full(n_slices, burden, dtype=np.float32)
    burden = np.asarray(burden, dtype=np.float32)
    torch.save({"emb": torch.from_numpy(z), "burden": torch.from_numpy(burden)},
               emb_dir / f"{name}.emb.pt")
    return z


class AxisProbe(torch.nn.Module):
    """Synthetic frozen probe: 2-class logits [s, -s] where s is coordinate 0
    of the pooled evidence vector. P(true=0) rises with s — a real
    log_softmax-bounded probe (logp <= 0)."""

    def forward(self, z):  # z: (1, 512) probe features
        s = z.reshape(-1, EMB_DIM)[:, 0]
        return torch.stack([s, -s], dim=-1).squeeze(0)  # (2,)

    @staticmethod
    def logp_true(s: float) -> float:
        """log_softmax([s,-s])[0], computed independently of the env."""
        return float(s - np.log(np.exp(s) + np.exp(-s)))


@pytest.fixture()
def tmpdata(tmp_path):
    emb_dir = tmp_path / "emb"
    emb_dir.mkdir()
    # VOL01 (label 0): coordinate 0 encodes evidence quality for AxisProbe;
    # burden concentrated on slices 8 (0.1) and 9 (0.3), B_v = 0.4.
    z = np.zeros((N_SLICES, EMB_DIM), dtype=np.float32)
    z[8, 0] = 1.0     # good scan for label 0
    z[9, 0] = -3.0    # bad scan (dilutes the pool)
    burden = np.zeros(N_SLICES, dtype=np.float32)
    burden[8], burden[9] = 0.1, 0.3
    _write_volume(emb_dir, "VOL01", burden=burden, z=z)
    _write_volume(emb_dir, "VOL02", burden=0.0, seed=1)  # B_v == 0 volume
    rows = [
        {"name": "VOL01", "disease": "AMD", "labeled": True, "label": 0},
        {"name": "VOL02", "disease": "DME", "labeled": True, "label": 1},
    ]
    csv = tmp_path / "split.csv"
    pd.DataFrame(rows).to_csv(csv, index=False)
    cls = AxisProbe().eval()
    for p in cls.parameters():
        p.requires_grad_(False)
    return emb_dir, csv, cls, z


def make_env(emb_dir, csv, cls=None, **kw):
    kw.setdefault("max_steps", 64)
    kw.setdefault("random_start", False)
    env = OCTNavigationEnvV2(emb_dir, csv, classifier=cls, **kw)
    env.reset(seed=0, options={"volume_idx": 0})
    return env


# ============================================================ Amendment 5
def test_stop_terminates_not_truncates(tmpdata):
    emb_dir, csv, cls, z = tmpdata
    env = make_env(emb_dir, csv, cls)
    env.step(A_SELECT)
    _, _, term, trunc, _ = env.step(A_STOP)
    assert term and not trunc                      # flags distinct
    log = env.episode_log()
    assert log["terminated"] and not log["truncated"]   # logged separately
    assert log["termination_type"] == "stop"


def test_time_limit_truncates_not_terminates(tmpdata):
    emb_dir, csv, cls, z = tmpdata
    env = make_env(emb_dir, csv, cls, max_steps=4)
    term = trunc = False
    for _ in range(4):
        _, _, term, trunc, _ = env.step(A_MOVE["+1"])
    assert trunc and not term
    log = env.episode_log()
    assert log["truncated"] and not log["terminated"]
    assert log["termination_type"] == "truncated"


def test_invalid_stop_does_not_terminate(tmpdata):
    """Phase-1.5 fix A kept: STOP with k=0 is an invalid action."""
    emb_dir, csv, cls, z = tmpdata
    env = make_env(emb_dir, csv, cls)
    _, r, term, trunc, info = env.step(A_STOP)
    assert not term and not trunc
    assert info["invalid_stop"]
    assert env.t == 1                       # budget consumed (backstop)
    assert r == pytest.approx(-(env.invalid_pen + env.step_cost))
    comps = env.reward_history[-1]["components"]
    assert comps["r_invalid"] == pytest.approx(-env.invalid_pen)
    assert comps["r_step"] == pytest.approx(-env.step_cost)
    assert env.termination_type is None
    # episode continues normally afterwards
    env.step(A_SELECT)
    _, _, term, _, _ = env.step(A_STOP)
    assert term


def test_duplicate_select_noop(tmpdata):
    emb_dir, csv, cls, z = tmpdata
    env = make_env(emb_dir, csv, cls)
    env.step(A_SELECT)
    g_after = env.g.copy()
    _, r, term, trunc, _ = env.step(A_SELECT)
    assert env.selected == [env.pos]                 # no state change
    assert np.allclose(env.g, g_after)
    assert not term and not trunc
    # V1 semantics kept: FLAT revisit penalty (not escalating), plus step cost
    assert r == pytest.approx(-(env.revisit_pen + env.step_cost))
    comps = env.reward_history[-1]["components"]
    assert comps["r_revisit"] == pytest.approx(-env.revisit_pen)
    assert comps["r_clinical"] == 0.0 and comps["r_lesion"] == 0.0
    assert comps["r_evidence"] == 0.0


# ============================================================ Amendment 7
def test_reversal_mask_blocks_exactly_immediate_reversal(tmpdata):
    emb_dir, csv, cls, z = tmpdata
    env = make_env(emb_dir, csv, cls)
    # at reset there is no t-1 position: nothing masked
    mask = env.action_mask()
    assert mask.shape == (8,) and mask.dtype == bool
    assert mask.all()
    env.step(A_MOVE["+1"])                     # 8 -> 9; reversal is "-1"
    mask = env.action_mask()
    assert not mask[A_MOVE["-1"]]
    assert mask.sum() == 7                     # exactly one action blocked
    assert mask[A_SELECT] and mask[A_STOP]
    # mask is part of every step's info dict
    _, _, _, _, info = env.step(A_MOVE["+1"])  # 9 -> 10; reversal is "-1"
    mask = info["action_mask"]
    assert not mask[A_MOVE["-1"]] and mask.sum() == 7
    # non-reversal moves stay legal, including the other direction
    assert mask[A_MOVE["+1"]] and mask[A_MOVE["+8"]] and mask[A_MOVE["-8"]]


def test_reversal_mask_advisory_not_enforced(tmpdata):
    """The mask is a mechanical safeguard only: step() still executes a
    masked action if the caller ignores it."""
    emb_dir, csv, cls, z = tmpdata
    env = make_env(emb_dir, csv, cls)
    p0 = env.pos
    env.step(A_MOVE["+1"])
    assert not env.action_mask()[A_MOVE["-1"]]
    _, r, *_ = env.step(A_MOVE["-1"])          # ignored mask: still executes
    assert env.pos == p0
    assert r == pytest.approx(-(env.step_cost + env.revisit_pen))  # c_t = 1


# ============================================================ Amendment 3
def test_r_clinical_positive_then_negative(tmpdata):
    """Per-scan signed evidence (spec §1 Term 1): each novel SELECT is
    credited/charged with ITS OWN scan's ℓ_s = log P(true|z_s) − log 0.5 —
    positive for above-chance scans, negative for misleading ones."""
    emb_dir, csv, cls, z = tmpdata
    env = make_env(emb_dir, csv, cls)          # start pos 8 (good scan)
    _, r1, *_ = env.step(A_SELECT)
    c1 = env.reward_history[-1]["components"]["r_clinical"]
    assert c1 == pytest.approx(AxisProbe.logp_true(1.0) - LOGP_PRIOR)
    assert c1 > 0
    env.step(A_MOVE["+1"])                     # -> 9 (bad scan, z[9,0] = -3)
    env.step(A_SELECT)
    c2 = env.reward_history[-1]["components"]["r_clinical"]
    # per-scan EXACTNESS: the pooled logp after this SELECT is
    # logp_true(-1.0) (s = (1 + -3)/2); the V3 channel instead pays the new
    # scan's OWN evidence, logp_true(-3.0) − log 0.5 — a different quantity
    assert c2 == pytest.approx(AxisProbe.logp_true(-3.0) - LOGP_PRIOR)
    assert c2 < 0                              # misleading scans are charged
    assert r1 > 0
    # accumulated as a plain sum: E_2 = ℓ_8 + ℓ_9 exactly
    assert env.clinical_sum == pytest.approx(c1 + c2)
    assert env.episode_log()["clinical_evidence_sum"] == \
        pytest.approx(c1 + c2)


def test_r_clinical_unbounded_cumulative_no_clamp(tmpdata):
    """Non-telescoping (spec §2.2 Claim 1): the cumulative clinical channel is
    a SUM over per-scan evidence, not a difference of a bounded state
    function. With a scripted probe every SELECT adds
    w_clinical·(ℓ_s − log 0.5) > 0, so the cumulative channel exceeds the
    V2-old telescoping bound w_clinical·log 2 ≈ 0.6932 — no synthetic clamp,
    no max(0,·), no running-max anywhere."""
    emb_dir, csv, cls, z = tmpdata
    script = iter([0.0, 0.0, 0.0])       # per-scan logp = 0 (confident true)

    class ScriptedScanEnv(OCTNavigationEnvV2):
        def _logprob_true_scan(self, pos):
            return next(script)

    env = ScriptedScanEnv(emb_dir, csv, classifier=cls, max_steps=64,
                          random_start=False)
    env.reset(seed=0, options={"volume_idx": 0})
    total = 0.0
    for _ in range(3):
        env.step(A_SELECT)
        total += env.reward_history[-1]["components"]["r_clinical"]
        env.step(A_MOVE["+1"])
    per_scan = 0.0 - LOGP_PRIOR                  # ≈ +0.6931 per SELECT
    assert total == pytest.approx(3 * per_scan)  # exact sum, nothing clamped
    assert total > 0.6932                        # V2-old bound exceeded
    assert env.clinical_sum == pytest.approx(total)


def test_r_lesion_equals_pbrs_delta_coverage(tmpdata):
    """γ = 1.0 (default): the exact PBRS form reduces to naive ΔCoverage,
    r_lesion = w_lesion·(Cov(S_t) − Cov(S_{t−1})), Cov = covered/B_v."""
    emb_dir, csv, cls, z = tmpdata
    env = make_env(emb_dir, csv, cls=None, w_lesion=2.0)
    assert env.gamma == 1.0                          # default
    env.step(A_SELECT)                         # slice 8: burden 0.1, B_v 0.4
    l1 = env.reward_history[-1]["components"]["r_lesion"]
    assert l1 == pytest.approx(2.0 * (1.0 * (0.1 / 0.4) - 0.0))
    env.step(A_MOVE["+1"])
    env.step(A_SELECT)                         # slice 9: burden 0.3
    l2 = env.reward_history[-1]["components"]["r_lesion"]
    assert l2 == pytest.approx(2.0 * (1.0 * 1.0 - 0.1 / 0.4))
    assert env.coverage == pytest.approx(1.0)
    # at γ = 1 the potential differences telescope to Φ(S) − Φ(∅)
    assert l1 + l2 == pytest.approx(2.0 * 1.0)


def test_r_lesion_gamma_exact_pbrs(tmpdata):
    """γ-exact PBRS identity (spec §1 Term 3; amendment 4):
    r_lesion(t) = w_lesion·(γ·Cov(S_t) − Cov(S_{t−1})). With γ < 1 the naive
    ΔCoverage form is NOT PBRS-exact — pin the γ-aware values exactly."""
    emb_dir, csv, cls, z = tmpdata
    env = make_env(emb_dir, csv, cls=None, w_lesion=2.0, gamma=0.99)
    env.step(A_SELECT)                         # slice 8: Cov = 0.1/0.4 = 0.25
    l1 = env.reward_history[-1]["components"]["r_lesion"]
    assert l1 == pytest.approx(2.0 * (0.99 * 0.25 - 0.0))
    env.step(A_MOVE["+1"])
    env.step(A_SELECT)                         # slice 9: Cov = 1.0
    l2 = env.reward_history[-1]["components"]["r_lesion"]
    assert l2 == pytest.approx(2.0 * (0.99 * 1.0 - 0.25))
    assert env.coverage == pytest.approx(1.0)
    # γ < 1 breaks the telescoping identity by design (shaping, not value):
    # Σ r_lesion = w·(γ·Cov_final − (1−γ)·Cov_intermediate) ≠ w·Cov_final
    assert l1 + l2 == pytest.approx(2.0 * (0.99 * 1.0 - (1 - 0.99) * 0.25))


def test_r_lesion_zero_when_no_burden(tmpdata):
    emb_dir, csv, cls, z = tmpdata
    env = make_env(emb_dir, csv, cls=None)
    env.reset(seed=0, options={"volume_idx": 1})   # VOL02: B_v == 0
    env.step(A_SELECT)
    comps = env.reward_history[-1]["components"]
    assert comps["r_lesion"] == 0.0
    assert env.coverage is None                      # undefined, never fabricated
    assert env.episode_log()["lesion_coverage"] is None


def test_r_evidence_and_step_cost_on_select(tmpdata):
    emb_dir, csv, cls, z = tmpdata
    env = make_env(emb_dir, csv, cls=None, beta=0.05, step_cost=0.02)
    env.step(A_SELECT)
    comps = env.reward_history[-1]["components"]
    assert comps["r_evidence"] == pytest.approx(0.05)
    assert comps["r_step"] == pytest.approx(-0.02)
    # components sum EXACTLY to the step reward
    assert sum(comps.values()) == pytest.approx(
        env.reward_history[-1]["reward"])


def test_escalating_revisit_scales_with_prior_visits(tmpdata):
    """r_revisit = −revisit_pen · c_t(target), c_t = PRIOR visits this episode."""
    emb_dir, csv, cls, z = tmpdata
    env = make_env(emb_dir, csv, cls=None, step_cost=0.02, revisit_pen=0.05)
    p0 = env.pos
    _, r1, *_ = env.step(A_MOVE["+1"])   # p0+1 fresh: c_t = 0
    assert r1 == pytest.approx(-0.02)
    _, r2, *_ = env.step(A_MOVE["-1"])   # p0: 1 prior visit -> −0.05·1
    assert r2 == pytest.approx(-(0.02 + 0.05 * 1))
    _, r3, *_ = env.step(A_MOVE["+1"])   # p0+1: 1 prior visit
    assert r3 == pytest.approx(-(0.02 + 0.05 * 1))
    _, r4, *_ = env.step(A_MOVE["-1"])   # p0: 2 prior visits -> −0.05·2
    assert r4 == pytest.approx(-(0.02 + 0.05 * 2))
    assert env.n_revisits == 3


def test_boundary_clip_not_a_revisit(tmpdata):
    """Phase-1.5 fix C kept: clipped non-move costs step_cost only."""
    emb_dir, csv, cls, z = tmpdata
    env = make_env(emb_dir, csv, cls=None)
    env.pos = 0                                 # teleport (never "visited")
    _, r, *_ = env.step(A_MOVE["-32"])
    assert env.pos == 0
    assert r == pytest.approx(-env.step_cost)
    assert env.reward_history[-1]["note"] == "boundary_clip"
    assert env.visit_counts[0] == 0            # clipped non-move counts no visit
    assert env.n_revisits == 0


# ============================================================ Amendment 6
def test_truncation_penalty_forced_classification_no_termination(tmpdata):
    emb_dir, csv, cls, z = tmpdata
    env = make_env(emb_dir, csv, cls, max_steps=3, trunc_pen=1.0)
    env.step(A_SELECT)                          # t=1: slice 8, pooled s = 1.0
    _, r_move, *_ = env.step(A_MOVE["+1"])      # t=2
    assert r_move == pytest.approx(-env.step_cost)   # no terminal value yet
    _, r_last, term, trunc, _ = env.step(A_MOVE["+1"])  # t=3 -> truncate
    assert trunc and not term                          # terminated NOT set
    # Pardo-style forced-terminal value: r_terminal(current evidence) paid on
    # the truncating transition, minus trunc_pen — EXACTLY
    r_forced = 1.0 * (AxisProbe.logp_true(1.0) - LOGP_PRIOR) - env.kappa * 1
    comps = env.reward_history[-1]["components"]
    assert comps["r_terminal"] == pytest.approx(r_forced)
    assert comps["r_trunc"] == pytest.approx(-1.0)     # −trunc_pen on THIS transition
    assert r_last == pytest.approx(-env.step_cost + r_forced - 1.0)
    log = env.episode_log()
    forced = log["truncation_forced_classification"]
    assert forced is not None and forced["pred"] in (0, 1)  # forced cls logged
    assert forced["n_selected"] == 1
    assert forced["forced_terminal_reward"] == pytest.approx(r_forced)
    assert forced["logp_final"] == pytest.approx(AxisProbe.logp_true(1.0))
    assert log["prediction"] is None              # no voluntary STOP prediction
    assert sum(comps.values()) == pytest.approx(r_last)


def test_truncation_reward_equals_stop_terminal_minus_trunc_pen(tmpdata):
    """Truncation pays EXACTLY the valid-STOP terminal at the same evidence
    minus P_trunc (spec §1 Term 7): strictly worse than STOPping at the same
    state by exactly trunc_pen, with terminated=False (bootstrap-correct)."""
    emb_dir, csv, cls, z = tmpdata
    # episode A: SELECT slice 8, then valid STOP
    env_stop = make_env(emb_dir, csv, cls, kappa=0.03, trunc_pen=1.0)
    env_stop.step(A_SELECT)
    _, r_stop, term, _, _ = env_stop.step(A_STOP)
    assert term
    # episode B: SELECT slice 8 (same evidence), then move into the time limit
    env_tr = make_env(emb_dir, csv, cls, max_steps=2, kappa=0.03,
                      trunc_pen=1.0)
    env_tr.step(A_SELECT)                            # t=1, same evidence pool
    _, _, term, trunc, _ = env_tr.step(A_MOVE["+1"])  # t=2 -> truncate
    assert trunc and not term
    comps = env_tr.reward_history[-1]["components"]
    assert comps["r_terminal"] == pytest.approx(r_stop)   # same evidence
    assert comps["r_terminal"] + comps["r_trunc"] == \
        pytest.approx(r_stop - 1.0)                       # margin = P_trunc


def test_truncation_penalty_applies_with_empty_evidence(tmpdata):
    """Zero-selection trajectories still get a defined, penalized outcome:
    the forced terminal is 0 by the L(∅) convention, so the truncating
    transition carries exactly −trunc_pen (plus the step's own cost)."""
    emb_dir, csv, cls, z = tmpdata
    env = make_env(emb_dir, csv, cls, max_steps=2)
    env.step(A_MOVE["+1"])
    _, r, term, trunc, _ = env.step(A_MOVE["+1"])
    assert trunc and not term
    comps = env.reward_history[-1]["components"]
    assert comps["r_terminal"] == 0.0                    # k = 0: L(∅)−log0.5 = 0
    assert comps["r_trunc"] == pytest.approx(-env.trunc_pen)
    forced = env.episode_log()["truncation_forced_classification"]
    assert forced["n_selected"] == 0 and forced["pred"] in (0, 1)
    assert forced["forced_terminal_reward"] == 0.0
    assert r == pytest.approx(-env.step_cost - env.trunc_pen)


def test_terminal_exact_formula(tmpdata):
    """r_terminal = w_term_q·(ℓ(S_final) − log 0.5) − κ·k, and nothing else."""
    emb_dir, csv, cls, z = tmpdata
    env = make_env(emb_dir, csv, cls, w_term_q=1.0, kappa=0.03)
    env.step(A_SELECT)                          # slice 8: pooled s = 1.0
    _, r, term, trunc, _ = env.step(A_STOP)
    assert term and not trunc
    expected = 1.0 * (AxisProbe.logp_true(1.0) - LOGP_PRIOR) - 0.03 * 1
    assert r == pytest.approx(expected)
    comps = env.reward_history[-1]["components"]
    assert comps["r_terminal"] == pytest.approx(r)
    assert all(v == 0.0 for k2, v in comps.items() if k2 != "r_terminal")
    # STOP consumes no budget and no step cost (Phase-1.5 kept)
    assert env.t == 1

    env2 = make_env(emb_dir, csv, cls, w_term_q=1.0, kappa=0.03)
    env2.step(A_SELECT)                         # s = 1.0
    env2.step(A_MOVE["-8"])                     # -> 0, z[0,0] = 0
    env2.step(A_SELECT)                         # pooled s = 0.5, k = 2
    _, r2, _, _, _ = env2.step(A_STOP)
    expected2 = AxisProbe.logp_true(0.5) - LOGP_PRIOR - 0.03 * 2
    assert r2 == pytest.approx(expected2)


# ============================================================ observation
def test_observation_1042_no_label_or_mask_channel(tmpdata):
    emb_dir, csv, cls, z = tmpdata
    env = make_env(emb_dir, csv, cls)
    s, info = env.reset(seed=0, options={"volume_idx": 0})
    assert s.shape == (1042,)
    assert env.observation_space.shape == (1042,)
    # state = [z_t | g | pos | budget | hist]: exactly the V1 channels
    assert np.allclose(s[:512], z[env.pos])
    assert np.allclose(s[512:1024], 0.0)        # empty evidence pool
    assert s[1024] == pytest.approx(env.pos / (env.n - 1))
    assert s[1025] == pytest.approx(1.0)        # full budget
    # burden differs per slice but can only enter rewards, never the state:
    # selecting (which reads burden for r_lesion) leaves the z/g channels
    # purely embedding-derived
    env.step(A_SELECT)
    s2, *_ = env.step(A_MOVE["+1"])
    assert np.allclose(s2[:512], z[env.pos])
    assert np.allclose(s2[512:1024], z[8], atol=1e-6)   # g = pooled emb only


def test_evidence_noise_default_zero(tmpdata):
    emb_dir, csv, cls, z = tmpdata
    env = make_env(emb_dir, csv, cls)
    assert env.evidence_noise == 0.0
    # deterministic probe features without noise
    env.step(A_SELECT)
    assert np.allclose(env.probe_feats().numpy().flatten(), env.g, atol=1e-6)


def test_reward_components_sum_to_episode_reward(tmpdata):
    """Canonical component bookkeeping: every episode's components sum to the
    total reward exactly (Phase-5B trace contract kept for V3)."""
    emb_dir, csv, cls, z = tmpdata
    env = make_env(emb_dir, csv, cls)
    env.step(A_SELECT)
    env.step(A_MOVE["+1"])
    env.step(A_SELECT)
    env.step(A_MOVE["-1"])   # escalating revisit
    env.step(A_STOP)
    log = env.episode_log()
    assert sum(log["reward_components"].values()) == \
        pytest.approx(log["total_reward"])
    for entry in log["steps"]:
        assert sum(entry["components"].values()) == \
            pytest.approx(entry["reward"])
