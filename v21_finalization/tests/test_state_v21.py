"""V2.1 state-space tests (protocol G2): 1059-dim state, H_sel/a_sel
channels, and the no-burden-in-observation invariant (protocol section 10).
"""

# COPIED from v21_research/tests/test_state_v21.py @ a046f819b279d83eddf74c3cdcf9c0a8e424888f into v21_finalization
# for the bounded M4 experiment (sealed pre-registration
# reports/V21_FINALIZATION_PREREGISTRATION.md section 9). The
# v21_research original is READ-ONLY; edit only this copy.
import numpy as np
import pytest

from conftest import A_SELECT, EMB_DIM, make_env

D_CORE = 1042  # V2 core: z(512) | g(512) | pos | budget | H_visit(16)
D_V21 = 1059   # + H_sel(16) + a_sel(1)


def test_state_dim_1059(tmpdata):
    emb_dir, csv, z = tmpdata
    env = make_env(emb_dir, csv)
    s, info = env.reset(seed=0, options={"volume_idx": 0})
    assert s.shape == (D_V21,)
    assert env.observation_space.shape == (D_V21,)
    # V2 core channels intact
    assert np.allclose(s[:512], z[env.pos])
    assert np.allclose(s[512:1024], 0.0)
    assert s[1024] == pytest.approx(env.pos / (env.n - 1))
    assert s[1025] == pytest.approx(1.0)
    # new channels zero at reset (no selections yet)
    assert np.allclose(s[1042:1058], 0.0)
    assert s[1058] == 0.0


def test_state_dim_legacy_1042(tmpdata):
    """M0/M1 arms (state_sel=False) keep the V2 1042-dim state."""
    emb_dir, csv, z = tmpdata
    env = make_env(emb_dir, csv, state_sel=False, full_mask=False,
                   legacy_penalties=True, phi_terminal_zero=False)
    s, _ = env.reset(seed=0, options={"volume_idx": 0})
    assert s.shape == (D_CORE,)
    assert env.observation_space.shape == (D_CORE,)


def test_hsel_asel_update_on_select(tmpdata):
    emb_dir, csv, z = tmpdata
    env = make_env(emb_dir, csv)
    env.reset(seed=0, options={"volume_idx": 0})   # pos = 8 (n=16)
    pos = env.pos
    s, *_ = env.step(A_SELECT)
    # a_sel: current position is selected -> 1
    assert s[1058] == 1.0
    # H_sel: single selection -> one bin at 1.0, others 0; normalized
    h_sel = s[1042:1058]
    assert h_sel.sum() == pytest.approx(1.0)
    assert h_sel[int(pos * 16 // env.n)] == pytest.approx(1.0)
    # move away (n=16: -1/16 rounds to -1 at N=16? frac_jump(-1/16,16) = -1)
    env.pos  # movement action 0 = -1/16 -> jump -1 at N=16
    s, *_ = env.step(0)
    assert env.pos == pos - 1
    assert s[1058] == 0.0            # new position not selected
    assert s[1042:1058].sum() == pytest.approx(1.0)   # H_sel persists
    # second select elsewhere -> two bins
    s, *_ = env.step(A_SELECT)
    assert (s[1042:1058] > 0).sum() == 2
    assert s[1042:1058].sum() == pytest.approx(1.0)


def test_observation_independent_of_burden(tmpdata, probe):
    """Ground-truth burden enters ONLY reward/termination metrics, never the
    observation: two envs identical except for a perturbed burden array must
    produce byte-identical state vectors at every step (while the r_lesion
    reward channel DOES see the perturbation)."""
    emb_dir, csv, z = tmpdata
    actions = [A_SELECT, 1, A_SELECT, 1, A_SELECT]  # select, +1/16, select...
    states_runs, lesion_runs = [], []
    for perturb in (False, True):
        env = make_env(emb_dir, csv, probe)
        if perturb:
            env.burden = env.burden * 7 + 3
            env.b_total = float(env.burden.sum())
        states = [env._state()]
        lesions = []
        for a in actions:
            env.step(a)
            states.append(env._state())
            lesions.append(env.reward_history[-1]["components"]["r_lesion"])
        states_runs.append(states)
        lesion_runs.append(lesions)
    for s1, s2 in zip(*states_runs):
        assert np.array_equal(s1, s2)
    # burden DID drive the reward channel (B_v differs -> r_lesion differs)
    assert lesion_runs[0] != pytest.approx(lesion_runs[1])


def test_mask_independent_of_burden(tmpdata):
    """Masks never consult burden either."""
    emb_dir, csv, z = tmpdata
    env = make_env(emb_dir, csv)
    m1 = env.action_mask().copy()
    env.burden = env.burden * 11 + 5
    assert np.array_equal(m1, env.action_mask())
