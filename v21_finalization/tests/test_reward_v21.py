"""V2.1 reward R12.1 + termination-semantics tests (protocol G1, F3, C7).

Pins against the frozen R12 structure (frozen repo tests/test_env_v2.py
expectations carried over) plus the R12.1 corrections:
  * Phi(terminal) = 0 on BOTH the STOP path and the truncation forced-
    terminal path (potential accounting: at gamma=1 the lesion channel sums
    to EXACTLY 0 over the episode; the closing term -w_lesion*Cov(S_final)
    is carried on the terminal transition).
  * truncation = terminal(at same evidence) - P_trunc exactly, terminated
    stays False (Pardo forced-terminal), forced classification logged.
  * terminated != truncated at max_steps; invalid STOP / duplicate SELECT
    have NO penalty branches in R12.1 (masked + refused; see
    test_masking_v21.py).
  * reward coefficients configurable via constructor kwargs; defaults are
    the pinned R12 values.
"""

# COPIED from v21_research/tests/test_reward_v21.py @ a046f819b279d83eddf74c3cdcf9c0a8e424888f into v21_finalization
# for the bounded M4 experiment (sealed pre-registration
# reports/V21_FINALIZATION_PREREGISTRATION.md section 9). The
# v21_research original is READ-ONLY; edit only this copy.
import numpy as np
import pytest

from src.env.oct_navigation_env_v21 import LOGP_PRIOR

from conftest import A_SELECT, A_STOP, AxisProbe, make_env

# fractional action indices: 0=-1/16 1=+1/16 2=-1/64 3=+1/64 4=-1 5=+1
A_PLUS = 1   # +1/16 -> jump +1 at N=16


def test_defaults_are_r12(tmpdata):
    emb_dir, csv, z = tmpdata
    env = make_env(emb_dir, csv)
    assert (env.w_clinical, env.w_lesion, env.beta, env.step_cost,
            env.revisit_pen, env.w_term_q, env.kappa, env.trunc_pen,
            env.invalid_pen, env.gamma, env.max_steps) == \
        (1.0, 5.0, 0.05, 0.01, 0.05, 1.0, 0.03, 2.0, 0.05, 0.99, 64)
    assert env.reward_version == "r12.1"


def test_coefficients_configurable(tmpdata):
    emb_dir, csv, z = tmpdata
    env = make_env(emb_dir, csv, w_lesion=2.0, step_cost=0.005,
                   revisit_pen=0.07, kappa=0.05, trunc_pen=1.0,
                   w_clinical=0.5)
    assert env.w_lesion == 2.0 and env.step_cost == 0.005
    assert env.revisit_pen == 0.07 and env.kappa == 0.05
    assert env.trunc_pen == 1.0 and env.w_clinical == 0.5


def test_r_clinical_per_scan_signed(tmpdata, probe):
    emb_dir, csv, z = tmpdata
    env = make_env(emb_dir, csv, probe)
    env.step(A_SELECT)                       # pos 8: good scan (z[8,0]=+1)
    c1 = env.reward_history[-1]["components"]["r_clinical"]
    assert c1 == pytest.approx(AxisProbe.logp_true(1.0) - LOGP_PRIOR)
    assert c1 > 0
    env.step(A_PLUS)                         # -> 9: misleading (z[9,0]=-3)
    env.step(A_SELECT)
    c2 = env.reward_history[-1]["components"]["r_clinical"]
    assert c2 == pytest.approx(AxisProbe.logp_true(-3.0) - LOGP_PRIOR)
    assert c2 < 0
    assert env.clinical_sum == pytest.approx(c1 + c2)


def test_r_lesion_gamma_exact_pbrs(tmpdata):
    emb_dir, csv, z = tmpdata
    env = make_env(emb_dir, csv, w_lesion=5.0, gamma=0.99)
    env.step(A_SELECT)                       # slice 8: Cov = 0.1/0.4 = 0.25
    l1 = env.reward_history[-1]["components"]["r_lesion"]
    assert l1 == pytest.approx(5.0 * (0.99 * 0.25 - 0.0))
    env.step(A_PLUS)
    env.step(A_SELECT)                       # slice 9: Cov = 1.0
    l2 = env.reward_history[-1]["components"]["r_lesion"]
    assert l2 == pytest.approx(5.0 * (0.99 * 1.0 - 0.25))
    assert env.coverage == pytest.approx(1.0)


def test_phi_terminal_zero_on_stop(tmpdata):
    """C7: the STOP transition closes the PBRS account — it carries
    -w_lesion*Cov(S_final), so at gamma=1 the lesion channel telescopes to
    EXACTLY 0 over the episode (policy-invariant shaping)."""
    emb_dir, csv, z = tmpdata
    env = make_env(emb_dir, csv, w_lesion=5.0, gamma=1.0)
    env.step(A_SELECT)                       # Cov = 0.25
    env.step(A_PLUS)
    env.step(A_SELECT)                       # Cov = 1.0
    _, _, term, trunc, _ = env.step(A_STOP)
    assert term and not trunc
    stop = env.reward_history[-1]
    assert stop["components"]["r_lesion"] == pytest.approx(-5.0 * 1.0)
    lesion_total = sum(s["components"]["r_lesion"]
                       for s in env.reward_history)
    assert lesion_total == pytest.approx(0.0, abs=1e-9)   # closed account


def test_phi_terminal_zero_on_truncation(tmpdata):
    """C7: the truncation forced-terminal path zeroes the potential exactly
    like the STOP path (else PBRS invariance is void)."""
    emb_dir, csv, z = tmpdata
    env = make_env(emb_dir, csv, w_lesion=5.0, gamma=1.0, max_steps=3)
    env.step(A_SELECT)                       # t=1, Cov = 0.25
    env.step(A_PLUS)                         # t=2
    _, _, term, trunc, _ = env.step(A_PLUS)  # t=3 -> truncate
    assert trunc and not term
    last = env.reward_history[-1]
    assert last["components"]["r_lesion"] == pytest.approx(-5.0 * 0.25)
    lesion_total = sum(s["components"]["r_lesion"]
                       for s in env.reward_history)
    assert lesion_total == pytest.approx(0.0, abs=1e-9)
    tf = env.episode_log()["truncation_forced_classification"]
    assert tf["phi_terminal_closing"] == pytest.approx(-5.0 * 0.25)


def test_terminal_formula_stop(tmpdata, probe):
    """r_terminal = w_term_q*(L(S_final) - log 0.5) - kappa*k, plus (R12.1)
    the Phi-closing term; STOP consumes no budget."""
    emb_dir, csv, z = tmpdata
    env = make_env(emb_dir, csv, probe, w_term_q=1.0, kappa=0.03,
                   w_lesion=5.0, gamma=0.99)
    env.step(A_SELECT)                       # pooled s = 1.0; Cov = 0.25
    _, r, term, trunc, _ = env.step(A_STOP)
    assert term and not trunc
    expected = 1.0 * (AxisProbe.logp_true(1.0) - LOGP_PRIOR) - 0.03 * 1 \
        - 5.0 * 0.25                          # Phi(terminal)=0 closing term
    assert r == pytest.approx(expected)
    comps = env.reward_history[-1]["components"]
    assert comps["r_terminal"] == pytest.approx(
        1.0 * (AxisProbe.logp_true(1.0) - LOGP_PRIOR) - 0.03)
    assert comps["r_lesion"] == pytest.approx(-5.0 * 0.25)
    assert env.t == 1


def test_truncation_equals_stop_terminal_minus_ptrunc(tmpdata, probe):
    """Truncation pays EXACTLY the valid-STOP terminal at the same evidence
    minus P_trunc (the Phi-closing term is identical on both paths, so the
    margin is exactly P_trunc)."""
    emb_dir, csv, z = tmpdata
    env_stop = make_env(emb_dir, csv, probe, kappa=0.03, trunc_pen=2.0)
    env_stop.step(A_SELECT)
    _, r_stop, term, _, _ = env_stop.step(A_STOP)
    assert term
    env_tr = make_env(emb_dir, csv, probe, max_steps=2, kappa=0.03,
                      trunc_pen=2.0)
    env_tr.step(A_SELECT)
    _, r_tr, term, trunc, _ = env_tr.step(A_PLUS)   # t=2 -> truncate
    assert trunc and not term
    comps = env_tr.reward_history[-1]["components"]
    # same evidence pool, same closing term; margin vs STOP = P_trunc + the
    # move's own step cost
    assert r_tr == pytest.approx(r_stop - 2.0 - env_tr.step_cost)
    assert comps["r_trunc"] == pytest.approx(-2.0)


def test_truncation_with_empty_evidence(tmpdata, probe):
    """k=0 truncation: forced terminal 0 by the L(∅) convention, no lesion
    closing when nothing covered (Cov=0), carries exactly -P_trunc - step."""
    emb_dir, csv, z = tmpdata
    env = make_env(emb_dir, csv, probe, max_steps=2)
    env.step(A_PLUS)
    _, r, term, trunc, _ = env.step(A_PLUS)
    assert trunc and not term
    comps = env.reward_history[-1]["components"]
    assert comps["r_terminal"] == 0.0
    assert comps["r_lesion"] == 0.0
    assert comps["r_trunc"] == pytest.approx(-env.trunc_pen)
    assert r == pytest.approx(-env.step_cost - env.trunc_pen)
    forced = env.episode_log()["truncation_forced_classification"]
    assert forced["n_selected"] == 0 and forced["pred"] in (0, 1)


def test_terminated_vs_truncated_at_max_steps(tmpdata):
    emb_dir, csv, z = tmpdata
    env = make_env(emb_dir, csv, max_steps=4)
    term = trunc = False
    for _ in range(4):
        _, _, term, trunc, _ = env.step(A_PLUS)
    assert trunc and not term
    log = env.episode_log()
    assert log["truncated"] and not log["terminated"]
    assert log["termination_type"] == "truncated"
    # and the STOP path is the mirror image
    env2 = make_env(emb_dir, csv)
    env2.step(A_SELECT)
    _, _, term, trunc, _ = env2.step(A_STOP)
    assert term and not trunc
    log2 = env2.episode_log()
    assert log2["terminated"] and not log2["truncated"]
    assert log2["termination_type"] == "stop"


def test_escalating_revisit_on_movement(tmpdata):
    emb_dir, csv, z = tmpdata
    env = make_env(emb_dir, csv, step_cost=0.02, revisit_pen=0.05)
    p0 = env.pos
    _, r1, *_ = env.step(A_PLUS)             # fresh: c_t = 0
    assert r1 == pytest.approx(-0.02)
    _, r2, *_ = env.step(0)                  # back to p0: 1 prior visit
    assert r2 == pytest.approx(-(0.02 + 0.05 * 1))
    _, r3, *_ = env.step(A_PLUS)
    _, r4, *_ = env.step(0)                  # p0: 2 prior visits
    assert r4 == pytest.approx(-(0.02 + 0.05 * 2))
    assert env.n_revisits == 3


def test_components_sum_to_reward(tmpdata, probe):
    emb_dir, csv, z = tmpdata
    env = make_env(emb_dir, csv, probe)
    env.step(A_SELECT)
    env.step(A_PLUS)
    env.step(A_SELECT)
    env.step(0)
    env.step(A_STOP)
    log = env.episode_log()
    assert sum(log["reward_components"].values()) == \
        pytest.approx(log["total_reward"])
    for entry in log["steps"]:
        assert sum(entry["components"].values()) == \
            pytest.approx(entry["reward"])


def test_legacy_mode_r12_no_phi_closing(tmpdata):
    """M0/M2 OFAT arms (phi_terminal_zero=False): no closing term — the
    lesion channel telescopes to w_lesion*Cov_final at gamma=1 (pure R12)."""
    emb_dir, csv, z = tmpdata
    env = make_env(emb_dir, csv, w_lesion=5.0, gamma=1.0,
                   phi_terminal_zero=False)
    env.step(A_SELECT)
    env.step(A_PLUS)
    env.step(A_SELECT)
    env.step(A_STOP)
    stop = env.reward_history[-1]
    assert stop["components"]["r_lesion"] == 0.0
    lesion_total = sum(s["components"]["r_lesion"]
                       for s in env.reward_history)
    assert lesion_total == pytest.approx(5.0 * 1.0)   # unclosed (R12)
