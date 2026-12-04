"""MaskedDQNAgent tests (protocol G1): masking enforced identically in
epsilon-exploration, greedy selection, evaluation, and the Double-DQN target
next-action selection (online-net argmax masked; target net evaluates the
selected action).
"""

# COPIED from v21_research/tests/test_agent_v21.py @ a046f819b279d83eddf74c3cdcf9c0a8e424888f into v21_finalization
# for the bounded M4 experiment (sealed pre-registration
# reports/V21_FINALIZATION_PREREGISTRATION.md section 9). The
# v21_research original is READ-ONLY; edit only this copy.
import numpy as np
import torch
import torch.nn.functional as F

from src.agents.masked_dqn_v21 import MaskedDQNAgent
from src.models.dqn import N_ACTIONS

STATE_DIM = 1059


def _agent(seed=0, **kw):
    kw.setdefault("batch", 1)
    return MaskedDQNAgent(STATE_DIM, seed=seed, **kw)


def _mask(*allowed):
    m = np.zeros(N_ACTIONS, dtype=bool)
    m[list(allowed)] = True
    return m


def test_epsilon_sampling_never_picks_masked():
    agent = _agent(eps_start=1.0)                 # always explore
    mask = _mask(2, 5)
    picks = {agent.act(np.zeros(STATE_DIM, np.float32), mask)
             for _ in range(200)}
    assert picks <= {2, 5} and picks == {2, 5}    # uniform over allowed only


def test_greedy_never_picks_masked():
    agent = _agent(eps_start=0.0)                 # always exploit
    s = np.zeros(STATE_DIM, np.float32)
    # make the masked action 0 the UNMASKED-Q maximum
    with torch.no_grad():
        agent.q.advantage.bias[:] = 0.0
        agent.q.advantage.bias[0] = 100.0
        agent.q.advantage.bias[3] = 1.0
    mask = _mask(3, 4)
    assert agent.act(s, mask) == 3                # masked argmax excluded
    assert agent.greedy_action(s, mask) == 3      # evaluation path identical


def test_empty_mask_raises():
    agent = _agent()
    try:
        agent.act(np.zeros(STATE_DIM, np.float32), _mask())
    except ValueError:
        pass
    else:
        raise AssertionError("empty mask must raise")


def _freeze_q(agent, online_q, target_q):
    """Zero both nets' bodies and set advantage biases so that Q(s) equals
    the given vector (up to the dueling mean-subtraction) for every state."""
    for net, qv in ((agent.q, online_q), (agent.q_target, target_q)):
        with torch.no_grad():
            for p in net.body.parameters():
                p.zero_()
            net.value.bias.zero_()
            net.value.weight.zero_()
            net.advantage.weight.zero_()
            net.advantage.bias.copy_(torch.tensor(qv, dtype=torch.float32))


def test_masked_double_dqn_target_uses_masked_argmax():
    """Construct Q values where the NAIVE next-state argmax is masked and
    prove the masked next action is the one the target net evaluates."""
    r, gamma, done = 0.5, 0.9, 0.0
    s = np.zeros(STATE_DIM, np.float32)
    s2 = np.ones(STATE_DIM, np.float32)
    a_taken = 1
    # online net: naive argmax at s2 is action 6 (Q=10) — but 6 is MASKED;
    # the masked argmax is action 2 (Q=5).
    online_q = [0, 0, 5, 0, 0, 0, 10, 0]
    target_q = [1, 1, 3, 1, 1, 1, 99, 1]   # target net Q at the actions
    agent = _agent(double=True, gamma=gamma)
    _freeze_q(agent, online_q, target_q)
    mask2 = _mask(0, 2, 4)                        # action 6 masked at s2
    agent.buf.push(s, a_taken, r, s2, done, mask2)
    loss = agent.learn()
    # expected: masked online argmax = 2; target = r + gamma * Q_target(s2)[2]
    q_online = torch.tensor(online_q, dtype=torch.float32)
    q_online = q_online - q_online.mean()
    q_target = torch.tensor(target_q, dtype=torch.float32)
    q_target = q_target - q_target.mean()
    q_sa = q_online[a_taken]
    expected_target = r + gamma * q_target[2]     # masked next action
    naive_target = r + gamma * q_target[6]        # what unmasked would give
    expected_loss = F.smooth_l1_loss(q_sa, expected_target).item()
    assert abs(loss - expected_loss) < 1e-6
    assert abs(expected_target.item() - naive_target.item()) > 1.0  # distinct


def test_masked_target_done_blocks_bootstrap():
    """done = terminated zeroes the bootstrap term (truncation never pushed
    as done by the training loop — amendment-5 semantics live at the call
    site and are pinned by the env tests)."""
    agent = _agent(double=True)
    _freeze_q(agent, [0] * 8, [7] * 8)
    s = np.zeros(STATE_DIM, np.float32)
    agent.buf.push(s, 0, 1.25, s, 1.0, _mask(*range(8)))
    loss = agent.learn()
    q_sa = 0.0 - 0.0                              # dueling-mean centered
    expected = F.smooth_l1_loss(torch.tensor(q_sa), torch.tensor(1.25)).item()
    assert abs(loss - expected) < 1e-6


def test_replay_stores_next_mask():
    agent = _agent()
    s = np.zeros(STATE_DIM, np.float32)
    agent.buf.push(s, 0, 0.0, s, 0.0, _mask(1, 2))
    *_, m2 = agent.buf.sample(1, "cpu")
    assert m2.dtype == torch.bool
    assert m2.tolist() == [[False, True, True, False, False, False, False,
                            False]]
