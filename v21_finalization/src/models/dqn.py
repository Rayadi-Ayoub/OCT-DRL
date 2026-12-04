"""Dueling Double DQN network for V2.1 (configurable dims).

PROVENANCE: copied from the frozen V2 repo
``workspace/workspace/oct-drl/src/models/dqn.py`` (frozen @ c752731) into
``v21_research`` per the sealed Phase 0/1 protocol
(reports/V21_PHASE01_PROTOCOL.md). Generalized: ``state_dim`` and
``n_actions`` are constructor arguments (V2.1 uses in_dim=1059, n_actions=8);
the V2 module-level ``ACTIONS`` table is NOT copied — V2.1 action semantics
live in ``src/env/oct_navigation_env_v21.py``.
"""

# COPIED from v21_research/src/models/dqn.py @ a046f819b279d83eddf74c3cdcf9c0a8e424888f into v21_finalization
# for the bounded M4 experiment (sealed pre-registration
# reports/V21_FINALIZATION_PREREGISTRATION.md section 9). The
# v21_research original is READ-ONLY; edit only this copy.
import torch
import torch.nn as nn


N_ACTIONS = 8


class QNet(nn.Module):
    """Plain DQN network (ablation: no dueling head)."""

    def __init__(self, state_dim: int = 1059, hidden: int = 256,
                 n_actions: int = N_ACTIONS):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, n_actions),
        )

    def forward(self, s: torch.Tensor) -> torch.Tensor:
        return self.net(s)


class DuelingQNet(nn.Module):
    def __init__(self, state_dim: int = 1059, hidden: int = 256,
                 n_actions: int = N_ACTIONS):
        super().__init__()
        self.body = nn.Sequential(
            nn.Linear(state_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
        )
        self.value = nn.Linear(hidden, 1)
        self.advantage = nn.Linear(hidden, n_actions)

    def forward(self, s: torch.Tensor) -> torch.Tensor:
        h = self.body(s)
        return self.value(h) + self.advantage(h) - self.advantage(h).mean(dim=1, keepdim=True)
