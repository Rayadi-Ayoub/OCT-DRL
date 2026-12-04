"""Dueling Double DQN network (spec section 24).

State (~1042-d): [z_t | g_t | p_t | budget | visited_hist]
Action space (8): move {-32,-8,-1,+1,+8,+32}, SELECT, STOP
"""

import torch
import torch.nn as nn


N_ACTIONS = 8
ACTIONS = [-32, -8, -1, 1, 8, 32, "SELECT", "STOP"]


class QNet(nn.Module):
    """Plain DQN network (ablation: no dueling head)."""

    def __init__(self, state_dim: int, hidden: int = 256, n_actions: int = N_ACTIONS):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, n_actions),
        )

    def forward(self, s: torch.Tensor) -> torch.Tensor:
        return self.net(s)


class DuelingQNet(nn.Module):
    def __init__(self, state_dim: int, hidden: int = 256, n_actions: int = N_ACTIONS):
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
