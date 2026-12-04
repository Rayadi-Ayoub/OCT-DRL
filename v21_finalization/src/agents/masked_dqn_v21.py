"""Masked Dueling Double DQN agent for V2.1.

PROVENANCE: adapted from the frozen V2 repo files
``workspace/workspace/oct-drl/src/agents/dqn_agent.py`` (DQNAgent,
ReplayBuffer) and the ``MaskedDQNAgent``/``MaskedReplayBuffer`` classes in
``workspace/workspace/oct-drl/experiments/v2_patient_clean/train_rl_v2.py``
(frozen @ c752731), consolidated into one module inside ``v21_research`` per
the sealed Phase 0/1 protocol (reports/V21_PHASE01_PROTOCOL.md).

Masking contract (protocol G1): the env's action_mask() is enforced
IDENTICALLY at all four decision points:
  * epsilon-exploration sampling (uniform over allowed actions),
  * greedy action selection (masked Q -> -inf before argmax),
  * evaluation (greedy masked, same code path as greedy selection),
  * Double-DQN next-action selection for targets (the next-state mask is
    applied to the ONLINE-net argmax; the target net still evaluates the
    selected action — Huang & Ontanon-style masking is policy-gradient-only
    evidence, so the DQN-target masking here is pinned by unit tests,
    protocol C6).
Replay semantics (V2 amendment 5 kept): done = terminated ONLY; truncated
transitions keep their bootstrap term.

Seeding mirrors the frozen Phase 5C-B2 scheme: seed=None -> legacy global
`random` streams; seed=<int> -> independent rng_eps / rng_buffer streams.
"""

# COPIED from v21_research/src/agents/masked_dqn_v21.py @ a046f819b279d83eddf74c3cdcf9c0a8e424888f into v21_finalization
# for the bounded M4 experiment (sealed pre-registration
# reports/V21_FINALIZATION_PREREGISTRATION.md section 9). The
# v21_research original is READ-ONLY; edit only this copy.
import random
from collections import deque
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from src.models.dqn import N_ACTIONS, DuelingQNet, QNet


class ReplayBuffer:
    def __init__(self, capacity: int = 50_000, rng=None):
        self.buf = deque(maxlen=capacity)
        # rng=None -> global random module (legacy unseeded behavior)
        self.rng = rng if rng is not None else random

    def push(self, s, a, r, s2, done, mask2):
        """mask2: next-state action mask, stored per transition for the
        masked Double-DQN target."""
        self.buf.append((s, a, r, s2, done, np.asarray(mask2, dtype=bool)))

    def sample(self, batch: int, device: str):
        batch = self.rng.sample(self.buf, batch)
        s, a, r, s2, d, m2 = map(np.array, zip(*batch))
        return (torch.tensor(s, dtype=torch.float32, device=device),
                torch.tensor(a, dtype=torch.long, device=device),
                torch.tensor(r, dtype=torch.float32, device=device),
                torch.tensor(s2, dtype=torch.float32, device=device),
                torch.tensor(d, dtype=torch.float32, device=device),
                torch.tensor(m2, dtype=torch.bool, device=device))

    def __len__(self):
        return len(self.buf)


class MaskedDQNAgent:
    """Dueling Double DQN with enforced action masking (see module docstring).

    state_dim is configurable: 1059 for the V2.1 F2 state, 1042 for the
    legacy V2 state (M0/M1 arms).
    """

    def __init__(self, state_dim: int = 1059, device: str = "cpu",
                 lr: float = 1e-4, gamma: float = 0.99, buffer: int = 50_000,
                 batch: int = 64, double: bool = True, dueling: bool = True,
                 eps_start: float = 1.0, eps_end: float = 0.05,
                 eps_decay: float = 0.9995, target_sync: int = 500,
                 seed: int | None = None):
        self.device, self.gamma, self.batch = device, gamma, batch
        self.double, self.target_sync = double, target_sync
        cls = DuelingQNet if dueling else QNet
        self.q = cls(state_dim, n_actions=N_ACTIONS).to(device)
        self.q_target = cls(state_dim, n_actions=N_ACTIONS).to(device)
        self.q_target.load_state_dict(self.q.state_dict())
        for p in self.q_target.parameters():
            p.requires_grad_(False)
        self.opt = torch.optim.Adam(self.q.parameters(), lr=lr)
        if seed is None:
            # legacy unseeded behavior: both streams use the global module
            self.rng_eps = random
            rng_buffer = None
        else:
            # independent deterministic streams derived from the master seed
            self.rng_eps = random.Random(seed + 1)
            rng_buffer = random.Random(seed + 2)
        self.buf = ReplayBuffer(buffer, rng=rng_buffer)
        self.eps = eps_start
        self.eps_end, self.eps_decay = eps_end, eps_decay
        self.steps = 0

    @staticmethod
    def _mask_q(q_values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        return q_values.masked_fill(~mask, float("-inf"))

    def act(self, state: np.ndarray, action_mask: np.ndarray) -> int:
        """Masked epsilon-greedy. The mask is REQUIRED: V2.1 training and
        evaluation never act without it."""
        mask = np.asarray(action_mask, dtype=bool)
        allowed = np.flatnonzero(mask)
        if len(allowed) == 0:
            raise ValueError("action_mask has no allowed action")
        if self.rng_eps.random() < self.eps:
            return int(allowed[self.rng_eps.randrange(len(allowed))])
        return self.greedy_action(state, mask)

    def greedy_action(self, state: np.ndarray, action_mask: np.ndarray) -> int:
        """Greedy masked action straight from Q-values (evaluation path;
        never touches agent.eps)."""
        mask = np.asarray(action_mask, dtype=bool)
        with torch.no_grad():
            s = torch.tensor(state, dtype=torch.float32,
                             device=self.device).unsqueeze(0)
            tmask = torch.tensor(mask, dtype=torch.bool,
                                 device=self.device).unsqueeze(0)
            return int(self._mask_q(self.q(s), tmask).argmax(1).item())

    def learn(self) -> float | None:
        if len(self.buf) < self.batch:
            return None
        s, a, r, s2, d, m2 = self.buf.sample(self.batch, self.device)
        q_sa = self.q(s).gather(1, a.unsqueeze(1)).squeeze(1)
        with torch.no_grad():
            if self.double:
                # masked online argmax; target net evaluates that action
                a2 = self._mask_q(self.q(s2), m2).argmax(1, keepdim=True)
                q_t = self.q_target(s2).gather(1, a2).squeeze(1)
            else:
                q_t = self._mask_q(self.q_target(s2), m2).max(1).values
            target = r + self.gamma * q_t * (1 - d)
        loss = nn.functional.smooth_l1_loss(q_sa, target)
        self.opt.zero_grad()
        loss.backward()
        self.opt.step()
        self.steps += 1
        if self.steps % self.target_sync == 0:
            self.q_target.load_state_dict(self.q.state_dict())
        self.eps = max(self.eps_end, self.eps * self.eps_decay)
        return loss.item()

    def save(self, path: str, episode: int | None = None, meta: dict | None = None):
        ckpt = {"q": self.q.state_dict(),
                "eps": self.eps, "steps": self.steps,
                "target": self.q_target.state_dict(),
                "opt": self.opt.state_dict()}
        if episode is not None:
            ckpt["episode"] = int(episode)
        if meta is not None:
            ckpt["meta"] = dict(meta)
        torch.save(ckpt, path)

    def load(self, source) -> dict:
        """Checkpoint restore. Accepts a path or an already-loaded checkpoint
        dict. Returns the stored meta dict (empty if absent)."""
        if isinstance(source, (str, Path)):
            source = torch.load(source, weights_only=True,
                                map_location=self.device)
        self.q.load_state_dict(source["q"])
        if "target" in source:
            self.q_target.load_state_dict(source["target"])
        else:
            self.q_target.load_state_dict(self.q.state_dict())
        if "opt" in source:
            self.opt.load_state_dict(source["opt"])
        if "eps" in source:
            self.eps = float(source["eps"])
        if "steps" in source:
            self.steps = int(source["steps"])
        return dict(source.get("meta", {}))
