"""DQN / Double DQN / Dueling Double DQN agent (spec section 24).

Phase 5C-B2: deterministic seeding + extended checkpoints.

- seed=None (default) preserves the legacy unseeded behavior exactly:
  epsilon-greedy exploration and replay sampling both draw from the global
  `random` module, as the historical V1 implementation did.
- seed=<int> creates two independent RNG streams: rng_eps (epsilon-greedy
  action sampling) and rng_buffer (replay-buffer sampling), so exploration
  and replay sampling are not coupled to one shared stream.

Checkpoint schema (top-level "q", "eps", "steps" unchanged):
  q, eps, steps     always present (historical schema, backward compatible)
  target, opt       always present in new saves
  episode, meta     present when provided to save()
Historical checkpoints containing only {q, eps, steps} load unchanged:
every newer key is optional on load.
"""

import random
from collections import deque
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from src.models.dqn import DuelingQNet, N_ACTIONS, QNet


class ReplayBuffer:
    def __init__(self, capacity: int = 50_000, rng=None):
        self.buf = deque(maxlen=capacity)
        # rng=None -> global random module (legacy unseeded behavior)
        self.rng = rng if rng is not None else random

    def push(self, s, a, r, s2, done):
        self.buf.append((s, a, r, s2, done))

    def sample(self, batch: int, device: str):
        batch = self.rng.sample(self.buf, batch)
        s, a, r, s2, d = map(np.array, zip(*batch))
        return (torch.tensor(s, dtype=torch.float32, device=device),
                torch.tensor(a, dtype=torch.long, device=device),
                torch.tensor(r, dtype=torch.float32, device=device),
                torch.tensor(s2, dtype=torch.float32, device=device),
                torch.tensor(d, dtype=torch.float32, device=device))

    def __len__(self):
        return len(self.buf)


class DQNAgent:
    def __init__(self, state_dim: int, device: str = "cpu", lr: float = 1e-4,
                 gamma: float = 0.99, buffer: int = 50_000,
                 batch: int = 64, double: bool = True, dueling: bool = True,
                 eps_start: float = 1.0, eps_end: float = 0.05,
                 eps_decay: float = 0.9995, target_sync: int = 500,
                 seed: int | None = None):
        self.device, self.gamma, self.batch = device, gamma, batch
        self.double, self.target_sync = double, target_sync
        cls = DuelingQNet if dueling else QNet
        self.q = cls(state_dim).to(device)
        self.q_target = cls(state_dim).to(device)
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

    def act(self, state: np.ndarray) -> int:
        if self.rng_eps.random() < self.eps:
            return self.rng_eps.randrange(N_ACTIONS)
        with torch.no_grad():
            s = torch.tensor(state, dtype=torch.float32,
                             device=self.device).unsqueeze(0)
            return int(self.q(s).argmax(1).item())

    def learn(self) -> float | None:
        if len(self.buf) < self.batch:
            return None
        s, a, r, s2, d = self.buf.sample(self.batch, self.device)
        q_sa = self.q(s).gather(1, a.unsqueeze(1)).squeeze(1)
        with torch.no_grad():
            if self.double:
                a2 = self.q(s2).argmax(1, keepdim=True)
                q_t = self.q_target(s2).gather(1, a2).squeeze(1)
            else:
                q_t = self.q_target(s2).max(1).values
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
        """Backward-compatible checkpoint restore.

        Accepts a path or an already-loaded checkpoint dict. Historical
        checkpoints containing only {q, eps, steps} load unchanged; every
        newer key (target, opt, episode, meta) is optional. Without a saved
        target network, the target net is synced from q. Returns the stored
        meta dict (empty for historical checkpoints).
        """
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
