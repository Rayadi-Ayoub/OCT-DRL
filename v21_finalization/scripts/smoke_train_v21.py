"""Tiny smoke training loop for V2.1 (<30 episodes; protocol: smoke only).

Validates the env <-> MaskedDQNAgent loop end-to-end on synthetic embeddings
(no real data, no training run). Writes a one-line summary to
results/smoke/.

Usage (from v21_research root):
  PYTHONPATH=. python scripts/smoke_train_v21.py --episodes 20
"""

# COPIED from v21_research/scripts/smoke_train_v21.py @ a046f819b279d83eddf74c3cdcf9c0a8e424888f into v21_finalization
# for the bounded M4 experiment (sealed pre-registration
# reports/V21_FINALIZATION_PREREGISTRATION.md section 9). The
# v21_research original is READ-ONLY; edit only this copy.
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

V21_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(V21_ROOT))

from src.agents.masked_dqn_v21 import MaskedDQNAgent  # noqa: E402
from src.env.oct_navigation_env_v21 import OCTNavigationEnvV21  # noqa: E402

EMB_DIM = 512


def build_synth(root: Path, depths=(17, 61, 305, 512)):
    emb_dir = root / "emb"
    emb_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for i, n in enumerate(depths):
        rng = np.random.default_rng(i)
        z = rng.normal(size=(n, EMB_DIM)).astype(np.float32)
        burden = np.zeros(n, dtype=np.float32)
        burden[:: max(1, n // 8)] = 0.25
        name = f"SMOKE{i:02d}"
        torch.save({"emb": torch.from_numpy(z),
                    "burden": torch.from_numpy(burden)},
                   emb_dir / f"{name}.emb.pt")
        rows.append({"name": name, "disease": "AMD" if i % 2 == 0 else "DME",
                     "labeled": True, "label": i % 2})
    csv = root / "split.csv"
    pd.DataFrame(rows).to_csv(csv, index=False)
    return emb_dir, csv


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path,
                    default=V21_ROOT / "results" / "smoke")
    args = ap.parse_args()
    assert args.episodes < 30, "smoke only: <30 episodes (protocol)"

    work = args.out / "synth"
    emb_dir, csv = build_synth(work)
    env = OCTNavigationEnvV21(emb_dir, csv, random_start=True)
    agent = MaskedDQNAgent(env.observation_space.shape[0], seed=args.seed)

    rng_env = np.random.default_rng(args.seed)
    rewards, losses, stops, truncs = [], [], 0, 0
    for ep in range(1, args.episodes + 1):
        s, _ = env.reset(seed=int(rng_env.integers(0, 2**31 - 1)))
        ep_r, ep_losses = 0.0, []
        while True:
            mask = env.action_mask()
            a = agent.act(s, action_mask=mask)
            s2, r, term, trunc, _ = env.step(a)
            agent.buf.push(s, a, r, s2, term, env.action_mask())
            l = agent.learn()
            if l is not None:
                ep_losses.append(l)
            ep_r += r
            s = s2
            if term or trunc:
                break
        rewards.append(ep_r)
        losses.extend(ep_losses)
        stops += bool(term)
        truncs += bool(trunc)
    args.out.mkdir(parents=True, exist_ok=True)
    summary = {
        "episodes": args.episodes, "seed": args.seed,
        "state_dim": int(env.observation_space.shape[0]),
        "mean_reward": float(np.mean(rewards)),
        "mean_loss": float(np.mean(losses)) if losses else None,
        "n_stop": stops, "n_truncated": truncs,
        "depths": sorted({int(d) for d in env.df.name.map(
            lambda n: torch.load(emb_dir / f"{n}.emb.pt",
                                 weights_only=True)["emb"].shape[0])}),
    }
    with open(args.out / "smoke_train_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
