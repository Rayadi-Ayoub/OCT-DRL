"""Evaluate the trained DRL agent against baselines (spec section 26).

Baselines:
  dense   - classify on mean of ALL slice embeddings (upper bound, 512 slices)
  random  - uniform-random policy agent
  agent   - trained greedy policy (eps=0)

Metrics per volume (k random restarts): terminal classification correctness,
slices selected, steps taken. Prints a summary table.
"""

import argparse
from pathlib import Path

import numpy as np
import torch

from src.agents.dqn_agent import DQNAgent
from src.env.oct_navigation_env import OCTNavigationEnv
from src.models.classifier import VolumeClassifier


def run_episode(env, agent, volume_idx, start):
    s, _ = env.reset(options={"volume_idx": volume_idx})
    env.pos = int(start)  # fixed start for reproducibility
    s = env._state()
    while True:
        a = agent.act(s)
        s2, r, term, trunc, info = env.step(a)
        if term or trunc:
            # recompute terminal correctness with the SAME probe the env
            # uses (evidence noise included)
            pred = int(env.cls(env.probe_feats()).argmax().item())
            return {"correct": int(pred == env.label),
                    "n_selected": len(env.selected),
                    "steps": env.t}
        s = s2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--emb-dir", type=Path, default=Path("data/embeddings"))
    ap.add_argument("--split", default="train")
    ap.add_argument("--splits", type=Path, default=Path("data/splits"))
    ap.add_argument("--classifier", type=Path,
                    default=Path("checkpoints/classifier.pt"))
    ap.add_argument("--agent", type=Path, default=Path("checkpoints/agent.pt"))
    ap.add_argument("--restarts", type=int, default=3)
    ap.add_argument("--max-steps", type=int, default=64)
    ap.add_argument("--evidence-noise", type=float, default=0.0,
                    help="must match the value used in training")
    args = ap.parse_args()

    ckpt = torch.load(args.classifier, weights_only=True)
    clf = VolumeClassifier()
    clf.load_state_dict(ckpt["classifier"])
    clf.eval()
    for p in clf.parameters():
        p.requires_grad_(False)

    env = OCTNavigationEnv(args.emb_dir, args.splits / f"{args.split}.csv",
                           classifier=clf, max_steps=args.max_steps,
                           device="cpu", evidence_noise=args.evidence_noise)
    n = len(env.df)

    ack = torch.load(args.agent, weights_only=True)
    agent = DQNAgent(env.observation_space.shape[0], device="cpu")
    agent.q.load_state_dict(ack["q"])
    agent.q.eval()
    agent.eps = 0.0

    rng = np.random.default_rng(0)
    rows = {k: {"correct": [], "sel": [], "steps": []}
            for k in ["dense", "random", "agent"]}
    for vi in range(n):
        env.z, env.burden, env.label = env._load(vi)
        env.n = int(env.z.shape[0])
        starts = rng.integers(0, env.n, size=args.restarts)
        # dense baseline (start-independent)
        feats = torch.from_numpy(env.z.mean(0)).float().unsqueeze(0)
        rows["dense"]["correct"].append(
            int(env.cls(feats).argmax().item() == env.label))
        rows["dense"]["sel"].append(env.n)
        for k, ag in [("random", None), ("agent", agent)]:
            for st in starts:
                if ag is None:  # random uniform policy
                    class R:  # minimal shim
                        eps = 1.0
                        @staticmethod
                        def act(s):
                            return int(rng.integers(0, 8))
                    out = run_episode(env, R, vi, st)
                else:
                    out = run_episode(env, ag, vi, st)
                rows[k]["correct"].append(out["correct"])
                rows[k]["sel"].append(out["n_selected"])
                rows[k]["steps"].append(out["steps"])

    print(f"split={args.split}  volumes={n}  restarts={args.restarts}")
    print(f"{'policy':8s} {'acc':>6s} {'slices':>8s} {'steps':>7s}  (slices=mean)")
    for k, r in rows.items():
        acc = np.mean(r["correct"])
        print(f"{k:8s} {acc:6.3f} {np.mean(r['sel']):8.1f} "
              f"{np.mean(r['steps']):7.1f}")


if __name__ == "__main__":
    main()
