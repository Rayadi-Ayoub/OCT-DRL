"""Phase 2 — navigation episode logging utilities.

Instrumentation only: runs episodes under a given policy and serializes
``OCTNavigationEnv.episode_log()`` traces to JSONL (one episode per line).
No training, no reward changes.

Policies are callables ``policy(state, env) -> action_int``. Built-ins:
``random_policy(rng)`` and helpers to script policies in tests.

CLI smoke run (pilot only — results from the partial 44-volume upload are
PRELIMINARY / PILOT, never final thesis numbers):

    python -m src.evaluation.navigation_log \
        --emb-dir data/embeddings --split data/splits/val.csv \
        --policy random --episodes 20 --out results/pilot_nav_log.jsonl
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from src.env.oct_navigation_env import A_STOP, N_ACTIONS, OCTNavigationEnv


def random_policy(rng: np.random.Generator):
    """Uniform random actions, biased away from STOP so episodes navigate."""
    def policy(state, env):
        return int(rng.integers(N_ACTIONS))
    return policy


def run_episode(env: OCTNavigationEnv, policy, seed=None, volume_idx=None):
    """Run one episode to termination/truncation and return its log dict."""
    options = {"volume_idx": volume_idx} if volume_idx is not None else None
    state, reset_info = env.reset(seed=seed, options=options)
    while True:
        action = int(policy(state, env))
        state, r, term, trunc, info = env.step(action)
        if term or trunc:
            break
    log = env.episode_log()
    log["reset_info"] = reset_info
    return log


def run_episodes(env: OCTNavigationEnv, policy, n_episodes: int, seed: int = 0):
    logs = []
    for ep in range(n_episodes):
        logs.append(run_episode(env, policy, seed=seed + ep))
    return logs


def write_jsonl(logs, path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for log in logs:
            f.write(json.dumps(log) + "\n")
    return path


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--emb-dir", required=True)
    ap.add_argument("--split", required=True)
    ap.add_argument("--policy", choices=["random"], default="random")
    ap.add_argument("--episodes", type=int, default=20)
    ap.add_argument("--max-steps", type=int, default=64)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    env = OCTNavigationEnv(args.emb_dir, args.split, classifier=None,
                           max_steps=args.max_steps)
    rng = np.random.default_rng(args.seed)
    logs = run_episodes(env, random_policy(rng), args.episodes, seed=args.seed)
    write_jsonl(logs, args.out)
    ir = [l["inspection_ratio"] for l in logs]
    sr = [l["selection_ratio"] for l in logs]
    tt = {}
    for l in logs:
        tt[l["termination_type"]] = tt.get(l["termination_type"], 0) + 1
    print(f"wrote {len(logs)} episodes -> {args.out}")
    print(f"inspection_ratio mean {np.mean(ir):.3f} | "
          f"selection_ratio mean {np.mean(sr):.3f} | termination {tt}")


if __name__ == "__main__":
    main()
