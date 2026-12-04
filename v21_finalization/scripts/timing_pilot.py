"""Timing pilot (sealed protocol section 7): ONE train-only pilot run of
config M2 (configs/m2_mask_state.json), seed 0, fold 0, to measure wall-time
per episode before the budget is predeclared.

NOTE (v21_finalization copy): reference copy of the Phase-1 pilot. Its data
paths (data/probes, data/embeddings_folds, data/folds) resolve to
v21_finalization/data, which intentionally does NOT contain the large fold
data — point them at the read-only v21_research tree if ever re-run.

The pilot policy is DISCARDED: it is never evaluated for quality, never
checkpointed, and never used anywhere else. The eval-rollout phase below
times the *mechanics* of running greedy episodes on fold-0 held-out volumes
(with whatever weights the discarded pilot happened to reach) purely to
estimate evaluation cost — no quality metric is read from it.

Measures: per-episode wall time (mean/p95), episodes/hour, peak process RAM
(psutil RSS), plus an eval-rollout rate on the held-out fold.

Usage (from v21_research root):
  PYTHONPATH=. python scripts/timing_pilot.py \
      --config configs/m2_mask_state.json --fold 0 --seed 0 \
      --episodes 200 --eval-episodes 100
"""

# COPIED from v21_research/scripts/timing_pilot.py @ a046f819b279d83eddf74c3cdcf9c0a8e424888f into v21_finalization
# for the bounded M4 experiment (sealed pre-registration
# reports/V21_FINALIZATION_PREREGISTRATION.md section 9). The
# v21_research original is READ-ONLY; edit only this copy.
import argparse
import json
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import psutil
import torch

V21_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(V21_ROOT))

from src.agents.masked_dqn_v21 import MaskedDQNAgent  # noqa: E402
from src.env.oct_navigation_env_v21 import OCTNavigationEnvV21  # noqa: E402
from src.models.classifier import VolumeClassifier  # noqa: E402


def git_head():
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"],
                              capture_output=True, text=True, check=True,
                              cwd=V21_ROOT).stdout.strip()
    except Exception:
        return "unknown"


def load_fold_classifier(fold: int) -> VolumeClassifier:
    """Fold-f probe classifier (protocol section 4: all arms within a fold
    share that fold's probe)."""
    ckpt = torch.load(V21_ROOT / "data" / "probes" / f"fold{fold}" /
                      "classifier.pt", weights_only=True)
    clf = VolumeClassifier()
    clf.load_state_dict(ckpt["classifier"])
    clf.eval()
    for p in clf.parameters():
        p.requires_grad_(False)
    return clf


def build_env(cfg: dict, fold: int, split: str, clf: VolumeClassifier):
    emb_dir = V21_ROOT / "data" / "embeddings_folds" / f"fold{fold}"
    csv = V21_ROOT / "data" / "folds" / f"fold{fold}_{split}.csv"
    return OCTNavigationEnvV21(emb_dir, csv, classifier=clf,
                               max_steps=cfg["max_steps"], **cfg["env"])


def run_episode(env, agent, learn: bool, seed=None, volume_idx=None):
    options = None if volume_idx is None else {"volume_idx": volume_idx}
    s, _ = env.reset(seed=seed, options=options)
    while True:
        mask = env.action_mask()
        a = agent.act(s, action_mask=mask)
        s2, r, term, trunc, _ = env.step(a)
        if learn:
            agent.buf.push(s, a, r, s2, term, env.action_mask())
            agent.learn()
        s = s2
        if term or trunc:
            break


def ep_stats(times):
    t = np.asarray(times, dtype=float)
    return {
        "n_episodes": int(t.size),
        "total_wall_sec": float(t.sum()),
        "mean_sec_per_episode": float(t.mean()),
        "p95_sec_per_episode": float(np.percentile(t, 95)),
        "std_sec_per_episode": float(t.std()),
        "min_sec_per_episode": float(t.min()),
        "max_sec_per_episode": float(t.max()),
        "episodes_per_hour": float(3600.0 / t.mean()),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", type=Path,
                    default=V21_ROOT / "configs" / "m2_mask_state.json")
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--episodes", type=int, default=200)
    ap.add_argument("--eval-episodes", type=int, default=100)
    ap.add_argument("--out", type=Path,
                    default=V21_ROOT / "results" / "pilot" /
                    "timing_pilot.json")
    args = ap.parse_args()

    with open(args.config) as f:
        cfg = json.load(f)
    assert args.fold == 0 and args.seed == 0, \
        "protocol section 7: the timing pilot is M2, seed 0, fold 0 only"

    proc = psutil.Process()
    peak_rss = proc.memory_info().rss
    started_utc = datetime.now(tz=timezone.utc).isoformat()
    clf = load_fold_classifier(args.fold)

    # ---- phase 1: train-only pilot (policy DISCARDED afterwards) ----
    env = build_env(cfg, args.fold, "train", clf)
    agent = MaskedDQNAgent(seed=args.seed, **cfg["agent"])
    rng = np.random.default_rng(args.seed)
    t0 = time.perf_counter()
    train_times = []
    for ep in range(1, args.episodes + 1):
        te = time.perf_counter()
        run_episode(env, agent, learn=True,
                    seed=int(rng.integers(0, 2**31 - 1)))
        train_times.append(time.perf_counter() - te)
        peak_rss = max(peak_rss, proc.memory_info().rss)
        if ep % 20 == 0:
            print(f"train ep {ep}/{args.episodes} "
                  f"({np.mean(train_times[-20:]):.3f} s/ep last 20)",
                  flush=True)
    train_wall = time.perf_counter() - t0

    # ---- phase 2: eval-rollout timing on held-out fold volumes ----
    # Greedy (eps=0), no learning; cycles deterministically over the held-out
    # fold. Times eval mechanics only — no quality metric is read.
    env_val = build_env(cfg, args.fold, "val", clf)
    agent.eps = 0.0
    eval_times = []
    for ep in range(args.eval_episodes):
        te = time.perf_counter()
        run_episode(env_val, agent, learn=False,
                    volume_idx=ep % len(env_val.df))
        eval_times.append(time.perf_counter() - te)
        peak_rss = max(peak_rss, proc.memory_info().rss)
        if (ep + 1) % 25 == 0:
            print(f"eval ep {ep + 1}/{args.eval_episodes} "
                  f"({np.mean(eval_times[-25:]):.3f} s/ep last 25)",
                  flush=True)

    result = {
        "purpose": ("sealed protocol section 7 timing pilot; pilot policy "
                    "DISCARDED, never evaluated for quality"),
        "config": cfg["name"],
        "config_path": str(args.config),
        "fold": args.fold, "seed": args.seed,
        "git_head": git_head(),
        "started_utc": started_utc,
        "train": {**ep_stats(train_times),
                  "phase_wall_sec_incl_overhead": float(train_wall)},
        "eval_rollout": {
            **ep_stats(eval_times),
            "split": f"fold{args.fold}_val (held-out)",
            "n_volumes": int(len(env_val.df)),
            "mode": "greedy eps=0, no learning, deterministic volume cycle",
        },
        "peak_rss_bytes": int(peak_rss),
        "peak_rss_gib": float(peak_rss / 2**30),
        "machine": {
            "logical_cpus": psutil.cpu_count(logical=True),
            "physical_cpus": psutil.cpu_count(logical=False),
            "total_ram_gib": float(psutil.virtual_memory().total / 2**30),
        },
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(result, f, indent=2)
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
