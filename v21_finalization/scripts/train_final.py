"""V2.1 FINAL POLICY fit (sealed spec reports/V21_FINAL_MODEL_SPEC.md §1/§2).

Trains the selected final model — M1 (configs/m1_fractional.json: fractional
action space, V2 reversal-advisory masking, R12 reward, Dueling Double DQN,
all hyperparameters frozen from V2) — on ALL 160 development-pool volumes
using the full-pool final probe (data/probes/final/classifier.pt) and the
final probe embeddings (data/embeddings_final/), seeds {0,1,2}, 5000
episodes per seed.

Checkpoint rule (spec §2, identical to Phase 1, pool-wide): every
VAL_EVERY episodes, greedy masked rollouts over ALL pool volumes in fixed
order (env.reset(seed=i, options={"volume_idx": i}) — the deterministic
internal schedule on the pool); selection = best mean validation reward,
ties -> earlier episode (strictly-greater update). There is no held-out
data left in this fit by design; the internal validation reward is a
checkpoint-selection signal on training data, NOT a performance estimate
(spec §3).

Outputs: results/final_model/seed{S}/ with run_manifest.json (git head,
config sha256, probe MD5, embeddings count, val protocol), ckpt_best.pt,
ckpt_last.pt, train_log.csv, val_history.csv. Failure rules kept from
Phase 1: non-finite reward/loss or |Q| > Q_EXPLOSION_ABS -> divergence,
marked failed, never retried.

Usage (from v21_finalization root):
  python scripts/train_final.py --seed 0            # one seed (in-process)
  python scripts/train_final.py --seeds 0 1 2       # sequential
"""

import argparse
import hashlib
import json
import math
import random
import subprocess
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

V21_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(V21_ROOT))

CONFIG_PATH = V21_ROOT / "configs" / "m1_fractional.json"
PROBE_PATH = V21_ROOT / "data" / "probes" / "final" / "classifier.pt"
EMB_DIR = V21_ROOT / "data" / "embeddings_final"
TRAIN_CSV = V21_ROOT / "data" / "folds" / "final_train.csv"
VAL_CSV = V21_ROOT / "data" / "folds" / "final_val.csv"
OUT_ROOT = V21_ROOT / "results" / "final_model"

SEEDS = (0, 1, 2)          # spec §2
EPISODES = 5000            # spec §2
VAL_EVERY = 100            # Phase-1 convention (identical rule, pool-wide)
Q_EXPLOSION_ABS = 1e4      # documented divergence heuristic (Phase-1 notes §9)


def utcnow() -> str:
    return datetime.now(tz=timezone.utc).isoformat()


def git_head() -> tuple[str, bool]:
    try:
        head = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True,
                              text=True, check=True, cwd=V21_ROOT).stdout.strip()
        dirty = bool(subprocess.run(["git", "status", "--porcelain"],
                                    capture_output=True, text=True, check=True,
                                    cwd=V21_ROOT).stdout.strip())
        return head, dirty
    except Exception:
        return "unknown", True


def md5_of(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def config_sha256(cfg: dict) -> str:
    return hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()


class DivergenceError(RuntimeError):
    """NaN/inf reward or loss, or |Q| beyond Q_EXPLOSION_ABS (Phase-1
    protocol §7 kept: divergence -> run marked failed, no restart)."""


def build_env(cfg: dict, csv: Path, clf):
    from src.env.oct_navigation_env_v21 import OCTNavigationEnvV21
    return OCTNavigationEnvV21(EMB_DIR, csv, classifier=clf,
                               max_steps=cfg["max_steps"], **cfg["env"])


def validate_pool(env_val, agent) -> dict:
    """Greedy masked rollout on every pool volume, deterministic order and
    seeds (spec §2: the deterministic internal schedule on the pool,
    pool-wide; identical rule as Phase 1)."""
    rewards, n_trunc, n_stop = [], 0, 0
    for i in range(len(env_val.df)):
        s, _ = env_val.reset(seed=i, options={"volume_idx": i})
        while True:
            a = agent.greedy_action(s, env_val.action_mask())
            s, r, term, trunc, _ = env_val.step(a)
            if term or trunc:
                break
        rewards.append(env_val.episode_reward)
        n_trunc += bool(trunc)
        n_stop += bool(term)
    r = np.asarray(rewards, dtype=float)
    if not np.all(np.isfinite(r)):
        raise DivergenceError("non-finite validation episode reward")
    return {"mean_reward": float(r.mean()), "std_reward": float(r.std()),
            "min_reward": float(r.min()), "max_reward": float(r.max()),
            "n_volumes": int(r.size),
            "trunc_rate": n_trunc / r.size, "stop_rate": n_stop / r.size}


def q_sanity(agent, env_val) -> float:
    import torch
    s, _ = env_val.reset(seed=0, options={"volume_idx": 0})
    with torch.no_grad():
        q = agent.q(torch.tensor(s, dtype=torch.float32).unsqueeze(0))
    qmax = float(q.abs().max().item())
    if not math.isfinite(qmax) or qmax > Q_EXPLOSION_ABS:
        raise DivergenceError(f"Q sanity check failed: max|Q|={qmax}")
    return qmax


def train_seed(seed: int, episodes: int = EPISODES,
               val_every: int = VAL_EVERY, threads: int = 2,
               out_root: Path = OUT_ROOT) -> int:
    import torch
    from src.agents.masked_dqn_v21 import MaskedDQNAgent
    from src.models.classifier import VolumeClassifier

    rid = f"m1_fractional__seed{seed}__final"
    out_dir = Path(out_root) / f"seed{seed}"
    out_dir.mkdir(parents=True, exist_ok=True)

    manifest = {
        "run_id": rid, "config": "m1_fractional", "phase": "final_fit",
        "seed": seed, "fold": "full_pool",
        "episodes_planned": episodes, "status": "running",
        "started_utc": utcnow(),
        "spec": "reports/V21_FINAL_MODEL_SPEC.md §1/§2 (sealed 2026-10-27)",
    }
    t0 = time.perf_counter()
    ep = 0
    try:
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        torch.set_num_threads(threads)

        with open(CONFIG_PATH) as f:
            cfg = json.load(f)
        git, dirty = git_head()
        manifest.update({
            "config_path": str(CONFIG_PATH.relative_to(V21_ROOT)),
            "config_sha256": config_sha256(cfg),
            "resolved_config": cfg,
            "git_head": git, "git_dirty": dirty,
            "probe_path": str(PROBE_PATH.relative_to(V21_ROOT)),
            "probe_md5": md5_of(PROBE_PATH),
            "probe_sha256": sha256_of(PROBE_PATH),
            "embeddings_dir": str(EMB_DIR.relative_to(V21_ROOT)),
            "embeddings_count": len(list(EMB_DIR.glob("*.emb.pt"))),
            "train_csv": str(TRAIN_CSV.relative_to(V21_ROOT)),
            "val_csv": str(VAL_CSV.relative_to(V21_ROOT)),
            "val_every": val_every,
            "val_protocol": ("greedy masked rollouts over ALL 160 pool "
                             "volumes, fixed order, env.reset(seed=i, "
                             "options={volume_idx: i}); selection = best "
                             "mean validation reward, ties -> earlier "
                             "episode (identical rule as Phase 1, "
                             "pool-wide; internal selection signal on "
                             "training data, NOT a performance estimate — "
                             "spec §2/§3)"),
            "torch_threads": threads,
            "torch_version": torch.__version__,
            "python": sys.version.split()[0],
        })

        ckpt = torch.load(PROBE_PATH, weights_only=True)
        clf = VolumeClassifier()
        clf.load_state_dict(ckpt["classifier"])
        clf.eval()
        for p in clf.parameters():
            p.requires_grad_(False)

        env = build_env(cfg, TRAIN_CSV, clf)
        env_val = build_env(cfg, VAL_CSV, clf)
        assert env.observation_space.shape[0] == cfg["agent"]["state_dim"], \
            "state-dim mismatch between env and agent config"
        agent = MaskedDQNAgent(seed=seed, **cfg["agent"])
        rng = np.random.default_rng(seed)

        train_csv = open(out_dir / "train_log.csv", "w")
        train_csv.write("episode,reward,mean_loss,epsilon,steps,outcome\n")
        val_csv = open(out_dir / "val_history.csv", "w")
        val_csv.write("episode,mean_reward,std_reward,min_reward,max_reward,"
                      "trunc_rate,stop_rate,n_volumes,max_abs_q\n")

        best = None  # (mean_reward, episode, trunc_rate)
        for ep in range(1, episodes + 1):
            s, _ = env.reset(seed=int(rng.integers(0, 2**31 - 1)))
            ep_r, losses, steps = 0.0, [], 0
            while True:
                a = agent.act(s, action_mask=env.action_mask())
                s2, r, term, trunc, _ = env.step(a)
                agent.buf.push(s, a, r, s2, term, env.action_mask())
                l = agent.learn()
                if l is not None:
                    if not math.isfinite(l):
                        raise DivergenceError(f"non-finite loss at ep {ep}")
                    losses.append(l)
                if not math.isfinite(r):
                    raise DivergenceError(f"non-finite reward at ep {ep}")
                ep_r += r
                s = s2
                steps += 1
                if term or trunc:
                    break
            if not math.isfinite(ep_r):
                raise DivergenceError(f"non-finite episode reward at ep {ep}")
            outcome = "stop" if term else "truncated"
            train_csv.write(f"{ep},{ep_r:.6f},"
                            f"{np.mean(losses) if losses else float('nan'):.6f},"
                            f"{agent.eps:.6f},{steps},{outcome}\n")
            if ep % 50 == 0:
                train_csv.flush()
            if ep % val_every == 0 or ep == episodes:
                v = validate_pool(env_val, agent)
                qmax = q_sanity(agent, env_val)
                val_csv.write(f"{ep},{v['mean_reward']:.6f},{v['std_reward']:.6f},"
                              f"{v['min_reward']:.6f},{v['max_reward']:.6f},"
                              f"{v['trunc_rate']:.4f},{v['stop_rate']:.4f},"
                              f"{v['n_volumes']},{qmax:.4f}\n")
                val_csv.flush()
                # best-validation-reward selection; strictly-greater update
                # keeps the EARLIER episode on ties (Phase-1 convention kept)
                if best is None or v["mean_reward"] > best[0]:
                    best = (v["mean_reward"], ep, v["trunc_rate"])
                    agent.save(out_dir / "ckpt_best.pt", episode=ep,
                               meta={"run_id": rid, "val": v})
                print(f"[{rid}] ep {ep}/{episodes} "
                      f"val_reward {v['mean_reward']:.4f} "
                      f"trunc {v['trunc_rate']:.2f} eps {agent.eps:.3f}",
                      flush=True)
        train_csv.close()
        val_csv.close()

        agent.save(out_dir / "ckpt_last.pt", episode=episodes,
                   meta={"run_id": rid, "selection": "last-episode"})

        # post-run verification: both checkpoints load and yield finite Q
        for name in ("ckpt_best.pt", "ckpt_last.pt"):
            verifier = MaskedDQNAgent(seed=seed, **cfg["agent"])
            verifier.load(out_dir / name)
            s, _ = env_val.reset(seed=0, options={"volume_idx": 0})
            a = verifier.greedy_action(s, env_val.action_mask())
            qv = verifier.q(torch.tensor(s, dtype=torch.float32).unsqueeze(0))
            if not (0 <= a < 8) or not bool(torch.isfinite(qv).all()):
                raise RuntimeError(f"checkpoint verification failed: {name}")

        manifest.update({
            "status": "completed", "episodes_completed": episodes,
            "finished_utc": utcnow(),
            "wall_time_sec": time.perf_counter() - t0,
            "final_epsilon": float(agent.eps),
            "n_updates": int(agent.steps),
            "buffer_size": len(agent.buf),
            "best_val": {"episode": best[1], "mean_reward": best[0],
                         "trunc_rate": best[2]},
            "checkpoints": {"best": "ckpt_best.pt", "last": "ckpt_last.pt"},
            "checkpoint_sha256": {
                "ckpt_best.pt": sha256_of(out_dir / "ckpt_best.pt"),
                "ckpt_last.pt": sha256_of(out_dir / "ckpt_last.pt")},
            "checkpoint_check": "both load; finite Q on a sample state",
        })
        with open(out_dir / "run_manifest.json", "w") as f:
            json.dump(manifest, f, indent=2)
        print(f"[{rid}] COMPLETED best_val {best[0]:.4f} @ ep {best[1]} "
              f"wall {manifest['wall_time_sec']:.0f}s", flush=True)
        return 0

    except DivergenceError as e:
        manifest.update({
            "status": "failed", "failure_class": "divergence",
            "failure_reason": str(e), "finished_utc": utcnow(),
            "wall_time_sec": time.perf_counter() - t0,
            "episodes_completed": max(0, ep - 1),
        })
        with open(out_dir / "run_manifest.json", "w") as f:
            json.dump(manifest, f, indent=2)
        print(f"[{rid}] FAILED (divergence, no retry): {e}", flush=True)
        return 2
    except Exception as e:
        manifest.update({
            "status": "failed", "failure_class": "infrastructure",
            "failure_reason": f"{type(e).__name__}: {e}",
            "traceback": traceback.format_exc(),
            "finished_utc": utcnow(),
            "wall_time_sec": time.perf_counter() - t0,
            "episodes_completed": max(0, ep - 1),
        })
        with open(out_dir / "run_manifest.json", "w") as f:
            json.dump(manifest, f, indent=2)
        print(f"[{rid}] FAILED (infrastructure): {e}", flush=True)
        return 1


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--seed", type=int, default=None,
                    help="single seed (must be in {0,1,2})")
    ap.add_argument("--seeds", type=int, nargs="+", default=None,
                    help="run these seeds sequentially in-process")
    ap.add_argument("--episodes", type=int, default=EPISODES)
    ap.add_argument("--val-every", type=int, default=VAL_EVERY)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--out-root", default=None,
                    help="override results/final_model (testing only)")
    args = ap.parse_args()

    if args.episodes != EPISODES or args.val_every != VAL_EVERY:
        if not args.out_root:
            raise ValueError("non-default episodes/val-every require "
                             "--out-root (the official final fit is exactly "
                             "5000 episodes, val cadence 100 — spec §2)")
    seeds = ([args.seed] if args.seed is not None else None) or \
        args.seeds or list(SEEDS)
    for s in seeds:
        if s not in SEEDS:
            ap.error(f"seed {s} outside the sealed set {SEEDS}")
    out_root = Path(args.out_root) if args.out_root else OUT_ROOT

    rc = 0
    for s in seeds:
        rc = train_seed(s, episodes=args.episodes, val_every=args.val_every,
                        threads=args.threads, out_root=out_root)
        if rc != 0:
            return rc
    return rc


if __name__ == "__main__":
    sys.exit(main())
