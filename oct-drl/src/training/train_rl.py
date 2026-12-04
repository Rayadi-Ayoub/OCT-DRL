"""Stage 10-13: train the DRL navigation agent (spec sections 24-25).

  legacy (unchanged behavior, validation OFF, unseeded):
      python -m src.training.train_rl --emb-dir data/embeddings \
          --splits data/splits --classifier checkpoints/classifier.pt \
          --episodes 5000 --device cuda

  official Phase 5C run (deterministic, frozen validation schedule):
      python -m src.training.train_rl --reward-version v2 --seed 0 \
          --validate --val-split data/splits/val.csv --run-dir runs/v2_ref

NOTE: --no-validate (the default) exists for legacy/debug compatibility ONLY.
It is NOT permitted for official Phase 5C screening/finalist runs — those
must use --validate with the frozen schedule (every --val-every episodes
plus final validation) and a --run-dir.

Reproducibility claim (Phase 5C-B2): a complete run can be reproduced
prospectively from its frozen configuration, code version, and master seed,
subject to PyTorch/platform/runtime determinism. Exact mid-run resume from
a checkpoint is NOT supported (replay buffer and RNG states are not
serialized).
"""

import argparse
import json
import random
import subprocess
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

from src.agents.dqn_agent import DQNAgent
from src.env.oct_navigation_env import E_MIN, OCTNavigationEnv
from src.models.classifier import VolumeClassifier
from src.models.dqn import N_ACTIONS
from src.training.validation import validate_agent


def _git_hash():
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL,
        ).decode().strip()
    except Exception:
        return None


def _jsonable(o):
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.integer):
        return int(o)
    return str(o)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--emb-dir", type=Path, default=Path("data/embeddings"))
    ap.add_argument("--splits", type=Path, default=Path("data/splits"))
    ap.add_argument("--classifier", type=Path, default=Path("checkpoints/classifier.pt"))
    ap.add_argument("--episodes", type=int, default=5000)
    ap.add_argument("--max-steps", type=int, default=64)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", default="checkpoints/agent.pt")
    ap.add_argument("--double", action="store_true", default=True)
    ap.add_argument("--no-double", dest="double", action="store_false")
    ap.add_argument("--dueling", action="store_true", default=True)
    ap.add_argument("--no-dueling", dest="dueling", action="store_false")
    ap.add_argument("--w-clinical", type=float, default=1.0)
    ap.add_argument("--w-lesion", type=float, default=2.0)
    ap.add_argument("--step-cost", type=float, default=0.01)
    ap.add_argument("--revisit-pen", type=float, default=0.05)
    ap.add_argument("--w-terminal", type=float, default=1.0)
    ap.add_argument("--evidence-noise", type=float, default=0.0,
                    help="sigma of the sigma/sqrt(k) evidence noise (0=off)")
    # ---- Phase 5C-B2 ----
    ap.add_argument("--reward-version", choices=["v1", "v2"], default="v1",
                    help="reward semantics; default v1 = historical reward")
    ap.add_argument("--seed", type=int, default=None,
                    help="training master seed; None = legacy unseeded")
    ap.add_argument("--invalid-pen", type=float, default=0.05)
    ap.add_argument("--run-dir", type=Path, default=None,
                    help="structured run directory; None = legacy --out mode")
    ap.add_argument("--val-split", type=Path, default=None,
                    help="validation split CSV; must be val.csv (enforced)")
    ap.add_argument("--val-seed", type=int, default=0,
                    help="validation master seed; independent of --seed")
    ap.add_argument("--val-every", type=int, default=250,
                    help="validation/checkpoint cadence in episodes")
    ap.add_argument("--validate", action=argparse.BooleanOptionalAction,
                    default=False,
                    help="run scheduled validation (MANDATORY for official "
                         "Phase 5C screening/finalist runs; --no-validate "
                         "is legacy/debug only)")
    args = ap.parse_args()

    if args.validate:
        if args.val_split is None:
            ap.error("--validate requires --val-split <.../val.csv>")
        if args.run_dir is None:
            ap.error("--validate requires --run-dir so official validation "
                     "artifacts have a reproducible destination")

    # ---- training seeding (None = legacy unseeded path, unchanged) ----
    if args.seed is not None:
        random.seed(args.seed)
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(args.seed)
    # independent env episode-seed stream; validation never draws from it
    rng_env = np.random.default_rng(args.seed) if args.seed is not None else None

    ckpt = torch.load(args.classifier, weights_only=True)
    clf = VolumeClassifier().to(args.device)
    clf.load_state_dict(ckpt["classifier"])
    clf.eval()
    for p in clf.parameters():
        p.requires_grad_(False)

    env_kwargs = {"max_steps": args.max_steps, "device": args.device,
                  "w_clinical": args.w_clinical, "w_lesion": args.w_lesion,
                  "step_cost": args.step_cost, "revisit_pen": args.revisit_pen,
                  "w_terminal": args.w_terminal, "invalid_pen": args.invalid_pen,
                  "evidence_noise": args.evidence_noise,
                  "reward_version": args.reward_version}
    env = OCTNavigationEnv(args.emb_dir, args.splits / "train.csv",
                           classifier=clf, **env_kwargs)
    agent = DQNAgent(env.observation_space.shape[0], device=args.device,
                     double=args.double, dueling=args.dueling, seed=args.seed)

    git_hash = _git_hash()
    run_dir = args.run_dir
    if run_dir is not None:
        (run_dir / "checkpoints").mkdir(parents=True, exist_ok=True)
        run_config = {
            "reward_version": args.reward_version,
            "reward_coefficients": {"w_clinical": args.w_clinical,
                                    "w_lesion": args.w_lesion,
                                    "step_cost": args.step_cost,
                                    "revisit_pen": args.revisit_pen,
                                    "w_terminal": args.w_terminal},
            "invalid_pen": args.invalid_pen,
            "evidence_noise": args.evidence_noise,
            "e_min": E_MIN,                      # fixed constant, recorded only
            "episodes": args.episodes,
            "max_steps": args.max_steps,
            "double": args.double,
            "dueling": args.dueling,
            "seed": args.seed,
            "val_seed": args.val_seed,
            "validate": bool(args.validate),
            "val_every": args.val_every,
            "train_split": str(args.splits / "train.csv"),
            "val_split": str(args.val_split) if args.validate else None,
            "device": args.device,
            "run_dir": str(run_dir),
            "out": args.out,
            "dqn": {"lr": 1e-4, "gamma": 0.99, "batch": 64, "buffer": 50_000,
                    "target_sync": 500, "eps_start": 1.0, "eps_end": 0.05,
                    "eps_decay": 0.9995},
            "git_hash": git_hash,
        }
        (run_dir / "run_config.json").write_text(
            json.dumps(run_config, indent=2, default=_jsonable))

    meta_base = {
        "reward_version": args.reward_version,
        "reward_coefficients": {"w_clinical": args.w_clinical,
                                "w_lesion": args.w_lesion,
                                "step_cost": args.step_cost,
                                "revisit_pen": args.revisit_pen,
                                "w_terminal": args.w_terminal},
        "invalid_pen": args.invalid_pen,
        "evidence_noise": args.evidence_noise,
        "e_min": E_MIN,
        "rl_hyperparameters": {"lr": 1e-4, "gamma": 0.99, "batch": 64,
                               "buffer": 50_000, "target_sync": 500,
                               "eps_start": 1.0, "eps_end": 0.05,
                               "eps_decay": 0.9995},
        "max_steps": args.max_steps,
        "episodes": args.episodes,
        "seed": args.seed,
        "val_seed": args.val_seed,
        "git_hash": git_hash,
        "train_split": str(args.splits / "train.csv"),
        "val_split": str(args.val_split) if args.validate else None,
    }

    def run_validation(ep):
        result = validate_agent(agent, args.emb_dir, args.val_split,
                                classifier=clf, val_seed=args.val_seed,
                                env_kwargs=env_kwargs)
        record = {"episode": ep, "val_seed": args.val_seed,
                  "n_volumes": result["summary"]["diagnostic"]["n_volumes"],
                  "diagnostic_complete":
                      result["summary"]["diagnostic"]["diagnostic_complete"],
                  "summary": result["summary"]}
        with open(run_dir / "val_history.jsonl", "a") as f:
            f.write(json.dumps(record, default=_jsonable) + "\n")
        with open(run_dir / f"val_traces_ep{ep:04d}.jsonl", "w") as f:
            for trace in result["traces"]:
                f.write(json.dumps(trace, default=_jsonable) + "\n")
        return result["summary"]

    latest_val_summary = None
    rewards, losses = [], []
    for ep in tqdm(range(1, args.episodes + 1), desc="episodes"):
        reset_seed = int(rng_env.integers(0, 2**31 - 1)) \
            if rng_env is not None else None
        s, _ = env.reset(seed=reset_seed)
        ep_r = 0.0
        while True:
            a = agent.act(s)
            s2, r, term, trunc, info = env.step(a)
            agent.buf.push(s, a, r, s2, term)
            l = agent.learn()
            if l is not None:
                losses.append(l)
            ep_r += r
            s = s2
            if term or trunc:
                break
        rewards.append(ep_r)
        if ep % args.val_every == 0:
            mr = np.mean(rewards[-args.val_every:])
            ml = np.mean(losses[-args.val_every:]) if losses else float("nan")
            print(f"ep {ep:5d}  reward {mr:7.3f}  eps {agent.eps:.3f}  "
                  f"loss {ml:.4f}  selected~{info['n_selected']}")
            if run_dir is not None:
                if args.validate:
                    latest_val_summary = run_validation(ep)
                meta = {**meta_base, "latest_val_summary": latest_val_summary}
                agent.save(run_dir / "checkpoints" / f"agent_ep{ep:04d}.pt",
                           episode=ep, meta=meta)
            else:
                agent.save(args.out)

    # final validation: reuse the summary if the final episode was evaluated
    if run_dir is not None:
        if args.validate and args.episodes % args.val_every != 0:
            latest_val_summary = run_validation(args.episodes)
        meta = {**meta_base, "latest_val_summary": latest_val_summary}
        agent.save(run_dir / "checkpoints" / "agent_final.pt",
                   episode=args.episodes, meta=meta)
        print(f"saved -> {run_dir / 'checkpoints' / 'agent_final.pt'}")
    else:
        agent.save(args.out)
        print(f"saved -> {args.out}")


if __name__ == "__main__":
    main()
