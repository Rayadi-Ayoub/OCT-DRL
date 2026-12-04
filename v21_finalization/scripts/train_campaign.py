"""V2.1 Phase-1 training campaign driver (sealed protocol §5/§7 + addendum A1).

NOTE (v21_finalization copy): kept as the Phase-1 reference the M4 driver
(scripts/train_m4.py) was adapted from. DO NOT RUN it here — its data paths
resolve to v21_finalization/data (embeddings/probes are not copied; they are
read-only in v21_research, and train_m4.py points at them via RESEARCH_DATA).

Executes the predeclared campaign matrix:
  * main   : M0/M1/M2 x seeds {0,1,2} x folds {0..4} x 5000 episodes (45 runs)
  * screen : M3 reward grid (w_lesion {2,5} x step_cost {0.005,0.01} x
             P_trunc {1,2}) x seed 0 x folds {0,1} x 3000 episodes (16 runs)
  * final  : selected M3 grid point x seeds {0,1,2} x folds {0..4} x 5000
             episodes (15 runs)
Total: 76 runs / 348k training episodes. Hard cap 400k episodes / 14 h wall
(addendum A1 §3); the §7 descope ladder is applied in order (a) drop M0 seeds
1-2, (b) reduce F3 grid, (c) 2 seeds, and any trigger is logged in RUN_LOG.

Architecture: the driver (default mode) schedules runs as independent worker
subprocesses (<= --jobs concurrent, protocol permits <=6). Workers never touch
results/RUN_LOG.md — the driver appends one row per finished run, so the log
has a single writer. Resumable: a run with a valid completed manifest
(status, episode count, checkpoints present) is skipped.

Training-time validation protocol (implementation choice, documented in
notes/IMPLEMENTATION_NOTES.md §9): every VAL_EVERY episodes, greedy masked
rollouts (agent.greedy_action; eps untouched) over ALL held-out-fold volumes
in fixed order, env.reset(seed=i, options={"volume_idx": i}) — deterministic
across validations. Checkpoint selection (protocol §7): best mean validation
reward, ties -> earlier episode (strictly-greater update). Screen selection
(addendum A1 §2): per grid point, mean over folds {0,1} of the run's
best-checkpoint validation reward; ties -> lower truncation rate at the best
checkpoint -> smaller coefficients in the documented order
(w_lesion, then step_cost, then P_trunc, ascending).

Failure rules (protocol §7): non-finite reward/loss or Q-explosion
(|Q| > Q_EXPLOSION_ABS, documented heuristic) marks the run FAILED
(failure_class="divergence") — never retried. Infrastructure faults
(worker crash, OS error) may be retried once (attempt 2, documented in the
manifest and RUN_LOG). No silent restarts.

Usage (from v21_research root):
  python scripts/train_campaign.py                      # full campaign
  python scripts/train_campaign.py --dry-run            # print the matrix
  python scripts/train_campaign.py --phases main,screen # subset of phases
  python scripts/train_campaign.py --config m1_fractional --seed 0 --fold 2
  python scripts/train_campaign.py --select-only        # recompute M3 selection
Worker mode (used by the driver; also runnable by hand):
  python scripts/train_campaign.py --worker --config-token m2_mask_state \
      --seed 0 --fold 0 --episodes 5000
"""

# COPIED from v21_research/scripts/train_campaign.py @ a046f819b279d83eddf74c3cdcf9c0a8e424888f into v21_finalization
# for the bounded M4 experiment (sealed pre-registration
# reports/V21_FINALIZATION_PREREGISTRATION.md section 9). The
# v21_research original is READ-ONLY; edit only this copy.
import argparse
import hashlib
import json
import math
import random
import re
import subprocess
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

V21_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(V21_ROOT))

RUNS_ROOT = V21_ROOT / "results" / "runs"
RUN_LOG = V21_ROOT / "results" / "RUN_LOG.md"
SELECTION_JSON = RUNS_ROOT / "m3_selection.json"
SUMMARY_JSON = RUNS_ROOT / "campaign_summary.json"

# Sealed campaign parameters (protocol §5/§7, addendum A1 §2/§3)
MAIN_CONFIGS = ("m2_mask_state", "m1_fractional", "m0_reference")
MAIN_SEEDS = (0, 1, 2)
MAIN_FOLDS = (0, 1, 2, 3, 4)
MAIN_EPISODES = 5000
GRID_W_LESION = (2.0, 5.0)
GRID_STEP_COST = (0.005, 0.01)
GRID_P_TRUNC = (1.0, 2.0)
SCREEN_SEEDS = (0,)
SCREEN_FOLDS = (0, 1)
SCREEN_EPISODES = 3000
FINAL_SEEDS = (0, 1, 2)
FINAL_FOLDS = (0, 1, 2, 3, 4)
FINAL_EPISODES = 5000

EPISODE_CAP = 400_000
WALL_CAP_H = 14.0
MAX_JOBS = 6                      # addendum A1 §1: bounded parallelism <= 6
VAL_EVERY = 100                   # validation cadence (implementation choice)
Q_EXPLOSION_ABS = 1e4             # documented divergence heuristic (notes §9)
CONFIG_PATHS = {
    "m0_reference": "configs/m0_reference.json",
    "m1_fractional": "configs/m1_fractional.json",
    "m2_mask_state": "configs/m2_mask_state.json",
    "m3_reward": "configs/m3_reward.json",
}
M3_TOKEN_RE = re.compile(
    r"^m3_reward_wl(?P<wl>[0-9.]+)_sc(?P<sc>[0-9.]+)_pt(?P<pt>[0-9.]+)$")


def utcnow() -> str:
    return datetime.now(tz=timezone.utc).isoformat()


def git_head() -> tuple[str, bool]:
    """(HEAD hash, dirty flag). The parallel evaluation workstream commits in
    the same repo during the campaign, so per-run git hashes may differ and
    the tree may be dirty; both are recorded, never hidden."""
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


def fmt_g(x: float) -> str:
    return f"{x:g}"


def m3_token(wl: float, sc: float, pt: float) -> str:
    return f"m3_reward_wl{fmt_g(wl)}_sc{fmt_g(sc)}_pt{fmt_g(pt)}"


def grid_points() -> list[tuple[float, float, float]]:
    return [(wl, sc, pt) for wl in GRID_W_LESION for sc in GRID_STEP_COST
            for pt in GRID_P_TRUNC]


def resolve_config(token: str) -> tuple[Path, dict]:
    """Config path + fully-resolved config dict for a run token. For M3 grid
    tokens the reward_grid hook is expanded into concrete env coefficients
    and the token becomes the config name."""
    m = M3_TOKEN_RE.match(token)
    base = "m3_reward" if m else token
    if base not in CONFIG_PATHS:
        raise ValueError(f"unknown config token: {token}")
    path = V21_ROOT / CONFIG_PATHS[base]
    with open(path) as f:
        cfg = json.load(f)
    if m:
        wl, sc, pt = float(m["wl"]), float(m["sc"]), float(m["pt"])
        if (wl, sc, pt) not in grid_points():
            raise ValueError(f"grid point outside the sealed F3 grid: {token}")
        cfg["env"]["w_lesion"] = wl
        cfg["env"]["step_cost"] = sc
        cfg["env"]["trunc_pen"] = pt
        cfg.pop("reward_grid", None)
        cfg["name"] = token
        cfg["grid_point"] = {"w_lesion": wl, "step_cost": sc, "trunc_pen": pt}
    return path, cfg


def config_sha256(cfg: dict) -> str:
    return hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()


def run_id_of(spec: dict) -> str:
    rid = f"{spec['config']}__seed{spec['seed']}__fold{spec['fold']}"
    if spec["phase"] == "screen":
        rid += "__screen"   # screen (3000 eps) and final (5000 eps) seed-0
                            # fold-0/1 runs must not collide
    return rid


def build_matrix(phases: set[str], m3_selected: tuple | None) -> list[dict]:
    specs = []
    # Scheduling priority (executor directive): M2 then M1 then M0 main
    # matrices first (H1/H2 core hypotheses), then the M3 screen; the M3
    # final phase is always scheduled separately after screen selection.
    # Run order is not pinned by the sealed protocol.
    if "main" in phases:
        for cfg in MAIN_CONFIGS:
            for seed in MAIN_SEEDS:
                for fold in MAIN_FOLDS:
                    specs.append({"config": cfg, "seed": seed, "fold": fold,
                                  "episodes": MAIN_EPISODES, "phase": "main"})
    if "screen" in phases:
        for wl, sc, pt in grid_points():
            for seed in SCREEN_SEEDS:
                for fold in SCREEN_FOLDS:
                    specs.append({"config": m3_token(wl, sc, pt), "seed": seed,
                                  "fold": fold, "episodes": SCREEN_EPISODES,
                                  "phase": "screen"})
    if "final" in phases:
        if m3_selected is None:
            raise ValueError("final phase requires a selected M3 grid point")
        wl, sc, pt = m3_selected
        for seed in FINAL_SEEDS:
            for fold in FINAL_FOLDS:
                specs.append({"config": m3_token(wl, sc, pt), "seed": seed,
                              "fold": fold, "episodes": FINAL_EPISODES,
                              "phase": "final"})
    return specs


def apply_descope_ladder(specs: list[dict], budget_left: int,
                         log_lines: list[str]) -> list[dict]:
    """Protocol §7 descope ladder, in order, only if the cap is exceeded.
    Every trigger is documented (returned log lines go to RUN_LOG)."""
    def total(ss):
        return sum(s["episodes"] for s in ss)

    if total(specs) <= budget_left:
        return specs
    kept = [s for s in specs
            if not (s["config"] == "m0_reference" and s["seed"] in (1, 2))]
    log_lines.append(
        f"DESCOPE (a) triggered: dropped M0 seeds 1-2 "
        f"({total(specs)} -> {total(kept)} planned episodes)")
    specs = kept
    if total(specs) <= budget_left:
        return specs
    half_grid = grid_points()[:4]
    kept = [s for s in specs if s["phase"] != "screen" or
            tuple(s["config_parsed"]) in half_grid]
    log_lines.append(
        f"DESCOPE (b) triggered: reduced F3 grid to 4 points "
        f"({total(specs)} -> {total(kept)} planned episodes)")
    specs = kept
    if total(specs) <= budget_left:
        return specs
    kept = [s for s in specs if s["seed"] in (0, 1)]
    log_lines.append(
        f"DESCOPE (c) triggered: 2 seeds only "
        f"({total(specs)} -> {total(kept)} planned episodes)")
    return kept


# ------------------------------------------------------------------- worker

def load_fold_classifier(fold: int):
    import torch
    from src.models.classifier import VolumeClassifier
    ckpt = torch.load(V21_ROOT / "data" / "probes" / f"fold{fold}" /
                      "classifier.pt", weights_only=True)
    clf = VolumeClassifier()
    clf.load_state_dict(ckpt["classifier"])
    clf.eval()
    for p in clf.parameters():
        p.requires_grad_(False)
    return clf


def build_env(cfg: dict, fold: int, split: str, clf):
    from src.env.oct_navigation_env_v21 import OCTNavigationEnvV21
    emb_dir = V21_ROOT / "data" / "embeddings_folds" / f"fold{fold}"
    csv = V21_ROOT / "data" / "folds" / f"fold{fold}_{split}.csv"
    return OCTNavigationEnvV21(emb_dir, csv, classifier=clf,
                               max_steps=cfg["max_steps"], **cfg["env"])


class DivergenceError(RuntimeError):
    """NaN/inf reward or loss, or |Q| beyond Q_EXPLOSION_ABS (protocol §7:
    divergence -> run marked failed, no restart)."""


def validate_held_out(env_val, agent) -> dict:
    """Greedy masked rollout on every held-out-fold volume, deterministic
    order and seeds (see module docstring). Returns validation metrics."""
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
    """max |Q| on the first held-out volume's initial state; guards both
    non-finite values and Q-explosion."""
    import torch
    s, _ = env_val.reset(seed=0, options={"volume_idx": 0})
    with torch.no_grad():
        q = agent.q(torch.tensor(s, dtype=torch.float32).unsqueeze(0))
    qmax = float(q.abs().max().item())
    if not math.isfinite(qmax) or qmax > Q_EXPLOSION_ABS:
        raise DivergenceError(f"Q sanity check failed: max|Q|={qmax}")
    return qmax


def worker_main(args) -> int:
    import torch
    from src.agents.masked_dqn_v21 import MaskedDQNAgent

    token, seed, fold = args.config_token, args.seed, args.fold
    episodes, phase, attempt = args.episodes, args.phase, args.attempt
    rid = run_id_of({"config": token, "seed": seed, "fold": fold,
                     "phase": phase})
    out_root = Path(args.out_root) if args.out_root else RUNS_ROOT
    out_dir = out_root / rid
    out_dir.mkdir(parents=True, exist_ok=True)

    manifest = {
        "run_id": rid, "config": token, "phase": phase, "seed": seed,
        "fold": fold, "episodes_planned": episodes, "attempt": attempt,
        "status": "running", "started_utc": utcnow(),
    }
    t0 = time.perf_counter()
    ep = 0
    try:
        # deterministic per-run seeding: all three streams (task requirement)
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        torch.set_num_threads(args.threads)

        cfg_path, cfg = resolve_config(token)
        probe_path = V21_ROOT / "data" / "probes" / f"fold{fold}" / "classifier.pt"
        emb_dir = V21_ROOT / "data" / "embeddings_folds" / f"fold{fold}"
        git, dirty = git_head()
        manifest.update({
            "config_path": str(cfg_path.relative_to(V21_ROOT)),
            "config_sha256": config_sha256(cfg),
            "resolved_config": cfg,
            "git_head": git, "git_dirty": dirty,
            "probe_path": str(probe_path.relative_to(V21_ROOT)),
            "probe_md5": md5_of(probe_path),
            "embeddings_dir": str(emb_dir.relative_to(V21_ROOT)),
            "embeddings_count": len(list(emb_dir.glob("*.emb.pt"))),
            "val_every": args.val_every,
            "val_protocol": ("greedy masked rollouts over all held-out-fold "
                             "volumes, fixed order, env.reset(seed=i, "
                             "options={volume_idx: i}); selection = best mean "
                             "validation reward, ties -> earlier episode"),
            "torch_threads": args.threads,
            "torch_version": torch.__version__,
            "python": sys.version.split()[0],
        })

        clf = load_fold_classifier(fold)
        env = build_env(cfg, fold, "train", clf)
        env_val = build_env(cfg, fold, "val", clf)
        agent = MaskedDQNAgent(seed=seed, **cfg["agent"])
        rng = np.random.default_rng(seed)

        train_csv = open(out_dir / "train_log.csv", "w")
        train_csv.write("episode,reward,mean_loss,epsilon,steps,outcome\n")
        val_csv = open(out_dir / "val_history.csv", "w")
        val_csv.write("episode,mean_reward,std_reward,min_reward,max_reward,"
                      "trunc_rate,stop_rate,n_volumes,max_abs_q\n")

        best = None  # (mean_reward, episode, trunc_rate)
        ep = 0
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
            if ep % args.val_every == 0 or ep == episodes:
                v = validate_held_out(env_val, agent)
                qmax = q_sanity(agent, env_val)
                val_csv.write(f"{ep},{v['mean_reward']:.6f},{v['std_reward']:.6f},"
                              f"{v['min_reward']:.6f},{v['max_reward']:.6f},"
                              f"{v['trunc_rate']:.4f},{v['stop_rate']:.4f},"
                              f"{v['n_volumes']},{qmax:.4f}\n")
                val_csv.flush()
                # best-validation-reward selection; strictly-greater update
                # keeps the EARLIER episode on ties (protocol §7)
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


# ------------------------------------------------------------- driver helpers

def valid_completed_manifest(run_dir: Path, episodes: int) -> dict | None:
    """A run is skipped on resume only if its manifest is complete and sane."""
    mp = run_dir / "run_manifest.json"
    if not mp.exists():
        return None
    try:
        with open(mp) as f:
            m = json.load(f)
    except Exception:
        return None
    ok = (m.get("status") == "completed"
          and m.get("episodes_completed") == episodes
          and m.get("seed") is not None and m.get("fold") is not None
          and m.get("probe_md5") and m.get("config_sha256")
          and m.get("best_val") and m.get("wall_time_sec")
          and (run_dir / "ckpt_best.pt").exists()
          and (run_dir / "ckpt_last.pt").exists())
    return m if ok else None


def load_manifest(run_dir: Path) -> dict | None:
    mp = run_dir / "run_manifest.json"
    if not mp.exists():
        return None
    try:
        with open(mp) as f:
            return json.load(f)
    except Exception:
        return None


def append_run_log(rows: list[str]):
    with open(RUN_LOG, "a") as f:
        for r in rows:
            f.write(r.rstrip("\n") + "\n")


def run_log_row(cmd: str, purpose: str, result: str) -> str:
    when = datetime.now().strftime("%Y-%m-%d")
    return f"| {when} | `{cmd}` | {purpose} | {result} |"


def worker_cmd(spec: dict, attempt: int, out_root: Path | None) -> list[str]:
    rid_extra = ["--out-root", str(out_root)] if out_root else []
    return [sys.executable, str(V21_ROOT / "scripts" / "train_campaign.py"),
            "--worker", "--config-token", spec["config"],
            "--seed", str(spec["seed"]), "--fold", str(spec["fold"]),
            "--episodes", str(spec["episodes"]), "--phase", spec["phase"],
            "--attempt", str(attempt), "--threads", "2"] + rid_extra


def select_m3(run_root: Path) -> dict:
    """Addendum A1 §2 selection over completed screen runs."""
    points: dict[tuple, list[dict]] = {p: [] for p in grid_points()}
    for d in sorted(run_root.glob("m3_reward_*__screen")):
        m = load_manifest(d)
        if not m or m.get("status") != "completed":
            continue
        gp = m["resolved_config"]["grid_point"]
        key = (gp["w_lesion"], gp["step_cost"], gp["trunc_pen"])
        points.setdefault(key, []).append(m)
    table = []
    for key, runs in points.items():
        folds = sorted(r["fold"] for r in runs)
        if folds != list(SCREEN_FOLDS):
            raise RuntimeError(f"screen incomplete for grid point {key}: "
                               f"folds present {folds}")
        mean_val = float(np.mean([r["best_val"]["mean_reward"] for r in runs]))
        mean_trunc = float(np.mean([r["best_val"]["trunc_rate"] for r in runs]))
        table.append({"w_lesion": key[0], "step_cost": key[1],
                      "trunc_pen": key[2], "token": m3_token(*key),
                      "mean_val_reward": mean_val,
                      "mean_trunc_rate": mean_trunc,
                      "folds": folds,
                      "per_fold": [{"fold": r["fold"],
                                    "best_val_reward":
                                        r["best_val"]["mean_reward"],
                                    "best_val_episode":
                                        r["best_val"]["episode"],
                                    "trunc_rate": r["best_val"]["trunc_rate"]}
                                   for r in runs]})
    # predeclared order: mean held-out val reward desc; ties -> lower
    # truncation; then smaller coefficients in documented order
    # (w_lesion, step_cost, P_trunc ascending)
    table.sort(key=lambda r: (-r["mean_val_reward"], r["mean_trunc_rate"],
                              r["w_lesion"], r["step_cost"], r["trunc_pen"]))
    sel = {"criterion": ("mean held-out-fold validation reward of the "
                         "best-validation-reward checkpoint over screen folds "
                         "{0,1}; ties -> lower truncation rate -> smaller "
                         "coefficients (w_lesion, step_cost, P_trunc asc)"),
           "selected": table[0], "table": table, "selected_utc": utcnow()}
    with open(SELECTION_JSON, "w") as f:
        json.dump(sel, f, indent=2)
    return sel


def campaign_summary(run_root: Path) -> dict:
    runs = {}
    for d in sorted(run_root.iterdir()):
        if not d.is_dir():
            continue
        m = load_manifest(d)
        if m:
            runs[d.name] = {k: m.get(k) for k in
                            ("config", "phase", "seed", "fold", "status",
                             "episodes_completed", "wall_time_sec",
                             "best_val", "failure_class", "failure_reason")}
    total_eps = sum(r.get("episodes_completed") or 0 for r in runs.values())
    total_wall = sum(r.get("wall_time_sec") or 0 for r in runs.values())
    per_config = {}
    for r in runs.values():
        if r["status"] != "completed":
            continue
        c = per_config.setdefault(r["config"], {"n": 0, "best_val_rewards": [],
                                                "trunc_rates": []})
        c["n"] += 1
        c["best_val_rewards"].append(r["best_val"]["mean_reward"])
        c["trunc_rates"].append(r["best_val"]["trunc_rate"])
    for c in per_config.values():
        c["best_val_mean"] = float(np.mean(c["best_val_rewards"]))
        c["best_val_sd"] = float(np.std(c["best_val_rewards"], ddof=1)) \
            if c["n"] > 1 else 0.0
        c["trunc_rate_mean"] = float(np.mean(c["trunc_rates"]))
    summary = {"runs": runs, "total_episodes": total_eps,
               "total_run_wall_sec": total_wall,
               "per_config": per_config, "summarized_utc": utcnow()}
    with open(SUMMARY_JSON, "w") as f:
        json.dump(summary, f, indent=2)
    return summary


def driver_main(args) -> int:
    jobs = min(args.jobs, MAX_JOBS)
    if jobs != args.jobs:
        print(f"--jobs capped at {MAX_JOBS} (addendum A1 §1)", flush=True)
    run_root = Path(args.out_root) if args.out_root else RUNS_ROOT
    run_root.mkdir(parents=True, exist_ok=True)
    phases = set(args.phases.split(",")) if args.phases else \
        {"main", "screen", "final"}
    out_root_arg = Path(args.out_root) if args.out_root else None

    if args.select_only:
        sel = select_m3(run_root)
        print(json.dumps(sel["selected"], indent=2), flush=True)
        return 0

    # M3 selection must exist before the final phase can be scheduled
    m3_selected = None
    if "final" in phases and "screen" not in phases:
        if SELECTION_JSON.exists():
            with open(SELECTION_JSON) as f:
                s = json.load(f)["selected"]
            m3_selected = (s["w_lesion"], s["step_cost"], s["trunc_pen"])
        else:
            print("final phase requested but no screen results; run the "
                  "screen phase first", flush=True)
            return 1

    specs = build_matrix(phases - {"final"}, None)
    if "final" in phases and "screen" not in phases:
        specs += build_matrix({"final"}, m3_selected)

    # --only filters
    if args.config:
        specs = [s for s in specs if any(
            s["config"] == c or (c == "m3_reward" and
                                 s["config"].startswith("m3_reward_"))
            for c in args.config)]
    if args.seed:
        specs = [s for s in specs if s["seed"] in args.seed]
    if args.fold:
        specs = [s for s in specs if s["fold"] in args.fold]

    # resume: skip runs with a valid completed manifest
    pending, skipped, episodes_done = [], 0, 0
    for s in specs:
        s["run_id"] = run_id_of(s)
        m = valid_completed_manifest(run_root / s["run_id"], s["episodes"])
        if m:
            skipped += 1
            episodes_done += m["episodes_completed"]
        else:
            pending.append(s)

    planned = sum(s["episodes"] for s in pending)
    print(f"matrix: {len(specs)} runs | skipped (valid manifests): {skipped} "
          f"| pending: {len(pending)} | episodes done {episodes_done}, "
          f"planned {planned}, cap {EPISODE_CAP}", flush=True)
    if args.dry_run:
        for s in pending:
            print("  PENDING", s["run_id"], s["episodes"], flush=True)
        return 0

    # hard episode cap + descope ladder (protocol §7, addendum A1 §3)
    ladder_log: list[str] = []
    if episodes_done + planned > EPISODE_CAP:
        pending = apply_descope_ladder(pending, EPISODE_CAP - episodes_done,
                                       ladder_log)
        for line in ladder_log:
            print(line, flush=True)
        if ladder_log:
            append_run_log([run_log_row(
                "python scripts/train_campaign.py (descope ladder)",
                "protocol §7 descope trigger", "; ".join(ladder_log))])

    t_start = time.perf_counter()
    procs: dict[str, subprocess.Popen] = {}
    log_handles = {}
    run_rows: list[str] = []
    stats = {"completed": 0, "failed": 0, "retried": 0}

    def launch(spec, attempt):
        rid = spec["run_id"]
        log_path = run_root / rid / "run.log"
        (run_root / rid).mkdir(parents=True, exist_ok=True)
        h = open(log_path, "w")
        log_handles[rid] = h
        cmd = worker_cmd(spec, attempt, out_root_arg)
        procs[rid] = subprocess.Popen(cmd, stdout=h, stderr=subprocess.STDOUT,
                                      cwd=V21_ROOT)
        spec["_cmd"] = " ".join(cmd[1:])  # for RUN_LOG readability
        print(f"LAUNCH {rid} (attempt {attempt})", flush=True)

    def finish(rid, spec, rc):
        log_handles.pop(rid).close()
        m = load_manifest(run_root / rid) or {}
        status = m.get("status", "failed")
        if status == "completed":
            stats["completed"] += 1
            bv = m["best_val"]
            result = (f"OK: {m['episodes_completed']} eps, best_val "
                      f"{bv['mean_reward']:.4f} @ ep {bv['episode']} "
                      f"(trunc {bv['trunc_rate']:.2f}), wall "
                      f"{m['wall_time_sec']:.0f}s -> results/runs/{rid}/")
        else:
            fclass = m.get("failure_class", "infrastructure")
            reason = m.get("failure_reason", f"worker exit code {rc}")
            # protocol §7: at most 2 attempts, second ONLY for documented
            # infrastructure faults; divergence is never retried
            if fclass == "infrastructure" and spec.get("_attempt", 1) == 1 \
                    and rc != 2:
                stats["retried"] += 1
                spec["_attempt"] = 2
                append_run_log([run_log_row(
                    spec["_cmd"], f"campaign run {rid} attempt 1",
                    f"FAILED (infrastructure): {reason} -> retrying once "
                    f"(protocol §7)")])
                pending.insert(idx, spec)  # re-queue as next to launch
                print(f"RETRY {rid} (infrastructure fault: {reason})",
                      flush=True)
                return
            stats["failed"] += 1
            result = (f"FAILED ({fclass}, attempt {spec.get('_attempt', 1)}, "
                      f"no further retry): {reason}")
        run_rows.append(run_log_row(
            spec.get("_cmd", "train_campaign.py --worker"),
            f"campaign run {rid} (attempt {spec.get('_attempt', 1)})", result))
        append_run_log(run_rows)
        run_rows.clear()

    idx = 0
    while idx < len(pending) or procs:
        while idx < len(pending) and len(procs) < jobs:
            elapsed_h = (time.perf_counter() - t_start) / 3600.0
            if elapsed_h > WALL_CAP_H:
                msg = (f"WALL CAP {WALL_CAP_H}h exceeded ({elapsed_h:.2f}h): "
                       f"stopping launches with {len(pending) - idx} runs "
                       f"unstarted; descope ladder documented per protocol §7")
                print(msg, flush=True)
                append_run_log([run_log_row(
                    "python scripts/train_campaign.py", "wall-cap stop",
                    msg)])
                pending = pending[:idx]
                break
            spec = pending[idx]
            spec["_attempt"] = spec.get("_attempt", 1)
            launch(spec, spec["_attempt"])
            idx += 1
        if not procs:
            break
        time.sleep(5)
        for rid, p in list(procs.items()):
            rc = p.poll()
            if rc is not None:
                del procs[rid]
                spec = next(s for s in pending if s["run_id"] == rid)
                finish(rid, spec, rc)

    # M3 screen selection, then final phase (if requested in this invocation)
    if "screen" in phases and "final" in phases:
        sel = select_m3(run_root)
        s = sel["selected"]
        append_run_log([run_log_row(
            "python scripts/train_campaign.py --select-only",
            "M3 screen selection (addendum A1 §2)",
            f"selected {s['token']} (mean val reward "
            f"{s['mean_val_reward']:.4f}, trunc {s['mean_trunc_rate']:.3f}) "
            f"-> results/runs/m3_selection.json")])
        print(f"M3 SELECTED: {s['token']} "
              f"(mean val reward {s['mean_val_reward']:.4f}, "
              f"trunc {s['mean_trunc_rate']:.3f})", flush=True)
        final_specs = build_matrix({"final"},
                                   (s["w_lesion"], s["step_cost"],
                                    s["trunc_pen"]))
        if args.seed:
            final_specs = [sp for sp in final_specs if sp["seed"] in args.seed]
        if args.fold:
            final_specs = [sp for sp in final_specs if sp["fold"] in args.fold]
        for sp in final_specs:
            sp["run_id"] = run_id_of(sp)
        final_specs = [sp for sp in final_specs
                       if not valid_completed_manifest(run_root / sp["run_id"],
                                                       sp["episodes"])]
        idx, pending = 0, final_specs
        while idx < len(pending) or procs:
            while idx < len(pending) and len(procs) < jobs:
                if (time.perf_counter() - t_start) / 3600.0 > WALL_CAP_H:
                    append_run_log([run_log_row(
                        "python scripts/train_campaign.py",
                        "wall-cap stop (final phase)",
                        f"stopped with {len(pending) - idx} final runs "
                        f"unstarted")])
                    pending = pending[:idx]
                    break
                spec = pending[idx]
                spec["_attempt"] = 1
                launch(spec, 1)
                idx += 1
            if not procs:
                break
            time.sleep(5)
            for rid, p in list(procs.items()):
                rc = p.poll()
                if rc is not None:
                    del procs[rid]
                    spec = next(s for s in pending if s["run_id"] == rid)
                    finish(rid, spec, rc)

    summary = campaign_summary(run_root)
    wall_h = (time.perf_counter() - t_start) / 3600.0
    print(f"CAMPAIGN DONE: {stats['completed']} completed, "
          f"{stats['failed']} failed, {stats['retried']} retried | "
          f"episodes {summary['total_episodes']} | driver wall "
          f"{wall_h:.2f}h", flush=True)
    append_run_log([run_log_row(
        "python scripts/train_campaign.py " +
        " ".join(sys.argv[1:]).replace("`", "'"),
        "campaign invocation summary",
        f"completed {stats['completed']}, failed {stats['failed']}, "
        f"retried {stats['retried']}, episodes {summary['total_episodes']}, "
        f"driver wall {wall_h:.2f}h")])
    return 0 if stats["failed"] == 0 else 3


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--config-token")
    ap.add_argument("--seed", type=int, action="append")
    ap.add_argument("--fold", type=int, action="append")
    ap.add_argument("--episodes", type=int)
    ap.add_argument("--phase", default="main")
    ap.add_argument("--attempt", type=int, default=1)
    ap.add_argument("--threads", type=int, default=2,
                    help="torch CPU threads per worker (default 2)")
    ap.add_argument("--val-every", type=int, default=VAL_EVERY)
    ap.add_argument("--jobs", type=int, default=MAX_JOBS)
    ap.add_argument("--phases", help="comma list: main,screen,final")
    ap.add_argument("--config", action="append",
                    help="--only filter: config token (repeatable; "
                         "'m3_reward' matches all grid points)")
    ap.add_argument("--out-root", help="override results/runs (testing only)")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--select-only", action="store_true",
                    help="recompute the M3 screen selection from manifests")
    args = ap.parse_args()

    if args.worker:
        if not args.config_token or args.seed is None or args.fold is None \
                or not args.episodes:
            ap.error("--worker requires --config-token/--seed/--fold/"
                     "--episodes")
        args.seed = args.seed[0]
        args.fold = args.fold[0]
        return worker_main(args)
    return driver_main(args)


if __name__ == "__main__":
    sys.exit(main())
