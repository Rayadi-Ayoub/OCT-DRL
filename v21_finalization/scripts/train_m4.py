"""V2.1 finalization M4 campaign driver (sealed pre-registration
reports/V21_FINALIZATION_PREREGISTRATION.md — "Bounded STOP-Economics
Experiment (M4)", sealed 2026-10-27 BEFORE any M4 training).

Executes the predeclared M4 matrix, nothing else:
  * screen : M4 kappa grid {0.1, 0.3, 1.0} x seed 0 x folds {0,1} x 3000
             episodes (6 runs / 18k episodes, pre-registration section 5)
  * final  : selected kappa x seeds {0,1,2} x folds {0..4} x 5000 episodes
             (15 runs / 75k episodes, section 6) — ONLY if the screen
             selects a point; otherwise M4 is marked "screen-failed" and NO
             final matrix is run (section 5/§7 fallback: final model = M1).
Total <= 93k episodes. Hard stop: 120k episodes or 4 h wall (section 8);
descope = drop to seeds {0,1} (documented in RUN_LOG if triggered).

Gate-aware screen selection (section 5, predeclared, fixes the Phase-1
reward-only lesson): (i) discard grid points whose mean screen-fold
validation truncation > 0.25; (ii) among the rest, highest mean held-out
validation reward; (iii) ties -> lower premature-STOP rate -> smaller kappa.

Mechanics are the sealed Phase-1 campaign driver's (train_campaign.py,
copied alongside this file): independent worker subprocesses (<= --jobs
concurrent, section 8 permits <=6), single-writer RUN_LOG
(results/RUN_LOG.md), per-run manifests, resumability via valid completed
manifests, deterministic per-run seeding of all three streams, training-time
validation = greedy masked rollouts over ALL held-out-fold volumes in fixed
order (env.reset(seed=i, options={"volume_idx": i})), checkpoint selection =
best mean validation reward (ties -> earlier episode), failure rules
(divergence -> failed, never retried; infrastructure fault -> at most one
retry, documented).

v21_finalization adaptation: fold data (probes, embeddings, fold split CSVs)
is read READ-ONLY from v21_research via the absolute RESEARCH_DATA path —
the large embedding files are never copied. All outputs stay under
v21_finalization/results/.

Usage (from v21_finalization root):
  python scripts/train_m4.py                     # screen, select, then final
  python scripts/train_m4.py --dry-run           # print the matrix
  python scripts/train_m4.py --phases screen     # screen only
  python scripts/train_m4.py --select-only       # recompute M4 selection
  python scripts/train_m4.py --phases final      # final (needs selection)
Worker mode (used by the driver; also runnable by hand):
  python scripts/train_m4.py --worker --config-token m4_kappa_k0.3 \
      --seed 0 --fold 0 --episodes 3000 --phase screen
"""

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

# Fold data (probes, embeddings, fold split CSVs) is read-only from
# v21_research (pre-registration section 9); never copied, never written.
RESEARCH_DATA = V21_ROOT.parent / "v21_research"

RUNS_ROOT = V21_ROOT / "results" / "runs"
RUN_LOG = V21_ROOT / "results" / "RUN_LOG.md"
SELECTION_JSON = RUNS_ROOT / "m4_selection.json"
SUMMARY_JSON = RUNS_ROOT / "m4_campaign_summary.json"

# Sealed M4 parameters (pre-registration sections 4/5/6/8)
GRID_KAPPA = (0.1, 0.3, 1.0)
SCREEN_SEEDS = (0,)
SCREEN_FOLDS = (0, 1)
SCREEN_EPISODES = 3000
FINAL_SEEDS = (0, 1, 2)
FINAL_FOLDS = (0, 1, 2, 3, 4)
FINAL_EPISODES = 5000
TRUNC_GATE = 0.25          # section 5(i): discard if mean screen-fold
                           # validation truncation > 0.25 (G4-aligned)

EPISODE_BUDGET = 93_000    # section 8: screen 18k + final 75k
EPISODE_CAP = 120_000      # section 8 hard stop
WALL_CAP_H = 4.0           # section 8 hard stop
MAX_JOBS = 6               # section 8: bounded parallelism <= 6
VAL_EVERY = 100            # validation cadence (Phase-1 convention kept)
Q_EXPLOSION_ABS = 1e4      # documented divergence heuristic (Phase-1 notes §9)
CONFIG_PATHS = {"m4_kappa": "configs/m4_kappa.json"}
M4_TOKEN_RE = re.compile(r"^m4_kappa_k(?P<k>[0-9.]+)$")


def utcnow() -> str:
    return datetime.now(tz=timezone.utc).isoformat()


def git_head() -> tuple[str, bool]:
    """(HEAD hash, dirty flag) of the v21_finalization repo; both recorded,
    never hidden."""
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


def m4_token(kappa: float) -> str:
    return f"m4_kappa_k{fmt_g(kappa)}"


def resolve_config(token: str) -> tuple[Path, dict]:
    """Config path + fully-resolved config dict for an M4 run token. The
    reward_grid kappa hook is expanded into the concrete env coefficient and
    the token becomes the config name."""
    m = M4_TOKEN_RE.match(token)
    base = "m4_kappa" if m else token
    if base not in CONFIG_PATHS:
        raise ValueError(f"unknown config token: {token}")
    path = V21_ROOT / CONFIG_PATHS[base]
    with open(path) as f:
        cfg = json.load(f)
    if m:
        kappa = float(m["k"])
        if kappa not in GRID_KAPPA:
            raise ValueError(f"kappa outside the sealed M4 grid: {token}")
        cfg["env"]["kappa"] = kappa
        cfg.pop("reward_grid", None)
        cfg["name"] = token
        cfg["grid_point"] = {"kappa": kappa}
    return path, cfg


def config_sha256(cfg: dict) -> str:
    return hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()


def run_id_of(spec: dict) -> str:
    rid = f"{spec['config']}__seed{spec['seed']}__fold{spec['fold']}"
    if spec["phase"] == "screen":
        rid += "__screen"   # screen (3000 eps) and final (5000 eps) seed-0
                            # fold-0/1 runs must not collide
    return rid


def build_matrix(phases: set[str], m4_selected: float | None) -> list[dict]:
    specs = []
    if "screen" in phases:
        for kappa in GRID_KAPPA:
            for seed in SCREEN_SEEDS:
                for fold in SCREEN_FOLDS:
                    specs.append({"config": m4_token(kappa), "seed": seed,
                                  "fold": fold, "episodes": SCREEN_EPISODES,
                                  "phase": "screen"})
    if "final" in phases:
        if m4_selected is None:
            raise ValueError("final phase requires a selected M4 grid point")
        for seed in FINAL_SEEDS:
            for fold in FINAL_FOLDS:
                specs.append({"config": m4_token(m4_selected), "seed": seed,
                              "fold": fold, "episodes": FINAL_EPISODES,
                              "phase": "final"})
    return specs


# ------------------------------------------------------------------- worker

def load_fold_classifier(fold: int):
    import torch
    from src.models.classifier import VolumeClassifier
    ckpt = torch.load(RESEARCH_DATA / "data" / "probes" / f"fold{fold}" /
                      "classifier.pt", weights_only=True)
    clf = VolumeClassifier()
    clf.load_state_dict(ckpt["classifier"])
    clf.eval()
    for p in clf.parameters():
        p.requires_grad_(False)
    return clf


def build_env(cfg: dict, fold: int, split: str, clf):
    from src.env.oct_navigation_env_v21 import OCTNavigationEnvV21
    emb_dir = RESEARCH_DATA / "data" / "embeddings_folds" / f"fold{fold}"
    csv = RESEARCH_DATA / "data" / "folds" / f"fold{fold}_{split}.csv"
    return OCTNavigationEnvV21(emb_dir, csv, classifier=clf,
                               max_steps=cfg["max_steps"], **cfg["env"])


class DivergenceError(RuntimeError):
    """NaN/inf reward or loss, or |Q| beyond Q_EXPLOSION_ABS (Phase-1
    protocol section 7 kept: divergence -> run marked failed, no restart)."""


def validate_held_out(env_val, agent) -> dict:
    """Greedy masked rollout on every held-out-fold volume, deterministic
    order and seeds (Phase-1 convention kept). Returns validation metrics,
    including the premature-STOP rate (stopped with k < 2 — the frozen
    definition) needed by the predeclared M4 selection tie-break."""
    rewards, n_trunc, n_stop, n_premature, n_sel = [], 0, 0, 0, []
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
        n_premature += bool(term and len(env_val.selected) < 2)
        n_sel.append(len(env_val.selected))
    r = np.asarray(rewards, dtype=float)
    if not np.all(np.isfinite(r)):
        raise DivergenceError("non-finite validation episode reward")
    return {"mean_reward": float(r.mean()), "std_reward": float(r.std()),
            "min_reward": float(r.min()), "max_reward": float(r.max()),
            "n_volumes": int(r.size),
            "trunc_rate": n_trunc / r.size, "stop_rate": n_stop / r.size,
            "premature_stop_rate": n_premature / r.size,
            "mean_n_selected": float(np.mean(n_sel))}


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
        # deterministic per-run seeding: all three streams
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        torch.set_num_threads(args.threads)

        cfg_path, cfg = resolve_config(token)
        probe_path = RESEARCH_DATA / "data" / "probes" / f"fold{fold}" / \
            "classifier.pt"
        emb_dir = RESEARCH_DATA / "data" / "embeddings_folds" / f"fold{fold}"
        git, dirty = git_head()
        manifest.update({
            "config_path": str(cfg_path.relative_to(V21_ROOT)),
            "config_sha256": config_sha256(cfg),
            "resolved_config": cfg,
            "git_head": git, "git_dirty": dirty,
            "data_root": str(RESEARCH_DATA),
            "data_root_note": ("read-only v21_research tree "
                               "(pre-registration section 9)"),
            "probe_path": str(probe_path),
            "probe_md5": md5_of(probe_path),
            "embeddings_dir": str(emb_dir),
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
                      "trunc_rate,stop_rate,premature_stop_rate,"
                      "mean_n_selected,n_volumes,max_abs_q\n")

        best = None  # (mean_reward, episode, trunc_rate, premature_rate)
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
                val_csv.write(
                    f"{ep},{v['mean_reward']:.6f},{v['std_reward']:.6f},"
                    f"{v['min_reward']:.6f},{v['max_reward']:.6f},"
                    f"{v['trunc_rate']:.4f},{v['stop_rate']:.4f},"
                    f"{v['premature_stop_rate']:.4f},"
                    f"{v['mean_n_selected']:.3f},{v['n_volumes']},"
                    f"{qmax:.4f}\n")
                val_csv.flush()
                # best-validation-reward selection; strictly-greater update
                # keeps the EARLIER episode on ties (Phase-1 convention kept)
                if best is None or v["mean_reward"] > best[0]:
                    best = (v["mean_reward"], ep, v["trunc_rate"],
                            v["premature_stop_rate"])
                    agent.save(out_dir / "ckpt_best.pt", episode=ep,
                               meta={"run_id": rid, "val": v})
                print(f"[{rid}] ep {ep}/{episodes} "
                      f"val_reward {v['mean_reward']:.4f} "
                      f"trunc {v['trunc_rate']:.2f} "
                      f"premature {v['premature_stop_rate']:.2f} "
                      f"eps {agent.eps:.3f}", flush=True)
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
                         "trunc_rate": best[2],
                         "premature_stop_rate": best[3]},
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
    if not RUN_LOG.exists():
        with open(RUN_LOG, "w") as f:
            f.write("# V2.1 FINALIZATION RUN LOG (M4)\n\n"
                    "Every run command executed in this workspace (Phase-1 "
                    "protocol section 11 convention kept).\n\n"
                    "Python: "
                    "`C:\\Users\\you\\Desktop\\Drlkimi\\tools\\tools\\python.exe` "
                    "(torch CPU). Data read-only from v21_research "
                    "(pre-registration section 9).\n\n"
                    "| date | command | purpose | result |\n"
                    "|---|---|---|---|\n")
    with open(RUN_LOG, "a") as f:
        for r in rows:
            f.write(r.rstrip("\n") + "\n")


def run_log_row(cmd: str, purpose: str, result: str) -> str:
    when = datetime.now().strftime("%Y-%m-%d")
    return f"| {when} | `{cmd}` | {purpose} | {result} |"


def worker_cmd(spec: dict, attempt: int, out_root: Path | None) -> list[str]:
    rid_extra = ["--out-root", str(out_root)] if out_root else []
    return [sys.executable, str(V21_ROOT / "scripts" / "train_m4.py"),
            "--worker", "--config-token", spec["config"],
            "--seed", str(spec["seed"]), "--fold", str(spec["fold"]),
            "--episodes", str(spec["episodes"]), "--phase", spec["phase"],
            "--attempt", str(attempt), "--threads", "2"] + rid_extra


def select_m4(run_root: Path) -> dict:
    """Gate-aware screen selection (sealed pre-registration section 5):
    (i) discard grid points whose mean screen-fold validation truncation
    > 0.25; (ii) among the rest, highest mean held-out validation reward;
    (iii) ties -> lower premature-STOP rate -> smaller kappa. If NO grid
    point passes (i): screen-failed, NO final matrix (section 7 fallback).
    """
    points: dict[float, list[dict]] = {k: [] for k in GRID_KAPPA}
    for d in sorted(run_root.glob("m4_kappa_k*__screen")):
        m = load_manifest(d)
        if not m or m.get("status") != "completed":
            continue
        gp = m["resolved_config"]["grid_point"]
        points.setdefault(float(gp["kappa"]), []).append(m)
    table = []
    for kappa in GRID_KAPPA:
        runs = points.get(kappa, [])
        folds = sorted(r["fold"] for r in runs)
        if folds != list(SCREEN_FOLDS):
            raise RuntimeError(f"screen incomplete for kappa {kappa}: "
                               f"folds present {folds}")
        table.append({
            "kappa": kappa, "token": m4_token(kappa),
            "mean_val_reward": float(np.mean(
                [r["best_val"]["mean_reward"] for r in runs])),
            "mean_trunc_rate": float(np.mean(
                [r["best_val"]["trunc_rate"] for r in runs])),
            "mean_premature_stop_rate": float(np.mean(
                [r["best_val"]["premature_stop_rate"] for r in runs])),
            "folds": folds,
            "per_fold": [{"fold": r["fold"],
                          "best_val_reward": r["best_val"]["mean_reward"],
                          "best_val_episode": r["best_val"]["episode"],
                          "trunc_rate": r["best_val"]["trunc_rate"],
                          "premature_stop_rate":
                              r["best_val"]["premature_stop_rate"]}
                         for r in runs]})
    # predeclared rule trace, applied in order
    survivors = [r for r in table if r["mean_trunc_rate"] <= TRUNC_GATE]
    discarded = [r for r in table if r["mean_trunc_rate"] > TRUNC_GATE]
    sel = {"criterion": (
               "pre-registration section 5 (gate-aware): (i) discard kappa "
               "points with mean screen-fold validation truncation > 0.25; "
               "(ii) among the rest, highest mean held-out validation "
               "reward; (iii) ties -> lower premature-STOP rate -> smaller "
               "kappa. If none passes (i): screen-failed, no final matrix, "
               "fallback to M1 (section 7)."),
           "trunc_gate": TRUNC_GATE,
           "table": table,
           "discarded_by_gate_i": [
               {"kappa": r["kappa"], "mean_trunc_rate": r["mean_trunc_rate"]}
               for r in discarded],
           "selected_utc": utcnow()}
    if not survivors:
        sel["status"] = "screen_failed"
        sel["selected"] = None
        sel["fallback"] = ("M1 (only Phase-1 arm passing all five gates), "
                           "per pre-registration section 7")
    else:
        survivors.sort(key=lambda r: (-r["mean_val_reward"],
                                      r["mean_premature_stop_rate"],
                                      r["kappa"]))
        sel["status"] = "selected"
        sel["selected"] = survivors[0]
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
               "episode_budget": EPISODE_BUDGET, "episode_cap": EPISODE_CAP,
               "total_run_wall_sec": total_wall,
               "per_config": per_config, "summarized_utc": utcnow()}
    with open(SUMMARY_JSON, "w") as f:
        json.dump(summary, f, indent=2)
    return summary


def run_matrix(specs: list[dict], run_root: Path, jobs: int, t_start,
               out_root_arg, stats) -> None:
    """Launch/finish loop shared by the screen and final phases (same
    mechanics as the Phase-1 driver: <=jobs workers, one retry for
    infrastructure faults only, single-writer RUN_LOG, wall cap)."""
    pending = specs
    procs: dict[str, subprocess.Popen] = {}
    log_handles = {}
    run_rows: list[str] = []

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

    def finish(rid, spec, rc, idx):
        log_handles.pop(rid).close()
        m = load_manifest(run_root / rid) or {}
        status = m.get("status", "failed")
        if status == "completed":
            stats["completed"] += 1
            bv = m["best_val"]
            result = (f"OK: {m['episodes_completed']} eps, best_val "
                      f"{bv['mean_reward']:.4f} @ ep {bv['episode']} "
                      f"(trunc {bv['trunc_rate']:.2f}, premature "
                      f"{bv['premature_stop_rate']:.2f}), wall "
                      f"{m['wall_time_sec']:.0f}s -> results/runs/{rid}/")
        else:
            fclass = m.get("failure_class", "infrastructure")
            reason = m.get("failure_reason", f"worker exit code {rc}")
            # Phase-1 failure rules kept: at most 2 attempts, second ONLY
            # for documented infrastructure faults; divergence never retried
            if fclass == "infrastructure" and spec.get("_attempt", 1) == 1 \
                    and rc != 2:
                stats["retried"] += 1
                spec["_attempt"] = 2
                append_run_log([run_log_row(
                    spec["_cmd"], f"M4 run {rid} attempt 1",
                    f"FAILED (infrastructure): {reason} -> retrying once")])
                pending.insert(idx, spec)  # re-queue as next to launch
                print(f"RETRY {rid} (infrastructure fault: {reason})",
                      flush=True)
                return
            stats["failed"] += 1
            result = (f"FAILED ({fclass}, attempt {spec.get('_attempt', 1)}, "
                      f"no further retry): {reason}")
        run_rows.append(run_log_row(
            spec.get("_cmd", "train_m4.py --worker"),
            f"M4 run {rid} (attempt {spec.get('_attempt', 1)})", result))
        append_run_log(run_rows)
        run_rows.clear()

    idx = 0
    while idx < len(pending) or procs:
        while idx < len(pending) and len(procs) < jobs:
            elapsed_h = (time.perf_counter() - t_start) / 3600.0
            if elapsed_h > WALL_CAP_H:
                msg = (f"WALL CAP {WALL_CAP_H}h exceeded ({elapsed_h:.2f}h): "
                       f"stopping launches with {len(pending) - idx} runs "
                       f"unstarted (pre-registration section 8 hard stop)")
                print(msg, flush=True)
                append_run_log([run_log_row(
                    "python scripts/train_m4.py", "wall-cap stop", msg)])
                del pending[idx:]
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
                finish(rid, spec, rc, idx)


def driver_main(args) -> int:
    jobs = min(args.jobs, MAX_JOBS)
    if jobs != args.jobs:
        print(f"--jobs capped at {MAX_JOBS} (pre-registration section 8)",
              flush=True)
    run_root = Path(args.out_root) if args.out_root else RUNS_ROOT
    run_root.mkdir(parents=True, exist_ok=True)
    phases = set(args.phases.split(",")) if args.phases else \
        {"screen", "final"}
    out_root_arg = Path(args.out_root) if args.out_root else None

    if args.select_only:
        sel = select_m4(run_root)
        print(json.dumps({k: sel[k] for k in ("status", "selected",
                                              "discarded_by_gate_i")},
                         indent=2), flush=True)
        return 0 if sel["status"] == "selected" else 4

    # M4 selection must exist before the final phase can be scheduled
    m4_selected = None
    if "final" in phases and "screen" not in phases:
        if SELECTION_JSON.exists():
            with open(SELECTION_JSON) as f:
                s = json.load(f)
            if s["status"] != "selected":
                print(f"M4 screen status is '{s['status']}': NO final matrix "
                      "is run (pre-registration sections 5/7)", flush=True)
                return 4
            m4_selected = float(s["selected"]["kappa"])
        else:
            print("final phase requested but no screen selection; run the "
                  "screen phase first", flush=True)
            return 1

    specs = build_matrix(phases - {"final"}, None)
    if "final" in phases and "screen" not in phases:
        specs += build_matrix({"final"}, m4_selected)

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
          f"planned {planned}, budget {EPISODE_BUDGET}, cap {EPISODE_CAP}",
          flush=True)
    if args.dry_run:
        for s in pending:
            print("  PENDING", s["run_id"], s["episodes"], flush=True)
        return 0

    # hard episode cap; descope (pre-registration section 8): drop to seeds
    # {0,1}, documented in RUN_LOG if triggered
    if episodes_done + planned > EPISODE_CAP:
        kept = [s for s in pending if s["seed"] in (0, 1)]
        msg = (f"DESCOPE triggered (section 8): dropped seed 2 "
               f"({planned} -> {sum(s['episodes'] for s in kept)} planned "
               f"episodes)")
        print(msg, flush=True)
        append_run_log([run_log_row(
            "python scripts/train_m4.py (descope)", "section 8 descope",
            msg)])
        pending = kept

    t_start = time.perf_counter()
    stats = {"completed": 0, "failed": 0, "retried": 0}

    run_matrix(pending, run_root, jobs, t_start, out_root_arg, stats)

    # Screen selection, then final phase (if requested in this invocation)
    screen_status = None
    if "screen" in phases and "final" in phases:
        sel = select_m4(run_root)
        screen_status = sel["status"]
        if sel["status"] == "selected":
            s = sel["selected"]
            append_run_log([run_log_row(
                "python scripts/train_m4.py --select-only",
                "M4 screen selection (pre-registration section 5)",
                f"selected {s['token']} (mean val reward "
                f"{s['mean_val_reward']:.4f}, trunc {s['mean_trunc_rate']:.3f}"
                f", premature {s['mean_premature_stop_rate']:.3f}) "
                f"-> results/runs/m4_selection.json")])
            print(f"M4 SELECTED: {s['token']} "
                  f"(mean val reward {s['mean_val_reward']:.4f}, "
                  f"trunc {s['mean_trunc_rate']:.3f})", flush=True)
            final_specs = build_matrix({"final"}, float(s["kappa"]))
            for sp in final_specs:
                sp["run_id"] = run_id_of(sp)
            final_specs = [sp for sp in final_specs
                           if not valid_completed_manifest(
                               run_root / sp["run_id"], sp["episodes"])]
            run_matrix(final_specs, run_root, jobs, t_start, out_root_arg,
                       stats)
        else:
            msg = ("M4 SCREEN-FAILED: no kappa grid point passed the "
                   "truncation gate (section 5(i)); NO final matrix is run; "
                   "fallback = M1 (section 7)")
            print(msg, flush=True)
            append_run_log([run_log_row(
                "python scripts/train_m4.py --select-only",
                "M4 screen selection (pre-registration section 5)", msg)])

    summary = campaign_summary(run_root)
    wall_h = (time.perf_counter() - t_start) / 3600.0
    print(f"M4 CAMPAIGN DONE: {stats['completed']} completed, "
          f"{stats['failed']} failed, {stats['retried']} retried | "
          f"episodes {summary['total_episodes']} (budget {EPISODE_BUDGET}, "
          f"cap {EPISODE_CAP}) | driver wall {wall_h:.2f}h", flush=True)
    append_run_log([run_log_row(
        "python scripts/train_m4.py " +
        " ".join(sys.argv[1:]).replace("`", "'"),
        "M4 campaign invocation summary",
        f"completed {stats['completed']}, failed {stats['failed']}, "
        f"retried {stats['retried']}, episodes {summary['total_episodes']}, "
        f"screen status {screen_status}, driver wall {wall_h:.2f}h")])
    if stats["failed"]:
        return 3
    if screen_status == "screen_failed":
        return 4
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--config-token")
    ap.add_argument("--seed", type=int, action="append")
    ap.add_argument("--fold", type=int, action="append")
    ap.add_argument("--episodes", type=int)
    ap.add_argument("--phase", default="screen")
    ap.add_argument("--attempt", type=int, default=1)
    ap.add_argument("--threads", type=int, default=2,
                    help="torch CPU threads per worker (default 2)")
    ap.add_argument("--val-every", type=int, default=VAL_EVERY)
    ap.add_argument("--jobs", type=int, default=MAX_JOBS)
    ap.add_argument("--phases", help="comma list: screen,final")
    ap.add_argument("--out-root", help="override results/runs (testing only)")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--select-only", action="store_true",
                    help="recompute the M4 screen selection from manifests")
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
