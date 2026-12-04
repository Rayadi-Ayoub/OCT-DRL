"""A4: Oscillation mechanism — reconstruct AMD3702's ±32 loop from the §14A
artifacts (read-only), compute the loop's net reward under frozen Reward V2,
dump Q-values along the loop, and test immediate-reversal action masking
with the frozen checkpoints (greedy rollout, no training).

Replicates §14A episode execution exactly: same env kwargs, same reset
(volume_idx + start_pos), greedy argmax-Q, DuelingQNet loaded from
runs/5c_level6/C4_step_high/seed*/checkpoints/agent_ep3000.pt (the exact
checkpoints §14A used, per results/5d_adaptivity/*/adaptivity_result.json
metadata).
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
OUT = Path(__file__).resolve().parent / "out"
OUT.mkdir(exist_ok=True)

from src.env.oct_navigation_env import (ACTION_NAMES, ACTIONS,  # noqa: E402
                                        OCTNavigationEnv)
from src.models.dqn import DuelingQNet  # noqa: E402
from src.training.baselines import _load_classifier  # noqa: E402

ENV_KW = dict(reward_version="v2", w_clinical=1.0, w_lesion=2.0,
              step_cost=0.02, revisit_pen=0.05, w_terminal=1.0,
              invalid_pen=0.05, evidence_noise=0.0, max_steps=64)
STEP_COST, REVISIT_PEN = 0.02, 0.05
# frozen checkpoint per model, per results/5d_adaptivity/*/adaptivity_result.json
# metadata (== the final-test frozen checkpoints)
MODELS = {"C4-S1": ("seed1", "3000"), "C4-S2": ("seed2", "4500"),
          "C4-S3": ("seed3", "4000")}


def reconstruct_reward(traj):
    """Exact V2 reward of a move-only (possibly SELECT-containing) trajectory
    replayed from start_pos, using env transition rules. Only movement steps
    are scored here — verified against the env for the AMD3702 traces, which
    contain no successful SELECT except R2 of C4-S1 (handled separately)."""
    pos = traj["start_pos"]
    visited = {pos}
    r = 0.0
    n_rev = 0
    positions = [pos]
    for a in traj["action_sequence"]:
        d = ACTIONS[a]
        if d in ("SELECT", "STOP"):
            return None, None, None  # not move-only; handled by env replay
        new = int(np.clip(pos + d, 0, traj["actual_depth"] - 1))
        r -= STEP_COST
        if new != pos and new in visited:
            r -= REVISIT_PEN
            n_rev += 1
        pos = new
        visited.add(pos)
        positions.append(pos)
    return r, n_rev, positions


def load_q(model_id):
    seed, ep = MODELS[model_id]
    ckpt_path = (ROOT / "runs/5c_level6/C4_step_high" / seed
                 / "checkpoints" / f"agent_ep{ep}.pt")
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    net = DuelingQNet(1042)
    net.load_state_dict(ckpt["q"])
    net.eval()
    for p in net.parameters():
        p.requires_grad_(False)
    return net


def qvals(net, state):
    with torch.no_grad():
        return net(torch.from_numpy(state).float().unsqueeze(0))[0].numpy()


def main():
    results = {"loop_reward_accounting": {}, "q_along_loop": {},
               "masked_rollout": {}, "amd3702_slice_context": {}}

    # ---- 1. extract AMD3702 trajectories + reconstruct rewards ------------
    trajs = {}
    for mid in MODELS:
        d = json.load(open(ROOT / "results/5d_adaptivity" / mid
                           / "adaptivity_result.json"))
        seed, ep = MODELS[mid]
        assert d["metadata"]["checkpoint_path"].endswith(
            f"{seed}/checkpoints/agent_ep{ep}.pt"), \
            d["metadata"]["checkpoint_path"]
        for t in d["per_trajectory"]:
            if t["volume_id"] == "AMD3702":
                trajs[(mid, t["restart_id"])] = t

    for (mid, rid), t in sorted(trajs.items()):
        r, n_rev, positions = reconstruct_reward(t)
        entry = {"termination": t["termination_type"],
                 "n_steps": t["n_steps"], "n_revisits": t["n_revisits"],
                 "n_unique_visited": t["n_unique_visited"],
                 "n_selected": t["n_selected"],
                 "reconstructed_move_only_reward": r,
                 "note": None}
        if r is None:
            entry["note"] = ("contains SELECT/STOP; scored via env replay "
                             "in section 2")
        else:
            # per-cycle economics of the 2-move ±32 loop once both cells
            # are visited: each move = -step_cost -revisit_pen = -0.07
            entry["per_loop_cycle_reward_2_moves"] = -2 * (STEP_COST + REVISIT_PEN)
            entry["per_move_reward_in_loop"] = -(STEP_COST + REVISIT_PEN)
        results["loop_reward_accounting"][f"{mid}/R{rid}"] = entry

    # ---- 2. Q-values along the loop + reward via env replay ----------------
    clf = _load_classifier(ROOT / "checkpoints/classifier.pt")
    emb_dir = ROOT / "data/embeddings"
    split = ROOT / "data/splits/val.csv"

    for (mid, rid), t in sorted(trajs.items()):
        env = OCTNavigationEnv(emb_dir, split, classifier=clf,
                               random_start=True, device="cpu", **ENV_KW)
        net = load_q(mid)
        state, _ = env.reset(seed=int(t["reset_seed"]),
                             options={"volume_idx": int(t["volume_index"]),
                                      "start_pos": int(t["start_pos"])})
        qlog = []
        tot_r = 0.0
        for a in t["action_sequence"]:
            q = qvals(net, state)
            qlog.append({
                "pos": env.pos,
                "q": {ACTION_NAMES[i]: round(float(q[i]), 4)
                      for i in range(8)},
                "argmax": ACTION_NAMES[int(q.argmax())],
                "taken": ACTION_NAMES[a],
                "q_taken": round(float(q[a]), 4),
                "q_SELECT": round(float(q[6]), 4),
                "q_STOP": round(float(q[7]), 4),
                "q_taken_minus_q_SELECT": round(float(q[a] - q[6]), 4),
            })
            state, r, term, trunc, _ = env.step(a)
            tot_r += r
        results["q_along_loop"][f"{mid}/R{rid}"] = {
            "env_replay_total_reward": tot_r,
            "n_steps": len(qlog),
            "frac_steps_argmax_is_move": float(np.mean(
                [e["argmax"] not in ("SELECT", "STOP") for e in qlog])),
            "frac_steps_q_taken_gt_q_SELECT": float(np.mean(
                [e["q_taken"] > e["q_SELECT"] for e in qlog])),
            "mean_q_SELECT": float(np.mean([e["q_SELECT"] for e in qlog])),
            "mean_q_STOP": float(np.mean([e["q_STOP"] for e in qlog])),
            "mean_q_taken": float(np.mean([e["q_taken"] for e in qlog])),
            "first_6_states": qlog[:6],
            "last_2_states": qlog[-2:],
        }

    # ---- 3. masked rollout: forbid moves returning to the position visited
    # at the immediately previous step (immediate-reversal mask) ------------
    for (mid, rid), t in sorted(trajs.items()):
        env = OCTNavigationEnv(emb_dir, split, classifier=clf,
                               random_start=True, device="cpu", **ENV_KW)
        net = load_q(mid)
        state, _ = env.reset(seed=int(t["reset_seed"]),
                             options={"volume_idx": int(t["volume_index"]),
                                      "start_pos": int(t["start_pos"])})
        seq, tot_r = [], 0.0
        while True:
            q = qvals(net, state).copy()
            # immediate-reversal mask: a movement action whose landing
            # position == position visited at t-1
            if len(env.visited_positions) >= 2:
                prev = env.visited_positions[-2]
                for i, d in enumerate(ACTIONS[:6]):
                    if int(np.clip(env.pos + d, 0, env.n - 1)) == prev \
                            and env.pos + d != env.pos:
                        q[i] = -np.inf
            a = int(q.argmax())
            seq.append(a)
            state, r, term, trunc, _ = env.step(a)
            tot_r += r
            if term or trunc:
                break
        results["masked_rollout"][f"{mid}/R{rid}"] = {
            "actions": [ACTION_NAMES[a] for a in seq],
            "n_steps": env.t,
            "termination_type": env.termination_type,
            "n_selected": len(env.selected),
            "selected": list(env.selected),
            "n_revisits": env.n_revisits,
            "total_reward": tot_r,
            "correct": env.correct,
            "n_unique_visited": len(env.unique_visited),
        }

    # ---- 4. AMD3702 slice context (Phase-4 artifact, val volume) ----------
    sp = pd.read_csv(ROOT / "results/phase4/slice_predictions.csv")
    sub = sp[sp.volume_id == "AMD3702"].sort_values("slice_index")
    loop_positions = sorted({p for (mid, rid), t in trajs.items()
                             for p in [t["start_pos"]]}) 
    burden_top = sub.nlargest(5, "lesion_burden")[
        ["slice_index", "lesion_burden", "true_class_probability", "correct"]]
    results["amd3702_slice_context"] = {
        "split": str(sub.split.iloc[0]),
        "n_slices": int(len(sub)),
        "slice_acc": float(sub.correct.mean()),
        "frac_lesion_positive": float(sub.lesion_positive.mean()),
        "max_burden": float(sub.lesion_burden.max()),
        "argmax_burden_slice": int(sub.lesion_burden.idxmax()
                                   and sub.lesion_burden.values.argmax()),
        "top5_burden_slices": burden_top.to_dict("records"),
        "central_slice_index": int(len(sub) // 2),
        "central_slice_correct": bool(sub.correct.iloc[len(sub) // 2]),
        "central_slice_p_true": float(
            sub.true_class_probability.iloc[len(sub) // 2]),
    }

    out_path = OUT / "a4_oscillation.json"
    out_path.write_text(json.dumps(results, indent=1))
    print(out_path)
    print(json.dumps(results["loop_reward_accounting"], indent=1))
    for k, v in results["q_along_loop"].items():
        print(k, {kk: vv for kk, vv in v.items()
                  if kk not in ("first_6_states", "last_2_states")})
    print(json.dumps(results["masked_rollout"], indent=1))
    print(json.dumps(results["amd3702_slice_context"], indent=1))


if __name__ == "__main__":
    main()
