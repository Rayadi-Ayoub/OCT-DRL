"""Phase-1 SELECT/STOP semantic audit (reports/01_select_stop_audit.md).

Runs 12 scripted interaction cases against OCTNavigationEnv and records
exact environment behavior: positions, selections, visited sets, pooled
representation, classifier input/output, rewards, termination reasons.

Nothing here modifies checkpoints or results. Read-only w.r.t. V1.
"""

import json
from pathlib import Path

import numpy as np
import torch

from src.env.oct_navigation_env import OCTNavigationEnv, EMB_SUFFIX
from src.models.classifier import VolumeClassifier

ROOT = Path(__file__).resolve().parent.parent
A_SELECT, A_STOP = 6, 7
MOVE = {-32: 0, -8: 1, -1: 2, 1: 3, 8: 4, 32: 5}


def summarize_vec(v: np.ndarray) -> dict:
    return {"shape": list(v.shape), "l2_norm": float(np.linalg.norm(v)),
            "min": float(v.min()), "max": float(v.max()),
            "n_nonzero": int(np.count_nonzero(v))}


def describe(env, cls, extra=None) -> dict:
    g = env.g
    feats = env.probe_feats()
    with torch.no_grad():
        logits = cls(feats).float()
        probs = torch.softmax(logits, dim=-1)
    pred = int(logits.argmax().item())
    d = {
        "t": env.t,
        "pos": int(env.pos),
        "n_slices": int(env.n),
        "selected": list(map(int, env.selected)),
        "visited_positions (chronological)": list(map(int, env.visited_positions)),
        "visited unique": sorted(set(map(int, env.visited_positions))),
        "g (pooled selected)": summarize_vec(g),
        "probe_feats": summarize_vec(feats.squeeze(0).numpy()),
        "classifier logits": [round(float(x), 4) for x in logits.flatten()],
        "classifier P(AMD),P(DME)": [round(float(x), 4) for x in probs.flatten()],
        "predicted class": pred,
        "true label": int(env.label),
        "prediction correct": bool(pred == env.label),
        "episode_reward": round(float(env.episode_reward), 4),
    }
    if extra:
        d.update(extra)
    return d


def run_case(env, cls, actions, volume_idx=0, force_pos=None):
    """Scripted episode. Records state after every step."""
    env.reset(options={"volume_idx": volume_idx})
    if force_pos is not None:
        env.pos = int(force_pos)
    trace = [{"event": "reset", **describe(env, cls)}]
    term = trunc = False
    for i, a in enumerate(actions):
        _, r, term, trunc, _ = env.step(a)
        name = "SELECT" if a == A_SELECT else "STOP" if a == A_STOP \
            else f"MOVE {[-32, -8, -1, 1, 8, 32][a]}"
        trace.append({"event": f"step {i+1}: {name}", "reward": round(float(r), 4),
                      **describe(env, cls)})
        if term or trunc:
            break
    reason = ("STOP (terminated)" if term else
              "max_steps (truncated)" if trunc else
              "script ended without termination")
    trace.append({"event": "termination", "reason": reason})
    return trace


def main():
    torch.manual_seed(0)
    ck = torch.load(ROOT / "checkpoints/classifier.pt", weights_only=True)
    cls = VolumeClassifier()
    cls.load_state_dict(ck["classifier"])
    cls.eval()
    for p in cls.parameters():
        p.requires_grad_(False)

    env = OCTNavigationEnv(ROOT / "data/embeddings", ROOT / "data/splits/train.csv",
                           classifier=cls, max_steps=64, random_start=False)

    out = {}

    # -- cases 1-12 on volume 0 (AMD0101, 512 slices, label 0) --------------
    out["case_01_reset_STOP"] = run_case(env, cls, [A_STOP])
    out["case_02_reset_SELECT_STOP"] = run_case(env, cls, [A_SELECT, A_STOP])
    out["case_03_reset_MOVE_STOP"] = run_case(env, cls, [MOVE[1], A_STOP])
    out["case_04_reset_MOVE_SELECT_STOP"] = run_case(env, cls, [MOVE[1], A_SELECT, A_STOP])
    out["case_05_reset_SELECT_SELECT_STOP"] = run_case(env, cls, [A_SELECT, A_SELECT, A_STOP])
    out["case_06_repeated_SELECT_same_slice"] = run_case(env, cls, [A_SELECT, A_SELECT, A_SELECT])
    # 7: at pos 5, move -32 -> clamp to 0, then -1 twice (clamped, visited)
    out["case_07_left_boundary"] = run_case(env, cls, [MOVE[-32], MOVE[-1], MOVE[-1]],
                                            force_pos=5)
    # 8: at n-5, move +32 -> clamp to n-1, then +1 again
    out["case_08_right_boundary"] = run_case(env, cls, [MOVE[32], MOVE[1], MOVE[1]],
                                             force_pos=env.df.iloc[0]["n_slices"] - 5)
    # 9: max episode length - 64 single-slice moves
    out["case_09_max_episode"] = run_case(env, cls, [MOVE[1]] * 64)
    # 10 == case 1 essentially but explicit
    out["case_10_STOP_empty_selection"] = run_case(env, cls, [A_STOP])
    out["case_11_STOP_after_one"] = run_case(env, cls, [A_SELECT, A_STOP])
    out["case_12_STOP_after_many"] = run_case(env, cls,
                                              [MOVE[1], A_SELECT, MOVE[8], A_SELECT,
                                               MOVE[-1], A_SELECT, A_STOP])

    # 1b: STOP-at-reset on a DME volume (label 1) - zero-vector guess is right
    dme_idx = int(env.df.index[env.df.label == 1][0])
    out["case_01b_reset_STOP_DME_volume"] = run_case(env, cls, [A_STOP], volume_idx=dme_idx)

    # -- zero-vector prediction across ALL train volumes (question G) --------
    zpred = {}
    zeros = torch.zeros(1, 512)
    preds, correct = [], []
    for vi in range(len(env.df)):
        env.reset(options={"volume_idx": vi})
        with torch.no_grad():
            p = int(cls(zeros).argmax().item())
        preds.append(p)
        correct.append(int(p == env.label))
    zpred["zero_vector_prediction_per_volume"] = preds
    zpred["labels"] = [int(env.df.iloc[vi]["label"]) for vi in range(len(env.df))]
    zpred["n_volumes"] = len(env.df)
    zpred["zero_pred_accuracy"] = float(np.mean(correct))
    zpred["zero_pred_class_counts"] = {str(c): int(preds.count(c)) for c in set(preds)}
    out["zero_vector_analysis"] = zpred

    # -- single random-slice prediction accuracy (context for G) -------------
    rng = np.random.default_rng(0)
    sp = []
    for vi in range(len(env.df)):
        env.reset(options={"volume_idx": vi})
        i = int(rng.integers(0, env.n))
        with torch.no_grad():
            p = int(cls(torch.from_numpy(env.z[i]).float().unsqueeze(0)).argmax().item())
        sp.append(int(p == env.label))
    out["single_random_slice_accuracy"] = float(np.mean(sp))

    Path(ROOT / "reports").mkdir(exist_ok=True)
    dest = ROOT / "reports/audit_raw.json"
    with open(dest, "w") as f:
        json.dump(out, f, indent=2, default=str)
    print(f"written -> {dest}")


if __name__ == "__main__":
    main()
