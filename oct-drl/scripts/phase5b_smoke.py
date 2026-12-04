"""Phase 5B — controlled smoke check for Reward V2 (NOT training, NOT metrics).

Runs scripted deterministic episodes on synthetic volumes through both
reward versions, prints the A–G behavior checks (5B directive 18) and the
V1-vs-V2 semantic comparison table (directive 19), then runs one episode on
a real TRAIN volume with the genuine frozen, md5-verified classifier to
confirm the real classifier path under Reward V2. No agent is trained; no
performance numbers are computed; the test split is not touched.

Run from repo root:
    python -m scripts.phase5b_smoke
"""

import hashlib
import math
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.env.oct_navigation_env import OCTNavigationEnv  # noqa: E402
from src.models.classifier import VolumeClassifier  # noqa: E402

A_MOVE = {"-32": 0, "-8": 1, "-1": 2, "+1": 3, "+8": 4, "+32": 5}
A_SELECT, A_STOP = 6, 7
X08 = math.log(4.0)   # softmax([X08, 0])[0] = 0.8
CLASSIFIER_MD5 = "76b468f6c7690f2669bb39de64f77fcd"  # Phase-0 record


class LinearProbe(torch.nn.Module):
    """Deterministic probe: logits = [scale * mean(z)[0], 0] -> p_true = 0.8."""

    def __init__(self, scale):
        super().__init__()
        self.scale = float(scale)

    def forward(self, z):
        m = z.reshape(-1, 512).mean(dim=0)
        x = self.scale * m[0]
        return torch.stack([x, torch.zeros_like(x)])


def _write_volume(emb_dir, name, burdens):
    burdens = np.asarray(burdens, dtype=np.float32)
    z = np.zeros((len(burdens), 512), dtype=np.float32)
    z[:, 0] = 1.0
    torch.save({"emb": torch.from_numpy(z), "burden": torch.from_numpy(burdens)},
               emb_dir / f"{name}.emb.pt")


def make_synthetic(tmp):
    emb = tmp / "emb"
    emb.mkdir()
    _write_volume(emb, "SYN", [0.0] * 12 + [0.1, 0.2, 0.3, 0.4])  # B_v = 1.0
    csv = tmp / "split.csv"
    pd.DataFrame([{"name": "SYN", "disease": "AMD", "labeled": True,
                   "label": 0}]).to_csv(csv, index=False)
    return emb, csv


def fresh_env(emb, csv, version):
    env = OCTNavigationEnv(emb, csv, classifier=LinearProbe(X08),
                           random_start=False, reward_version=version)
    env.reset(seed=0, options={"volume_idx": 0})
    return env


def fmt(comps):
    return ("  clinical={:+.4f} lesion={:+.4f} step={:+.4f} revisit={:+.4f} "
            "terminal={:+.4f} invalid={:+.4f}").format(
        comps["r_clinical"], comps["r_lesion"], comps["r_step"],
        comps["r_revisit"], comps["r_terminal"], comps["r_invalid"])


def smoke_scenarios(emb, csv):
    print("== Smoke scenarios A-G (Reward V2, synthetic volume SYN, "
          "B_v=1.0, p_true=0.8) ==")
    # A. move repeatedly without selecting -> accumulated negative cost
    env = fresh_env(emb, csv, "v2")
    for _ in range(5):
        env.step(A_MOVE["+1"])
    print(f"A. 5 moves, no SELECT -> episode_reward={env.episode_reward:+.4f}"
          " (pure exploration cost)")

    # B. SELECT informative scan -> clinical delta visible
    env = fresh_env(emb, csv, "v2")
    _, r, *_ = env.step(A_SELECT)
    c = env.reward_history[-1]["components"]
    print(f"B. SELECT -> r={r:+.4f}{fmt(c)}"
          f"  [log(0.8)-log(0.5)={math.log(1.6):+.4f} expected clinical]")

    # C. SELECT novel lesion-positive scan -> positive coverage delta
    env = fresh_env(emb, csv, "v2")
    env.pos = 14                      # burden 0.3
    _, r, *_ = env.step(A_SELECT)
    c = env.reward_history[-1]["components"]
    print(f"C. SELECT burden-0.3 slice -> r={r:+.4f}{fmt(c)}"
          f"  coverage={env.coverage:.3f}")

    # D. SELECT same scan twice -> no repeated lesion gain
    env.step(A_SELECT)
    c = env.reward_history[-1]["components"]
    print(f"D. duplicate SELECT -> r={env.reward_history[-1]['reward']:+.4f}"
          f"{fmt(c)}  coverage={env.coverage:.3f} (unchanged)")

    # E. valid SELECT -> STOP -> terminal reward
    _, r, term, _, info = env.step(A_STOP)
    c = env.reward_history[-1]["components"]
    print(f"E. STOP after 1 SELECT -> r={r:+.4f}{fmt(c)}  "
          f"terminated={term} type={info['termination_type']}")

    # F. zero SELECT -> STOP -> invalid, no terminal reward
    env = fresh_env(emb, csv, "v2")
    _, r, term, _, info = env.step(A_STOP)
    print(f"F. STOP with 0 SELECT -> r={r:+.4f} terminated={term} "
          f"invalid={info.get('invalid_stop')} pred={env.pred}")

    # G. boundary movement -> no false revisit
    env = fresh_env(emb, csv, "v2")
    env.pos = 0
    _, r, *_ = env.step(A_MOVE["-1"])
    print(f"G. move -1 at pos 0 (clip) -> r={r:+.4f} "
          f"n_revisits={env.n_revisits} note={env.reward_history[-1]['note']}")


def comparison_table(emb, csv):
    print("\n== V1 vs V2 semantic comparison (same scripted actions, "
          "synthetic SYN) ==")
    rows = []

    def run(version, script):
        env = fresh_env(emb, csv, version)
        out = []
        for a in script:
            if isinstance(a, int):
                _, r, *_ = env.step(a)
                out.append((r, dict(env.reward_history[-1]["components"])))
            else:                     # ("go", pos) teleport for scripting
                env.pos = a[1]
        return env, out

    # first SELECT clinical baseline
    for v in ("v1", "v2"):
        env, out = run(v, [A_SELECT])
        rows.append(("first SELECT clinical baseline",
                     v, f"{out[0][1]['r_clinical']:+.4f}"))
    # lesion reward on a burden-0.3 slice
    for v in ("v1", "v2"):
        env, out = run(v, [("go", 14), A_SELECT])
        rows.append(("lesion reward (burden 0.3, B_v=1.0)",
                     v, f"{out[-1][1]['r_lesion']:+.4f}"))
    # repeated SELECT
    for v in ("v1", "v2"):
        env, out = run(v, [("go", 14), A_SELECT, A_SELECT])
        rows.append(("repeated SELECT (2nd)", v, f"{out[-1][0]:+.4f}"))
    # exploration cost per move
    for v in ("v1", "v2"):
        env, out = run(v, [A_MOVE["+1"]])
        rows.append(("exploration: one move", v, f"{out[0][0]:+.4f}"))
    # SELECT step cost
    for v in ("v1", "v2"):
        env, out = run(v, [("go", 14), A_SELECT])
        rows.append(("exploration: SELECT step cost",
                     v, f"{out[-1][1]['r_step']:+.4f}"))
    # terminal efficiency (SELECT once at center, STOP; n=16, 1 unique visit)
    for v in ("v1", "v2"):
        env, out = run(v, [A_SELECT, A_STOP])
        rows.append(("terminal (correct, 1 sel / 1 visited, n=16)",
                     v, f"{out[-1][0]:+.4f}"))
    # empty STOP
    for v in ("v1", "v2"):
        env, out = run(v, [A_STOP])
        rows.append(("empty STOP (invalid)", v, f"{out[0][0]:+.4f}"))
    # revisit
    for v in ("v1", "v2"):
        env, out = run(v, [A_MOVE["+1"], A_MOVE["-1"]])
        rows.append(("revisit move", v, f"{out[-1][0]:+.4f}"))
    # boundary clip
    for v in ("v1", "v2"):
        env, out = run(v, [("go", 0), A_MOVE["-1"]])
        rows.append(("boundary clip", v, f"{out[-1][0]:+.4f}"))
    # truncation
    for v in ("v1", "v2"):
        env = OCTNavigationEnv(emb, csv, classifier=LinearProbe(X08),
                               random_start=False, max_steps=4,
                               reward_version=v)
        env.reset(seed=0, options={"volume_idx": 0})
        for _ in range(4):
            env.step(A_MOVE["+1"])
        log = env.episode_log()
        rows.append(("truncation (4 moves, max_steps=4)", v,
                     f"type={log['termination_type']}, "
                     f"r_terminal={log['reward_components']['r_terminal']:+.4f}"))

    print(f"{'scenario':44s} {'V1':>10s} {'V2':>10s}")
    grouped = {}
    for name, v, val in rows:
        grouped.setdefault(name, {})[v] = val
    for name, d in grouped.items():
        print(f"{name:44s} {d['v1']:>10s} {d['v2']:>10s}")


def real_train_volume_check():
    print("\n== Genuine-classifier path check (one TRAIN volume, read-only) ==")
    ckpt_path = Path("checkpoints/classifier.pt")
    md5 = hashlib.md5(ckpt_path.read_bytes()).hexdigest()
    assert md5 == CLASSIFIER_MD5, f"classifier md5 mismatch: {md5}"
    print(f"classifier.pt md5 {md5[:12]}... matches Phase-0 record")
    ckpt = torch.load(ckpt_path, weights_only=True)
    clf = VolumeClassifier()
    clf.load_state_dict(ckpt["classifier"])
    clf.eval()
    for p in clf.parameters():
        p.requires_grad_(False)
    env = OCTNavigationEnv("data/embeddings", "data/splits/train.csv",
                           classifier=clf, random_start=False,
                           reward_version="v2")
    env.reset(seed=0, options={"volume_idx": 0})   # AMD0101 (train)
    n = env.n
    env.step(A_SELECT)                             # central B-scan
    _, r, term, _, info = env.step(A_STOP)
    log = env.episode_log()
    print(f"volume={log['volume_id']} (train, n={n}), SELECT center -> STOP")
    print(f"  pred={log['prediction']} correct={log['correct']} "
          f"prob_correct={log['prob_correct']:.4f}")
    print(f"  coverage={log['lesion_coverage']:.5f} "
          f"inspection_ratio={log['inspection_ratio']:.5f} "
          f"budget_ratio={log['budget_ratio']:.4f}")
    print(f"  terminal r={r:+.4f} (efficiency factor "
          f"{log['steps'][-1]['efficiency_factor']:.5f} = 1 - 1/{n})")
    print(f"  components:{fmt(log['reward_components'])}")
    assert term and info["termination_type"] == "stop"


def main():
    with tempfile.TemporaryDirectory() as td:
        emb, csv = make_synthetic(Path(td))
        smoke_scenarios(emb, csv)
        comparison_table(emb, csv)
    real_train_volume_check()
    print("\nSmoke check complete. No training performed; no metrics computed;")


if __name__ == "__main__":
    main()
