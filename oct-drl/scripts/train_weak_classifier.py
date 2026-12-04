"""Fit a deliberately weak volume classifier (PCA + logistic regression).

Ablation 3 from RESULTS.md: replace the strong ResNet18 head with a weak
linear probe so single-slice evidence is near chance and accuracy only
grows by pooling more slices. This forces the RL agent to aggregate
information across B-scans (real adaptive scanning) instead of selecting
one slice and stopping.

Fits PCA + LR on TRAIN embeddings only, sweeps n_comp, reports:
  - per-slice AUC (how discriminative is ONE B-scan)
  - accuracy when pooling k slices (k-curve) on each split
Saves the chosen checkpoint + a JSON report.

  python scripts/train_weak_classifier.py --emb-dir data/embeddings \
      --splits data/splits --out checkpoints/weak_classifier.pt
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from src.models.weak_classifier import WeakVolumeClassifier

K_GRID = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512]
N_DRAWS = 5  # random k-slice draws per volume for the accuracy curve


def load_split(emb_dir: Path, split_csv: Path):
    """Returns (z_list, y) with per-volume (S,512) embeddings and labels."""
    df = pd.read_csv(split_csv)
    df = df[df.labeled].reset_index(drop=True)  # embeddings exist for labeled only
    z_list, y = [], []
    for _, row in df.iterrows():
        d = torch.load(emb_dir / f"{row['name']}.emb.pt", weights_only=True)
        z_list.append(d["emb"].numpy().astype(np.float32))
        y.append(int(row["label"]))
    return z_list, np.array(y)


def slice_auc(z_list, y, pca, lr) -> float:
    """AUC of per-slice scores against the volume label."""
    scores = np.concatenate([lr.decision_function(pca.transform(z))
                             for z in z_list])
    labels = np.concatenate([np.full(len(z), lbl)
                             for z, lbl in zip(z_list, y)])
    return float(roc_auc_score(labels, scores))


def k_acc(z_list, y, pca, lr, rng) -> dict:
    """Accuracy pooling k random slices per volume (averaged over draws)."""
    out = {}
    P = [pca.transform(z) for z in z_list]
    for k in K_GRID:
        accs = []
        for _ in range(N_DRAWS):
            correct = 0
            for p, lbl in zip(P, y):
                idx = rng.integers(0, len(p), size=min(k, len(p)))
                d = float(lr.decision_function(
                    p[idx].mean(0, keepdims=True))[0])
                correct += int((d > 0) == bool(lbl))  # label 1=DME: d>0 -> class 1
            accs.append(correct / len(y))
        out[k] = float(np.mean(accs))
    return out


def fit_config(z_tr, y_tr, n_comp: int, c: float):
    pca = PCA(n_components=n_comp, random_state=0)
    X_tr = np.concatenate(z_tr)
    P_tr = pca.fit_transform(X_tr)
    lr = LogisticRegression(C=c, max_iter=2000)
    lr.fit(P_tr, np.repeat(y_tr, [len(z) for z in z_tr]))
    return pca, lr


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--emb-dir", type=Path, default=Path("data/embeddings"))
    ap.add_argument("--splits", type=Path, default=Path("data/splits"))
    ap.add_argument("--out", type=Path, default=Path("checkpoints/weak_classifier.pt"))
    ap.add_argument("--report", type=Path, default=Path("results/weak_classifier.json"))
    ap.add_argument("--n-comp", type=int, default=None,
                    help="force a config; default: sweep and pick best")
    ap.add_argument("--c", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    splits = {}
    for sp in ["train", "val", "test"]:
        z, y = load_split(args.emb_dir, args.splits / f"{sp}.csv")
        splits[sp] = (z, y)
    z_tr, y_tr = splits["train"]
    print(f"train: {len(z_tr)} volumes, {sum(len(z) for z in z_tr)} slices")

    sweep = args.n_comp or [4, 8, 16, 32, 64]
    results = {}
    best, best_score = None, -np.inf
    for nc in sweep:
        pca, lr = fit_config(z_tr, y_tr, nc, args.c)
        auc = slice_auc(z_tr, y_tr, pca, lr)
        accs = {sp: k_acc(z, y, pca, lr, rng) for sp, (z, y) in splits.items()}
        val_k1, val_dense = accs["val"][1], accs["val"][512]
        results[nc] = {"slice_auc_train": auc, "acc": accs}
        print(f"n_comp={nc:3d}  slice_auc={auc:.3f}  "
              f"val k=1:{val_k1:.3f}  k=8:{accs['val'][8]:.3f}  "
              f"k=64:{accs['val'][64]:.3f}  dense:{val_dense:.3f}")
        # pick: weak at k=1 (<=0.75) with the strongest dense ceiling
        if val_k1 <= 0.75:
            score = val_dense
            if score > best_score:
                best, best_score = (nc, pca, lr), score

    if best is None:  # never weak enough; take the weakest config
        nc = sweep[0]
        pca, lr = fit_config(z_tr, y_tr, nc, args.c)
        best = (nc, pca, lr)
        print(f"WARNING: no config hit k=1<=0.75; falling back to n_comp={nc}")

    nc, pca, lr = best
    print(f"chosen: n_comp={nc}  (val dense {best_score:.3f})")

    clf = WeakVolumeClassifier(in_dim=512, n_comp=nc)
    clf.mean_ = torch.from_numpy(pca.mean_.astype(np.float32))
    clf.comp = torch.from_numpy(pca.components_.astype(np.float32))
    # sklearn binary LR: decision = x.coef_ + intercept_ (>0 -> class 1).
    # Expand to symmetric 2-class logits: [ -d, +d ]  (argmax == (d>0)).
    w2 = np.concatenate([-lr.coef_.T, lr.coef_.T], axis=1).astype(np.float32)
    b2 = np.concatenate([-lr.intercept_, lr.intercept_]).astype(np.float32)
    clf.w = torch.from_numpy(w2)
    clf.b = torch.from_numpy(b2)
    clf.eval()

    accs = {sp: k_acc(z, y, pca, lr, rng) for sp, (z, y) in splits.items()}
    payload = {
        "classifier": clf.state_dict(),
        "n_comp": nc,
        "logreg_C": args.c,
        "slice_auc_train": results.get(nc, {}).get("slice_auc_train"),
        "acc_by_k": accs,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, args.out)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    with open(args.report, "w") as f:
        json.dump({k: v for k, v in payload.items() if k != "classifier"},
                  f, indent=2)
    print(f"saved -> {args.out}")
    print(f"report -> {args.report}")


if __name__ == "__main__":
    main()
