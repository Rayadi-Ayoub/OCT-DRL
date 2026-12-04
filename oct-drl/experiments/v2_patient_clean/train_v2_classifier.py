"""V2 (patient-clean) mirror of src/training/train_classifier.py.

Trains the ResNet18 volume classifier on the STRICT patient-level V2 split
(data/splits/v2). Intentionally identical to the V1 script in architecture,
hyperparameters, epochs and BN-eval behavior so that V1<->V2 differences are
attributable to the split only. Only four things differ from V1:

  1. splits directory defaults to data/splits/v2 and the script REFUSES any
     split CSV not named train.csv or val.csv (test.csv is never touched).
  2. checkpoint output is checkpoints/v2/classifier.pt (new directory; the
     script refuses to write into checkpoints/ root).
  3. torch/numpy/random seeds are fixed and recorded, together with the git
     HEAD, in a sidecar JSON next to the checkpoint.
  4. stdout is teed to experiments/v2_patient_clean/v2_classifier_train.log
     (the launcher also redirects; both end up in the same file).

V1 reference config (RESULTS.md, results/v1_original/train_classifier_v2.log):
  64-slice uniform subsample, 5 epochs, Adam 1e-4, batch 2 volumes,
  full train.csv (not labeled-only), val.csv for best-checkpoint selection.

Usage:
  PYTHONPATH=. python experiments/v2_patient_clean/train_v2_classifier.py \
      --epochs 5 --max-slices 64 --device cpu \
      > experiments/v2_patient_clean/v2_classifier_train.log 2>&1
"""

import argparse
import json
import random
import subprocess
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, roc_auc_score
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.datasets.oct_dataset import OCTVolumeDataset
from src.models.classifier import VolumeClassifier
from src.models.encoder import BScanEncoder, encode_volume

SEED = 20261024  # V2 master seed family (see data/splits/v2/split_metadata.json)

ALLOWED_SPLIT_FILES = {"train.csv", "val.csv"}
V2_SPLITS_DIR = Path("data/splits/v2")
V2_CHECKPOINT = Path("checkpoints/v2/classifier.pt")
V2_SIDECAR = Path("checkpoints/v2/classifier.sidecar.json")


def guard_split_csv(path: Path) -> Path:
    """Refuse anything that is not train.csv/val.csv inside the V2 split dir."""
    path = Path(path)
    if path.name not in ALLOWED_SPLIT_FILES:
        raise ValueError(
            f"REFUSING split file {path}: only {sorted(ALLOWED_SPLIT_FILES)} "
            "may be read for V2 training/selection (test.csv is sealed).")
    if path.parent != V2_SPLITS_DIR:
        raise ValueError(
            f"REFUSING split file {path}: V2 splits must live in {V2_SPLITS_DIR}.")
    return path


def guard_checkpoint(path: Path) -> Path:
    """Refuse to write into checkpoints/ root (V1 artifacts are read-only)."""
    path = Path(path)
    if path.parent == Path("checkpoints"):
        raise ValueError(
            f"REFUSING checkpoint path {path}: checkpoints/ root is read-only "
            "(V1 artifacts). Use checkpoints/v2/ instead.")
    return path


def collate(batch):  # volumes have equal length, simple stack
    return {
        "imgs": torch.stack([b["imgs"] for b in batch]),
        "label": torch.tensor([b["label"] for b in batch]),
        "name": [b["name"] for b in batch],
    }


def evaluate(encoder, clf, loader, device):
    encoder.eval(), clf.eval()
    preds, targets, probs = [], [], []
    with torch.no_grad():
        for b in loader:
            for i in range(len(b["label"])):
                z = encode_volume(encoder, b["imgs"][i], device=device)
                p = torch.softmax(clf(z.to(device)), 0).cpu().numpy()
                probs.append(p[1]); preds.append(p.argmax()); targets.append(b["label"][i])
    acc = accuracy_score(targets, preds)
    try:
        auc = roc_auc_score(targets, probs)
    except ValueError:
        auc = float("nan")
    return acc, auc


def git_head():
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"],
                              capture_output=True, text=True, check=True).stdout.strip()
    except Exception:
        return "unknown"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=Path("data/processed"))
    ap.add_argument("--splits", type=Path, default=V2_SPLITS_DIR)
    ap.add_argument("--epochs", type=int, default=5)   # V1 used 5 (RESULTS.md)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--device", default="cpu")         # no GPU on this machine
    ap.add_argument("--checkpoint", default=str(V2_CHECKPOINT))
    ap.add_argument("--max-slices", type=int, default=64,
                    help="uniform B-scan subsample per volume (V1 used 64)")
    ap.add_argument("--seed", type=int, default=SEED)
    args = ap.parse_args()

    if Path(args.splits) != V2_SPLITS_DIR:
        raise ValueError(f"REFUSING --splits {args.splits}: must be {V2_SPLITS_DIR}.")
    train_csv = guard_split_csv(Path(args.splits) / "train.csv")
    val_csv = guard_split_csv(Path(args.splits) / "val.csv")
    ckpt = guard_checkpoint(Path(args.checkpoint))
    if ckpt.parent == V2_CHECKPOINT.parent and ckpt.name != V2_CHECKPOINT.name:
        raise ValueError(f"REFUSING unexpected V2 checkpoint name {ckpt}; "
                         f"expected {V2_CHECKPOINT.name} for provenance.")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    gen = torch.Generator().manual_seed(args.seed)

    enc = BScanEncoder(pretrained=True, freeze=False).to(args.device)
    clf = VolumeClassifier().to(args.device)

    train_ds = OCTVolumeDataset(args.data, train_csv, max_slices=args.max_slices)
    val_ds = OCTVolumeDataset(args.data, val_csv, max_slices=args.max_slices)
    train_ld = DataLoader(train_ds, batch_size=args.batch, shuffle=True,
                          collate_fn=collate, generator=gen)
    val_ld = DataLoader(val_ds, batch_size=args.batch, collate_fn=collate)

    print(f"V2 classifier training: seed={args.seed} git={git_head()}")
    print(f"train volumes={len(train_ds)} val volumes={len(val_ds)} "
          f"max_slices={args.max_slices} epochs={args.epochs} lr={args.lr} "
          f"batch={args.batch} device={args.device}")

    opt = torch.optim.Adam(
        list(enc.features[-2:].parameters()) + list(clf.parameters()), lr=args.lr)
    crit = nn.CrossEntropyLoss()
    best = 0.0
    history = []
    for ep in range(1, args.epochs + 1):
        enc.train(), clf.train()
        # keep BN in eval-mode stats for consistency (see encode_volume)
        enc.features.eval()
        tot, correct = 0.0, 0
        for b in tqdm(train_ld, desc=f"epoch {ep}"):
            opt.zero_grad()
            loss = 0.0
            for i in range(len(b["label"])):
                z = encode_volume(enc, b["imgs"][i], device=args.device,
                                  grad=True)  # grads into last blocks
                out = clf(z)
                loss = loss + crit(out, b["label"][i].to(args.device))
                correct += int(out.argmax().item() == b["label"][i].item())
            (loss / len(b["label"])).backward()
            opt.step()
            tot += loss.item()
        train_acc = correct / len(train_ds)
        acc, auc = evaluate(enc, clf, val_ld, args.device)
        print(f"epoch {ep:2d}  loss {tot/len(train_ld):.3f}  "
              f"train_acc {train_acc:.3f}  val_acc {acc:.3f}  val_auc {auc:.3f}",
              flush=True)
        history.append({"epoch": ep, "loss": tot / len(train_ld),
                        "train_acc": train_acc, "val_acc": acc, "val_auc": auc})
        if acc >= best:
            best = acc
            Path(ckpt).parent.mkdir(parents=True, exist_ok=True)
            torch.save({"encoder": enc.state_dict(), "classifier": clf.state_dict(),
                        "val_acc": acc}, ckpt)
    print(f"best val acc {best:.3f} -> {ckpt}", flush=True)

    sidecar = {
        "script": "experiments/v2_patient_clean/train_v2_classifier.py",
        "seed": args.seed,
        "seeded": ["random", "numpy", "torch", "dataloader-shuffle-generator"],
        "git_head": git_head(),
        "args": {k: str(v) for k, v in vars(args).items()},
        "splits": {"train": str(train_csv), "val": str(val_csv)},
        "train_volumes": len(train_ds),
        "val_volumes": len(val_ds),
        "history": history,
        "best_val_acc": best,
        "best_val_auc": max(h["val_auc"] for h in history
                            if h["val_acc"] == best),
        "checkpoint": str(ckpt),
        "note": ("V2 strict patient-level split; V1 architecture/"
                 "hyperparameters/epochs/BN-eval behavior unchanged. "
                 "test.csv never read."),
    }
    V2_SIDECAR.parent.mkdir(parents=True, exist_ok=True)
    with open(V2_SIDECAR, "w") as f:
        json.dump(sidecar, f, indent=2)
    print(f"sidecar -> {V2_SIDECAR}", flush=True)


if __name__ == "__main__":
    main()
