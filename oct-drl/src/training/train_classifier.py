"""Stage 4-7: train the ResNet18 volume classifier; optionally extract
frozen embeddings for the whole dataset (spec sections 14-16).

  # train the baseline classifier
  python -m src.training.train_classifier --data data/processed \
      --splits data/splits --epochs 20 --device cuda

  # freeze encoder, dump per-volume embeddings for RL
  python -m src.training.train_classifier --extract-only \
      --checkpoint checkpoints/classifier.pt --emb-dir data/embeddings
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, roc_auc_score
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.datasets.oct_dataset import OCTVolumeDataset
from src.models.classifier import VolumeClassifier
from src.models.encoder import BScanEncoder, encode_volume


def collate(batch):  # volumes have equal length, simple stack
    return {
        "imgs": torch.stack([b["imgs"] for b in batch]),
        "label": torch.tensor([b["label"] for b in batch]),
        "name": [b["name"] for b in batch],
    }


def extract_embeddings(encoder, ds, emb_dir, device, batch_size=64):
    emb_dir = Path(emb_dir)
    emb_dir.mkdir(parents=True, exist_ok=True)
    encoder = encoder.to(device).eval()
    for i in tqdm(range(len(ds)), desc="extracting"):
        item = ds[i]
        emb = encode_volume(encoder, item["imgs"], batch_size, device)
        torch.save({"emb": emb, "burden": item["burden"],
                    "label": item["label"], "name": item["name"]},
                   emb_dir / f"{item['name']}.emb.pt")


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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=Path("data/processed"))
    ap.add_argument("--splits", type=Path, default=Path("data/splits"))
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--checkpoint", default="checkpoints/classifier.pt")
    ap.add_argument("--extract-only", action="store_true")
    ap.add_argument("--emb-dir", type=Path, default=Path("data/embeddings"))
    ap.add_argument("--max-slices", type=int, default=None,
                    help="uniform B-scan subsample per volume (CPU runs: try 128)")
    ap.add_argument("--labeled-only", action="store_true",
                    help="extract only volumes with lesion masks (RL env set)")
    ap.add_argument("--split", default="train",
                    help="which split CSV to extract embeddings from")
    args = ap.parse_args()

    enc = BScanEncoder(pretrained=True, freeze=False).to(args.device)
    clf = VolumeClassifier().to(args.device)

    if args.extract_only:
        enc.load_state_dict(torch.load(args.checkpoint, weights_only=True)["encoder"])
        ds = OCTVolumeDataset(args.data, args.splits / f"{args.split}.csv",
                              max_slices=args.max_slices,
                              labeled_only=args.labeled_only)
        extract_embeddings(enc, ds, args.emb_dir, args.device)
        return

    train_ds = OCTVolumeDataset(args.data, args.splits / "train.csv",
                                max_slices=args.max_slices)
    val_ds = OCTVolumeDataset(args.data, args.splits / "val.csv",
                              max_slices=args.max_slices)
    train_ld = DataLoader(train_ds, batch_size=args.batch, shuffle=True, collate_fn=collate)
    val_ld = DataLoader(val_ds, batch_size=args.batch, collate_fn=collate)

    opt = torch.optim.Adam(
        list(enc.features[-2:].parameters()) + list(clf.parameters()), lr=args.lr)
    crit = nn.CrossEntropyLoss()
    best = 0.0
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
              f"train_acc {train_acc:.3f}  val_acc {acc:.3f}  val_auc {auc:.3f}")
        if acc >= best:
            best = acc
            Path(args.checkpoint).parent.mkdir(exist_ok=True)
            torch.save({"encoder": enc.state_dict(), "classifier": clf.state_dict(),
                        "val_acc": acc}, args.checkpoint)
    print(f"best val acc {best:.3f} -> {args.checkpoint}")


if __name__ == "__main__":
    main()
