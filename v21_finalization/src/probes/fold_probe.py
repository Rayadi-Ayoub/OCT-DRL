"""V2.1 fold-specific probe builder (sealed protocol section 3/4).

The frozen V2 probe was trained on all 130 train + selected on all 30 val
volumes, so it contaminates every CV fold and may NEVER be used for CV
(protocol section 3). For each fold f this script:

  1. retrains the encoder-tail + classifier EXACTLY per the frozen V2
     procedure (frozen repo experiments/v2_patient_clean/train_v2_classifier.py
     @ c752731: ResNet18 encoder, 64-slice uniform subsample for training,
     Adam lr 1e-4 over encoder.features[-2:] + classifier, batch 2 volumes,
     5 epochs, BN in eval mode, best-val checkpoint selection) using ONLY
     volumes with fold != f from data/cv_folds_v21.csv;
  2. re-extracts embeddings for ALL 160 pool volumes with fold f's encoder
     (eval mode, FULL native depth, mirroring the frozen
     extract_v2_embeddings.py) into data/embeddings_folds/fold{f}/
     {name}.emb.pt with the frozen schema {emb, burden, label, name};
  3. writes data/probes/fold{f}/classifier.pt (schema {"encoder",
     "classifier", "val_acc"} as frozen) plus a sidecar JSON (fold, training
     volumes, val volumes, val metrics incl. per-class recall, MD5 of the
     probe).

FOLD-INTERNAL VALIDATION SPLIT (deterministic, predeclared here): the frozen
V2 procedure selects the best epoch on val.csv; a fold probe may not touch
the held-out fold, so an internal validation split is carved from the
fold != f pool: within each (disease, labeled) stratum, grouping keys are
sorted and every key whose 0-based stratum index satisfies ``idx % 5 == 0``
is assigned to internal val (all volumes of the key together — the split is
case-key grouped, so no key straddles internal train/val). Expected ~20% of
training-pool volumes. Seeds: the frozen V2 master seed 20261024 is reused
verbatim (procedural fidelity; the fold difference enters through the data).

Also writes RL split CSVs data/folds/fold{f}_train.csv / fold{f}_val.csv
(fold != f / fold == f rows of cv_folds_v21.csv plus a label column,
AMD=0/DME=1) for the V2.1 env.

FULL-POOL MODE (--full-pool, V21_FINAL_MODEL_SPEC.md section 2): the final
probe is refit on ALL 160 development-pool volumes (no held-out fold); the
same deterministic key-grouped internal val split serves best-epoch
selection only. Probe -> data/probes/final/, embeddings (all 160 pool
volumes, full native depth) -> data/embeddings_final/, RL split CSVs ->
data/folds/final_train.csv / final_val.csv (both = the full pool;
training-time validation is the deterministic internal schedule on the
pool, pool-wide, per spec section 2). The full-pool probe's internal-val
accuracy is a selection metric on training-adjacent data and is NEVER a
performance estimate (spec section 3).

Reads the frozen repo's data/processed/*.npz READ-ONLY. Every output path is
guarded to resolve inside the workspace root (v21_research in Phase 1; v21_finalization in this copy).

Usage (from v21_research root):
  PYTHONPATH=. python src/probes/fold_probe.py --fold 0
  # smoke (fast, writes to data/smoke_fold_probe/):
  PYTHONPATH=. python src/probes/fold_probe.py --fold 0 --epochs 1 \
      --max-slices 8 --train-limit 8 --extract-limit 4 --smoke
"""

# COPIED from v21_research/src/probes/fold_probe.py @ a046f819b279d83eddf74c3cdcf9c0a8e424888f into v21_finalization
# for the bounded M4 experiment (sealed pre-registration
# reports/V21_FINALIZATION_PREREGISTRATION.md section 9). The
# v21_research original is READ-ONLY; edit only this copy.
import argparse
import hashlib
import json
import random
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.datasets.oct_dataset import OCTVolumeDataset  # noqa: E402
from src.models.classifier import VolumeClassifier  # noqa: E402
from src.models.encoder import BScanEncoder, encode_volume  # noqa: E402

SEED = 20261024  # frozen V2 master seed family (procedural fidelity)
V21_ROOT = Path(__file__).resolve().parents[2]
FOLDS_CSV = V21_ROOT / "data" / "cv_folds_v21.csv"
# frozen V2 processed volumes (READ-ONLY)
FROZEN_DATA = V21_ROOT.parent / "workspace" / "workspace" / "oct-drl" / \
    "data" / "processed"
CLASSES = ["AMD", "DME"]


def _guard_out(path: Path, root: Path) -> Path:
    """Refuse to write outside the workspace root (protection rule)."""
    p = Path(path).resolve()
    root = Path(root).resolve()
    if p != root and root not in p.parents:
        raise ValueError(f"REFUSING output path {p}: outside {root}")
    return p


def git_head():
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"],
                              capture_output=True, text=True, check=True,
                              cwd=V21_ROOT).stdout.strip()
    except Exception:
        return "unknown"


def load_folds(folds_csv: Path = FOLDS_CSV) -> pd.DataFrame:
    df = pd.read_csv(folds_csv)
    df["label"] = df["disease"].map({c: i for i, c in enumerate(CLASSES)})
    return df


def fold_split(df: pd.DataFrame, fold: int):
    """(pool train df, held-out df) for fold f. Key-grouped by construction
    of cv_folds_v21.csv (zero key overlap across folds — audited)."""
    train = df[df.fold != fold].reset_index(drop=True)
    held = df[df.fold == fold].reset_index(drop=True)
    return train, held


def internal_val_split(train_df: pd.DataFrame):
    """Deterministic fold-internal val split (module docstring): within each
    (disease, labeled) stratum, sorted grouping keys with stratum index
    % 5 == 0 go to internal val (whole keys, no straddle)."""
    val_keys = set()
    for (_, _), grp in train_df.groupby(["disease", "labeled"]):
        keys = sorted(grp["grouping_key"].unique())
        val_keys.update(k for i, k in enumerate(keys) if i % 5 == 0)
    is_val = train_df["grouping_key"].isin(val_keys)
    return (train_df[~is_val].reset_index(drop=True),
            train_df[is_val].reset_index(drop=True))


def collate(batch):  # volumes have equal length, simple stack
    return {
        "imgs": torch.stack([b["imgs"] for b in batch]),
        "label": torch.tensor([b["label"] for b in batch]),
        "name": [b["name"] for b in batch],
    }


def evaluate(encoder, clf, loader, device):
    """Accuracy, AUC, per-class recall (frozen V2 eval path + recalls)."""
    from sklearn.metrics import accuracy_score, roc_auc_score
    encoder.eval(), clf.eval()
    preds, targets, probs = [], [], []
    with torch.no_grad():
        for b in loader:
            for i in range(len(b["label"])):
                z = encode_volume(encoder, b["imgs"][i], device=device)
                p = torch.softmax(clf(z.to(device)), 0).cpu().numpy()
                probs.append(p[1]); preds.append(p.argmax())
                targets.append(b["label"][i])
    acc = accuracy_score(targets, preds)
    try:
        auc = roc_auc_score(targets, probs)
    except ValueError:
        auc = float("nan")
    recalls = {}
    for c, cname in enumerate(CLASSES):
        idx = [i for i, t in enumerate(targets) if t == c]
        recalls[f"{cname.lower()}_recall"] = (
            float(np.mean([preds[i] == c for i in idx])) if idx else None)
    return acc, auc, recalls


def train_fold_probe(fold: int | None, out_dir: Path, data_dir: Path = FROZEN_DATA,
                     epochs: int = 5, max_slices: int = 64, batch: int = 2,
                     lr: float = 1e-4, device: str = "cpu",
                     train_limit: int | None = None,
                     seed: int = SEED) -> dict:
    """Retrain encoder-tail+classifier on folds != f (frozen V2 procedure).

    fold=None = FULL-POOL final probe (V21_FINAL_MODEL_SPEC.md §2): the pool
    is ALL 160 development-pool volumes; there is no held-out fold; the
    deterministic key-grouped internal val split (internal_val_split, the
    same rule as the fold probes) is used solely for best-epoch selection.
    """
    df = load_folds()
    if fold is None:
        pool = df.reset_index(drop=True)
        held = df.iloc[0:0].reset_index(drop=True)
    else:
        pool, held = fold_split(df, fold)
        assert not set(pool.grouping_key) & set(held.grouping_key), \
            "fold isolation violated: key overlap between train pool and held-out"
    tr_df, val_df = internal_val_split(pool)
    if train_limit is not None:
        tr_df = tr_df.head(train_limit)
        val_df = val_df.head(max(2, train_limit // 4))

    out_dir = _guard_out(out_dir, V21_ROOT)
    out_dir.mkdir(parents=True, exist_ok=True)
    split_dir = _guard_out(out_dir / "_splits", V21_ROOT)
    split_dir.mkdir(parents=True, exist_ok=True)
    train_csv = split_dir / "train.csv"
    val_csv = split_dir / "val.csv"
    tr_df.to_csv(train_csv, index=False)
    val_df.to_csv(val_csv, index=False)

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)

    enc = BScanEncoder(pretrained=True, freeze=False).to(device)
    clf = VolumeClassifier().to(device)
    train_ds = OCTVolumeDataset(data_dir, train_csv, max_slices=max_slices)
    val_ds = OCTVolumeDataset(data_dir, val_csv, max_slices=max_slices)
    train_ld = DataLoader(train_ds, batch_size=batch, shuffle=True,
                          collate_fn=collate, generator=gen)
    val_ld = DataLoader(val_ds, batch_size=batch, collate_fn=collate)

    opt = torch.optim.Adam(
        list(enc.features[-2:].parameters()) + list(clf.parameters()), lr=lr)
    crit = nn.CrossEntropyLoss()
    ckpt = out_dir / "classifier.pt"
    best = 0.0
    history = []
    for ep in range(1, epochs + 1):
        enc.train(), clf.train()
        enc.features.eval()  # BN eval-mode stats (frozen behavior)
        tot, correct = 0.0, 0
        for b in train_ld:
            opt.zero_grad()
            loss = 0.0
            for i in range(len(b["label"])):
                z = encode_volume(enc, b["imgs"][i], device=device, grad=True)
                out = clf(z)
                loss = loss + crit(out, b["label"][i].to(device))
                correct += int(out.argmax().item() == b["label"][i].item())
            (loss / len(b["label"])).backward()
            opt.step()
            tot += loss.item()
        train_acc = correct / len(train_ds)
        acc, auc, recalls = evaluate(enc, clf, val_ld, device)
        history.append({"epoch": ep, "loss": tot / max(1, len(train_ld)),
                        "train_acc": train_acc, "val_acc": acc,
                        "val_auc": auc, **recalls})
        print(f"fold {fold} epoch {ep:2d}  loss {history[-1]['loss']:.3f}  "
              f"train_acc {train_acc:.3f}  val_acc {acc:.3f}", flush=True)
        if acc >= best:  # frozen rule: ties -> later epoch wins
            best = acc
            torch.save({"encoder": enc.state_dict(),
                        "classifier": clf.state_dict(), "val_acc": acc}, ckpt)
    md5 = hashlib.md5(ckpt.read_bytes()).hexdigest()
    best_hist = [h for h in history if h["val_acc"] == best][-1]
    full_pool = fold is None
    return {
        "fold": "full_pool" if full_pool else int(fold),
        "mode": ("full-pool final probe (V21_FINAL_MODEL_SPEC.md §2): trained "
                 "on ALL 160 development-pool volumes; the internal val "
                 "split serves best-epoch selection only; its accuracy is a "
                 "training-set-adjacent selection metric, NOT a performance "
                 "estimate" if full_pool else "fold probe"),
        "seed": seed,
        "git_head": git_head(),
        "procedure": ("frozen V2 train_v2_classifier.py: ResNet18 encoder "
                      "(ImageNet init, conv1 averaged to 1ch), 64-slice "
                      "uniform subsample (training), Adam 1e-4 over "
                      "encoder.features[-2:]+classifier, batch 2 volumes, "
                      "BN eval mode, best-epoch by internal-val acc "
                      "(ties -> later epoch)"),
        "internal_val_rule": ("within each (disease,labeled) stratum of the "
                              "fold!=f pool, sorted grouping keys with "
                              "stratum index % 5 == 0 form internal val "
                              "(key-grouped, no straddle)"),
        "train_volumes": sorted(tr_df["name"].tolist()),
        "internal_val_volumes": sorted(val_df["name"].tolist()),
        "held_out_fold_volumes": sorted(held["name"].tolist()),
        "n_train": len(tr_df), "n_internal_val": len(val_df),
        "n_held_out": len(held),
        "epochs": epochs, "max_slices": max_slices, "lr": lr, "batch": batch,
        "history": history,
        "best_val_acc": best,
        "best_val_metrics": best_hist,
        "checkpoint": str(ckpt),
        "classifier_md5": md5,
    }


def extract_fold_embeddings(fold: int | None, emb_dir: Path,
                            probe_ckpt: Path,
                            data_dir: Path = FROZEN_DATA,
                            device: str = "cpu", batch_size: int = 64,
                            extract_limit: int | None = None) -> dict:
    """Re-extract ALL 160 pool volumes with fold f's encoder (eval mode,
    full native depth), frozen schema {emb, burden, label, name}.
    fold=None = full-pool final probe (spec §2); extraction target is the
    same 160-volume pool either way."""
    df = load_folds()
    if extract_limit is not None:
        df = df.head(extract_limit)
    emb_dir = _guard_out(emb_dir, V21_ROOT)
    emb_dir.mkdir(parents=True, exist_ok=True)
    split_csv = emb_dir / "_pool.csv"
    df.to_csv(split_csv, index=False)

    enc = BScanEncoder(pretrained=True, freeze=False).to(device)
    enc.load_state_dict(torch.load(probe_ckpt, weights_only=True)["encoder"])
    enc.eval()
    ds = OCTVolumeDataset(data_dir, split_csv, max_slices=None)
    names = []
    for i in range(len(ds)):
        item = ds[i]
        emb = encode_volume(enc, item["imgs"], batch_size, device)
        torch.save({"emb": emb, "burden": item["burden"],
                    "label": item["label"], "name": item["name"]},
                   emb_dir / f"{item['name']}.emb.pt")
        names.append(item["name"])
        if (i + 1) % 10 == 0:
            print(f"fold {fold}: extracted {i + 1}/{len(ds)}", flush=True)
    return {"fold": "full_pool" if fold is None else int(fold),
            "n_extracted": len(names),
            "volumes": names, "emb_dir": str(emb_dir),
            "max_slices": None, "schema": ["emb", "burden", "label", "name"]}


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--fold", type=int, default=None)
    ap.add_argument("--full-pool", action="store_true",
                    help="final-model mode (V21_FINAL_MODEL_SPEC.md §2): train "
                         "on ALL 160 pool volumes (internal key-grouped split "
                         "for best-epoch selection only), extract into "
                         "data/embeddings_final/, probe into data/probes/final/")
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--max-slices", type=int, default=64)
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--data", type=Path, default=FROZEN_DATA,
                    help="frozen data/processed (READ-ONLY)")
    ap.add_argument("--train-limit", type=int, default=None,
                    help="smoke only: cap training volumes")
    ap.add_argument("--extract-limit", type=int, default=None,
                    help="smoke only: cap extracted volumes")
    ap.add_argument("--skip-extract", action="store_true")
    ap.add_argument("--skip-train", action="store_true")
    ap.add_argument("--smoke", action="store_true",
                    help="write to data/smoke_fold_probe/ instead of the "
                         "official data/probes + data/embeddings_folds")
    args = ap.parse_args()

    if args.full_pool and args.fold is not None:
        ap.error("--full-pool and --fold are mutually exclusive")
    if not args.full_pool and args.fold is None:
        ap.error("either --fold or --full-pool is required")
    fold = None if args.full_pool else args.fold
    tag = "full_pool" if fold is None else f"fold{fold}"

    if args.smoke:
        probe_dir = V21_ROOT / "data" / "smoke_fold_probe" / tag / "probe"
        emb_dir = V21_ROOT / "data" / "smoke_fold_probe" / tag / "embeddings"
    elif args.full_pool:
        probe_dir = V21_ROOT / "data" / "probes" / "final"
        emb_dir = V21_ROOT / "data" / "embeddings_final"
        if args.train_limit is not None or args.extract_limit is not None \
                or args.epochs != 5 or args.max_slices != 64:
            raise ValueError("non-default epochs/slices/limits require "
                             "--smoke (the official full-pool probe must "
                             "follow the frozen procedure exactly)")
    else:
        probe_dir = V21_ROOT / "data" / "probes" / f"fold{fold}"
        emb_dir = V21_ROOT / "data" / "embeddings_folds" / f"fold{fold}"
        if args.train_limit is not None or args.extract_limit is not None \
                or args.epochs != 5 or args.max_slices != 64:
            raise ValueError("non-default epochs/slices/limits require "
                             "--smoke (official fold probes must follow the "
                             "frozen procedure exactly)")

    # RL split CSVs for the V2.1 env (deterministic, key-grouped). Full-pool
    # mode: train split = all 160 pool volumes; val split = the same pool
    # (spec §2: training-time validation = the deterministic internal
    # schedule on the pool, identical rule as Phase 1, pool-wide).
    folds_dir = _guard_out(V21_ROOT / "data" / "folds", V21_ROOT)
    folds_dir.mkdir(parents=True, exist_ok=True)
    df = load_folds()
    if fold is None:
        pool = df.reset_index(drop=True)
        pool.to_csv(folds_dir / "final_train.csv", index=False)
        pool.to_csv(folds_dir / "final_val.csv", index=False)
    else:
        pool, held = fold_split(df, fold)
        pool.to_csv(folds_dir / f"fold{fold}_train.csv", index=False)
        held.to_csv(folds_dir / f"fold{fold}_val.csv", index=False)

    result = {"fold": "full_pool" if fold is None else int(fold),
              "smoke": bool(args.smoke)}
    if not args.skip_train:
        result["probe"] = train_fold_probe(
            fold, probe_dir, data_dir=args.data, epochs=args.epochs,
            max_slices=args.max_slices, batch=args.batch, lr=args.lr,
            device=args.device, train_limit=args.train_limit)
        sidecar = probe_dir / "classifier.sidecar.json"
        with open(_guard_out(sidecar, V21_ROOT), "w") as f:
            json.dump(result["probe"], f, indent=2)
        print(f"sidecar -> {sidecar}", flush=True)
    if not args.skip_extract:
        result["embeddings"] = extract_fold_embeddings(
            fold, emb_dir, probe_dir / "classifier.pt",
            data_dir=args.data, device=args.device,
            extract_limit=args.extract_limit)
    manifest = probe_dir / "fold_probe_manifest.json"
    with open(_guard_out(manifest, V21_ROOT), "w") as f:
        json.dump(result, f, indent=2)
    print(f"manifest -> {manifest}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
