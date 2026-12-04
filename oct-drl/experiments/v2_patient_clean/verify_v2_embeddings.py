"""Verify V2 embeddings and write the V2 classifier summary.

Checks, over every .emb.pt in data/embeddings_v2/:
  - count == 104 (65 train + 18 val + 21 test labeled volumes)
  - every volume name matches the labeled set of exactly one V2 split CSV
  - emb shape (N,512) float32, burden shape (N,), label in {0,1}, name str
  - N equals the source npz slice count (no subsampling; two DME volumes
    are genuinely shorter than 512, identical to the V1 embeddings)
Spot-check: re-encodes one volume with the checkpoint encoder and asserts
max abs diff vs the saved embedding < 1e-4 (determinism).

Writes experiments/v2_patient_clean/v2_classifier_summary.json with the
checkpoint MD5, best val acc/AUC and per-epoch history (from the training
sidecar), plus the verification results. Computes NO metric on test volumes.
"""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.models.encoder import BScanEncoder, encode_volume

EMB_DIR = Path("data/embeddings_v2")
CKPT = Path("checkpoints/v2/classifier.pt")
SIDECAR = Path("checkpoints/v2/classifier.sidecar.json")
SUMMARY = Path("experiments/v2_patient_clean/v2_classifier_summary.json")
EXPECTED = {"train": 65, "val": 18, "test": 21}


def md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    # expected labeled names per split (names/labels only -> not a metric)
    expected_names = {}
    for split in ["train", "val", "test"]:
        df = pd.read_csv(f"data/splits/v2/{split}.csv")
        expected_names[split] = set(df[df.labeled]["name"])

    files = sorted(EMB_DIR.glob("*.emb.pt"))
    problems = []
    seen = {}
    for fp in files:
        d = torch.load(fp, weights_only=True)
        emb, burden, label, name = d["emb"], d["burden"], d["label"], d["name"]
        # N must equal the source npz slice count (most volumes are 512;
        # DME0101=350 and DME1501=305 are genuinely shorter, same as V1)
        n_src = int(np.load(f"data/processed/{name}.npz")["imgs"].shape[0])
        if emb.shape != (n_src, 512) or emb.dtype != torch.float32:
            problems.append(f"{name}: emb {tuple(emb.shape)} {emb.dtype} "
                            f"(src N={n_src})")
        if burden.shape != (n_src,):
            problems.append(f"{name}: burden {tuple(burden.shape)} (src N={n_src})")
        if int(label) not in (0, 1) or not isinstance(name, str):
            problems.append(f"{name}: label/name bad")
        if not torch.isfinite(emb).all():
            problems.append(f"{name}: non-finite emb")
        split = next((s for s, ns in expected_names.items() if name in ns), None)
        if split is None:
            problems.append(f"{name}: not in any V2 labeled split set")
        seen[name] = split

    counts = {s: sum(1 for v in seen.values() if v == s) for s in EXPECTED}
    all_expected = set().union(*expected_names.values())
    missing = all_expected - set(seen)
    extra = set(seen) - all_expected
    if missing:
        problems.append(f"missing volumes: {sorted(missing)}")
    if extra:
        problems.append(f"unexpected volumes: {sorted(extra)}")

    # determinism spot-check: re-encode one volume, compare to saved
    from src.datasets.oct_dataset import OCTVolumeDataset
    ds = OCTVolumeDataset("data/processed", "data/splits/v2/train.csv",
                          labeled_only=True)
    item = ds[0]
    enc = BScanEncoder(pretrained=True, freeze=False)
    enc.load_state_dict(torch.load(CKPT, weights_only=True)["encoder"])
    enc.eval()
    re_emb = encode_volume(enc, item["imgs"], 64, "cpu")
    saved = torch.load(EMB_DIR / f"{item['name']}.emb.pt", weights_only=True)["emb"]
    max_abs_diff = (re_emb - saved).abs().max().item()
    if max_abs_diff >= 1e-4:
        problems.append(f"determinism spot-check FAILED: max abs diff {max_abs_diff}")

    sidecar = json.loads(SIDECAR.read_text())
    summary = {
        "checkpoint": str(CKPT),
        "checkpoint_md5": md5(CKPT),
        "seed": sidecar["seed"],
        "git_head": sidecar["git_head"],
        "config": sidecar["args"],
        "best_val_acc": sidecar["best_val_acc"],
        "best_val_auc": sidecar["best_val_auc"],
        "history": sidecar["history"],
        "v1_leaky_reference": {"val_acc": 0.9655, "val_auc": 1.0,
                               "note": "V1 patient-leaky split; NOT comparable "
                                       "as evidence, shown for context only"},
        "embeddings": {
            "dir": str(EMB_DIR),
            "counts": counts,
            "total_files": len(files),
            "determinism_spot_check": {"volume": item["name"],
                                       "max_abs_diff": max_abs_diff,
                                       "threshold": 1e-4},
        },
        "problems": problems,
        "status": "PASS" if not problems else "FAIL",
        "note": "No metric computed on V2 test volumes; test embeddings are "
                "features for the sealed final evaluation only.",
    }
    SUMMARY.write_text(json.dumps(summary, indent=2))
    print(json.dumps({k: summary[k] for k in
                      ["checkpoint_md5", "best_val_acc", "best_val_auc",
                       "status", "problems"]}, indent=2))
    print("counts:", counts, "total:", len(files))
    print("spot-check:", item["name"], "max_abs_diff:", max_abs_diff)


if __name__ == "__main__":
    main()
