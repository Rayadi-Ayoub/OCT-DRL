"""V2 (patient-clean) embedding extraction, mirroring the V1 --extract-only
path of src/training/train_classifier.py exactly.

Loads the frozen V2 encoder from checkpoints/v2/classifier.pt and dumps
per-volume embeddings for ALL labeled volumes of ALL THREE V2 splits
(train+val+test) into data/embeddings_v2/.

Governance note: extracting embeddings for V2 test volumes is required so the
sealed final evaluation can run later. Embeddings are FEATURES, not metrics —
this script computes no metric of any kind and never fits anything.

Output per volume (identical schema to V1 data/embeddings/):
  {name}.emb.pt  ->  {"emb": (N,512) float32 tensor, "burden": (N,),
                       "label": int, "name": str}

Usage:
  PYTHONPATH=. python experiments/v2_patient_clean/extract_v2_embeddings.py \
      > experiments/v2_patient_clean/v2_classifier_extract.log 2>&1
"""

import json
import subprocess
from pathlib import Path

import torch
from tqdm import tqdm

from src.datasets.oct_dataset import OCTVolumeDataset
from src.models.encoder import BScanEncoder, encode_volume

V2_SPLITS_DIR = Path("data/splits/v2")
CHECKPOINT = Path("checkpoints/v2/classifier.pt")
EMB_DIR = Path("data/embeddings_v2")
SIDECAR = Path("data/embeddings_v2/extraction_sidecar.json")
ALL_SPLITS = ["train", "val", "test"]  # features only; no metrics computed


def extract_embeddings(encoder, ds, emb_dir, device, batch_size=64):
    emb_dir = Path(emb_dir)
    emb_dir.mkdir(parents=True, exist_ok=True)
    encoder = encoder.to(device).eval()
    n = 0
    for i in tqdm(range(len(ds)), desc=f"extracting"):
        item = ds[i]
        emb = encode_volume(encoder, item["imgs"], batch_size, device)
        torch.save({"emb": emb, "burden": item["burden"],
                    "label": item["label"], "name": item["name"]},
                   emb_dir / f"{item['name']}.emb.pt")
        n += 1
    return n


def git_head():
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"],
                              capture_output=True, text=True, check=True).stdout.strip()
    except Exception:
        return "unknown"


def main():
    device = "cpu"
    enc = BScanEncoder(pretrained=True, freeze=False).to(device)
    enc.load_state_dict(torch.load(CHECKPOINT, weights_only=True)["encoder"])

    counts = {}
    for split in ALL_SPLITS:
        ds = OCTVolumeDataset(Path("data/processed"), V2_SPLITS_DIR / f"{split}.csv",
                              max_slices=None, labeled_only=True)
        counts[split] = extract_embeddings(enc, ds, EMB_DIR, device)
        print(f"{split}: extracted {counts[split]} labeled volumes", flush=True)

    total = sum(counts.values())
    print(f"total extracted: {total} (expect 104 = 65 train + 18 val + 21 test)",
          flush=True)
    sidecar = {
        "script": "experiments/v2_patient_clean/extract_v2_embeddings.py",
        "git_head": git_head(),
        "checkpoint": str(CHECKPOINT),
        "emb_dir": str(EMB_DIR),
        "max_slices": None,
        "labeled_only": True,
        "batch_size": 64,
        "device": device,
        "counts": counts,
        "total": total,
        "note": ("Embeddings are features for downstream RL/eval; no metric "
                 "computed here. Test-split volumes included only so the "
                 "sealed final evaluation can run later."),
    }
    with open(SIDECAR, "w") as f:
        json.dump(sidecar, f, indent=2)
    print(f"sidecar -> {SIDECAR}", flush=True)


if __name__ == "__main__":
    main()
