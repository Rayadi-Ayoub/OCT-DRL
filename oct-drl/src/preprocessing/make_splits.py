"""Dataset + splits for the processed OCT volumes (npz files).

Split is GROUPED BY EYE (eye_id parsed from the filename), stratified by
disease, so volumes from the same eye never appear in both train and test.

Usage:
  python -m src.preprocessing.make_splits \
      --data data/processed --out data/splits --seed 42
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=Path("data/processed"))
    ap.add_argument("--out", type=Path, default=Path("data/splits"))
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--test-size", type=float, default=0.2)
    ap.add_argument("--val-size", type=float, default=0.15)
    args = ap.parse_args()

    df = pd.read_csv(args.data / "metadata.csv")
    # group by PATIENT-EYE (case_id + eye_id): eye_id alone repeats across
    # cases (AMD01 and AMD02 both have an eye "01"), which would merge
    # unrelated patients into one split group
    df["eye_key"] = df.case_id.astype(str) + "_" + df.eye_id.astype(str)
    eyes = df[["eye_key", "disease"]].drop_duplicates()

    # stratified split on patient-eyes
    train_eyes, test_eyes = train_test_split(
        eyes, test_size=args.test_size, random_state=args.seed,
        stratify=eyes["disease"],
    )
    val_frac_of_train = args.val_size / (1 - args.test_size)
    train_eyes, val_eyes = train_test_split(
        train_eyes, test_size=val_frac_of_train,
        random_state=args.seed, stratify=train_eyes["disease"],
    )

    splits = {
        "train": set(train_eyes.eye_key),
        "val": set(val_eyes.eye_key),
        "test": set(test_eyes.eye_key),
    }
    args.out.mkdir(parents=True, exist_ok=True)
    for split, eye_set in splits.items():
        part = df[df.eye_key.isin(eye_set)]
        n_eyes = part.eye_key.nunique()
        part = part.drop(columns=["eye_key"])
        part["label"] = (part.disease == "DME").astype(int)  # 0=AMD 1=DME
        part.to_csv(args.out / f"{split}.csv", index=False)
        lab = part[part.labeled]
        print(f"{split:5s}: {len(part):3d} volumes "
              f"({n_eyes} eyes) | labeled: {len(lab):3d} "
              f"| AMD {sum(part.disease=='AMD')} / DME {sum(part.disease=='DME')}")


if __name__ == "__main__":
    main()
