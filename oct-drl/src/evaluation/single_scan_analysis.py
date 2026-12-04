"""Phase 4 — single-B-scan informativeness analysis (frozen genuine V1 classifier).

Pure, testable analysis functions. Lesion burden is used ONLY as post-hoc
ground truth — it is never an input to the classifier.

Classifier path (documented, architecture-consistent):
the historical VolumeClassifier.forward(z) mean-pools rows then applies the
MLP head. For a single B-scan, mean-pool over S=1 is the identity, so
per-slice evaluation = head(z_slice) — computed here as `cls.head(z_batch)`
on the (N,512) embedding matrix, which is exactly equivalent to N separate
forward calls with one row each. Verified by test (test_phase4.py).
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.models.classifier import VolumeClassifier

EXPECTED_CLASSIFIER_MD5 = "76b468f6c7690f2669bb39de64f77fcd"


def load_frozen_classifier(ckpt_path, expected_md5: str = EXPECTED_CLASSIFIER_MD5):
    """Load the genuine V1 classifier head, frozen, eval-mode. Verifies md5."""
    data = Path(ckpt_path).read_bytes()
    md5 = hashlib.md5(data).hexdigest()
    assert md5 == expected_md5, f"classifier md5 {md5} != expected {expected_md5}"
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    cls = VolumeClassifier()
    cls.load_state_dict(ckpt["classifier"], strict=True)
    cls.eval()
    for p in cls.parameters():
        p.requires_grad_(False)
    return cls


def predict_slices(cls: VolumeClassifier, emb: np.ndarray) -> np.ndarray:
    """Per-slice class probabilities for an (N,512) embedding matrix.

    Returns (N, 2) softmax probabilities [p_AMD, p_DME]. Gradients disabled.
    """
    with torch.no_grad():
        logits = cls.head(torch.from_numpy(np.asarray(emb, dtype=np.float32)))
        return torch.softmax(logits, dim=-1).numpy()


def build_cohort(emb_dir, splits_dir) -> pd.DataFrame:
    """Cohort table: one row per labeled volume with an embedding file."""
    emb_dir = Path(emb_dir)
    splits = pd.concat([
        pd.read_csv(Path(splits_dir) / f"{s}.csv").assign(split=s)
        for s in ("train", "val", "test")
    ])
    rows = []
    for f in sorted(emb_dir.glob("*.emb.pt")):
        name = f.name[: -len(".emb.pt")]
        hit = splits[splits.name == name]
        assert len(hit) == 1, f"{name}: expected exactly one split row"
        row = hit.iloc[0]
        rows.append({"volume_id": name, "disease": row.disease,
                     "label": int(row.label), "split": row.split,
                     "case_id": row.case_id, "eye_id": row.eye_id})
    return pd.DataFrame(rows)


def slice_predictions_for_volume(cls, emb_path, volume_row) -> pd.DataFrame:
    """Per-slice prediction frame for one volume."""
    blob = torch.load(emb_path, map_location="cpu", weights_only=True)
    emb = blob["emb"].numpy()
    burden = blob["burden"].numpy()
    n = emb.shape[0]
    assert burden.shape[0] == n
    probs = predict_slices(cls, emb)                      # (N,2)
    pred = probs.argmax(axis=1)
    label = int(volume_row["label"])
    return pd.DataFrame({
        "volume_id": volume_row["volume_id"],
        "case_id": volume_row["case_id"],
        "eye_id": volume_row["eye_id"],
        "split": volume_row["split"],
        "disease": volume_row["disease"],
        "slice_index": np.arange(n),
        "normalized_slice_position": np.arange(n) / (n - 1) if n > 1 else 0.0,
        "lesion_burden": burden,                          # post-hoc only
        "lesion_positive": burden > 0,
        "p_AMD": probs[:, 0],
        "p_DME": probs[:, 1],
        "predicted_class": pred,
        "true_class_probability": probs[:, label],
        "predicted_class_probability": probs[np.arange(n), pred],
        "correct": pred == label,
    })


def volume_summary(slices: pd.DataFrame) -> pd.DataFrame:
    """One row per volume: macro single-scan correctness + confidence."""
    g = slices.groupby(["volume_id", "split", "disease"], as_index=False)
    return g.agg(
        n_slices=("slice_index", "size"),
        frac_correct=("correct", "mean"),
        mean_true_class_prob=("true_class_probability", "mean"),
        median_true_class_prob=("true_class_probability", "median"),
        max_true_class_prob=("true_class_probability", "max"),
        min_true_class_probability=("true_class_probability", "min"),
        max_burden=("lesion_burden", "max"),
        frac_lesion_positive=("lesion_positive", "mean"),
    )


def random1(slices: pd.DataFrame, n_reps: int = 1000, seed: int = 0) -> pd.DataFrame:
    """Random-1 baseline: one random B-scan per volume, n_reps repetitions.

    Volume-level accuracy per repetition, summarized per split.
    """
    rng = np.random.default_rng(seed)
    rows = []
    for split, sdf in slices.groupby("split"):
        vols = [(v, g["correct"].to_numpy()) for v, g in sdf.groupby("volume_id")]
        accs = np.empty(n_reps)
        for rep in range(n_reps):
            hits = sum(g[rng.integers(len(g))] for _, g in vols)
            accs[rep] = hits / len(vols)
        rows.append({"split": split, "n_reps": n_reps, "seed": seed,
                     "mean_acc": accs.mean(), "std_acc": accs.std(),
                     "p2_5": np.percentile(accs, 2.5),
                     "p97_5": np.percentile(accs, 97.5)})
    return pd.DataFrame(rows)


def central1(slices: pd.DataFrame) -> pd.DataFrame:
    """Central-1 baseline: deterministic central B-scan (index N//2)."""
    rows = []
    for split, sdf in slices.groupby("split"):
        hits = 0
        vols = list(sdf.groupby("volume_id"))
        for _, g in vols:
            g = g.sort_values("slice_index")
            hits += bool(g["correct"].iloc[len(g) // 2])
        rows.append({"split": split, "n_volumes": len(vols),
                     "central1_acc": hits / len(vols)})
    return pd.DataFrame(rows)


def oracle1(slices: pd.DataFrame) -> pd.DataFrame:
    """ORACLE / POST-HOC / NOT DEPLOYABLE: >=1 correct slice per volume,
    and best-slice true-class probability."""
    rows = []
    for split, sdf in slices.groupby("split"):
        vols = list(sdf.groupby("volume_id"))
        any_correct = np.mean([g["correct"].any() for _, g in vols])
        best_prob = np.mean([g["true_class_probability"].max() for _, g in vols])
        rows.append({"split": split, "n_volumes": len(vols),
                     "oracle1_acc": float(any_correct),
                     "mean_best_slice_prob": float(best_prob)})
    return pd.DataFrame(rows)


def bootstrap_volume_mean(values: np.ndarray, n_boot: int = 10_000,
                          seed: int = 0):
    """95% CI for a volume-level mean, bootstrapped BY VOLUME (slices within
    a volume are correlated and never resampled independently)."""
    rng = np.random.default_rng(seed)
    values = np.asarray(values, dtype=float)
    n = len(values)
    means = rng.choice(values, size=(n_boot, n), replace=True).mean(axis=1)
    return float(means.mean()), float(np.percentile(means, 2.5)), \
        float(np.percentile(means, 97.5))


def position_profile(slices: pd.DataFrame, n_bins: int = 20) -> pd.DataFrame:
    """Accuracy / true-class probability binned by normalized slice position."""
    df = slices.copy()
    df["pos_bin"] = np.clip((df["normalized_slice_position"] * n_bins)
                            .astype(int), 0, n_bins - 1)
    g = df.groupby(["disease", "pos_bin"], as_index=False).agg(
        accuracy=("correct", "mean"),
        mean_true_class_prob=("true_class_probability", "mean"),
        n=("slice_index", "size"),
        bin_center=("normalized_slice_position", "mean"),
    )
    overall = df.groupby("pos_bin", as_index=False).agg(
        accuracy=("correct", "mean"),
        mean_true_class_prob=("true_class_probability", "mean"),
        n=("slice_index", "size"),
        bin_center=("normalized_slice_position", "mean"),
    ).assign(disease="ALL")
    return pd.concat([g, overall], ignore_index=True)


def lesion_strata(slices: pd.DataFrame) -> pd.DataFrame:
    """Lesion-positive vs zero-burden slices, per disease (post-hoc)."""
    g = slices.groupby(["disease", "lesion_positive"], as_index=False).agg(
        n_slices=("slice_index", "size"),
        accuracy=("correct", "mean"),
        mean_true_class_prob=("true_class_probability", "mean"),
        median_true_class_prob=("true_class_probability", "median"),
    )
    return g


def spearman_burden_confidence(slices: pd.DataFrame) -> pd.DataFrame:
    """Spearman(burden, true-class probability) per disease and pooled."""
    from scipy.stats import spearmanr
    rows = []
    for name, sdf in [("AMD", slices[slices.disease == "AMD"]),
                      ("DME", slices[slices.disease == "DME"]),
                      ("ALL", slices)]:
        rho, p = spearmanr(sdf["lesion_burden"], sdf["true_class_probability"])
        rows.append({"group": name, "spearman_rho": float(rho),
                     "p_value": float(p), "n_slices": len(sdf)})
    return pd.DataFrame(rows)
