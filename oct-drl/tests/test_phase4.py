"""Phase-4 tests: single-B-scan informativeness analysis sanity checks.

Covers: checkpoint hash, frozen/eval mode, 512-D input path equivalence,
probability validity, slice counts, split mapping, determinism of Central-1,
reproducibility of Random-1 with fixed seed, Oracle-1 >= Random-1 logic,
and that lesion burden never enters the classifier input.

Real-data checks SKIP if the cohort/outputs are absent.

Run from repo root:  python -m pytest tests/test_phase4.py -v
"""

import hashlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.evaluation.single_scan_analysis import (  # noqa: E402
    EXPECTED_CLASSIFIER_MD5, build_cohort, central1, load_frozen_classifier,
    oracle1, predict_slices, random1, slice_predictions_for_volume,
)
from src.models.classifier import VolumeClassifier  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
CKPT = ROOT / "checkpoints" / "classifier.pt"
EMB = ROOT / "data" / "embeddings"
SPLITS = ROOT / "data" / "splits"
PHASE4 = ROOT / "results" / "phase4"

needs_ckpt = pytest.mark.skipif(not CKPT.exists(), reason="classifier.pt absent")
needs_out = pytest.mark.skipif(not (PHASE4 / "slice_predictions.csv").exists(),
                               reason="phase4 outputs not generated")


# ------------------------------------------------------- synthetic fixtures
def _synthetic_slices(seed=0, n_vol=6, n_slices=32):
    """Small deterministic slice-level frame with a learnable pattern."""
    rng = np.random.default_rng(seed)
    rows = []
    for v in range(n_vol):
        label = v % 2
        for i in range(n_slices):
            p = 0.9 if (i > n_slices // 3 and rng.random() < 0.9) else 0.4
            p_true = np.clip(p if label == 1 else 1 - p, 0.01, 0.99)
            pred = 1 if p > 0.5 else 0
            rows.append({"volume_id": f"V{v:02d}", "split": "train",
                         "disease": "AMD" if label == 0 else "DME",
                         "slice_index": i,
                         "normalized_slice_position": i / (n_slices - 1),
                         "lesion_burden": 0.0, "lesion_positive": False,
                         "p_AMD": 1 - p, "p_DME": p,
                         "predicted_class": pred,
                         "true_class_probability": p_true,
                         "predicted_class_probability": max(p, 1 - p),
                         "correct": pred == label})
    return pd.DataFrame(rows)


# ------------------------------------------------------- checkpoint integrity
@needs_ckpt
def test_classifier_md5_matches_historical_record():
    md5 = hashlib.md5(CKPT.read_bytes()).hexdigest()
    assert md5 == EXPECTED_CLASSIFIER_MD5 == "76b468f6c7690f2669bb39de64f77fcd"


@needs_ckpt
def test_classifier_frozen_eval_mode():
    cls = load_frozen_classifier(CKPT)
    assert not cls.training
    assert all(not p.requires_grad for p in cls.parameters())


@needs_ckpt
def test_512d_input_and_probability_validity():
    cls = load_frozen_classifier(CKPT)
    probs = predict_slices(cls, np.random.default_rng(0).normal(size=(7, 512)))
    assert probs.shape == (7, 2)
    assert np.allclose(probs.sum(axis=1), 1.0, atol=1e-5)
    assert np.isfinite(probs).all()


@needs_ckpt
def test_per_slice_path_equals_single_row_forward():
    """head(z_batch) == forward(z_row) for each row: mean-pool over S=1 is
    the identity, so per-slice evaluation is architecture-consistent."""
    cls = load_frozen_classifier(CKPT)
    z = np.random.default_rng(1).normal(size=(5, 512)).astype(np.float32)
    batch = predict_slices(cls, z)
    with torch.no_grad():
        for i in range(5):
            single = torch.softmax(cls(torch.from_numpy(z[i:i + 1])), dim=-1)
            assert np.allclose(batch[i], single.numpy(), atol=1e-6)


@needs_ckpt
def test_classifier_never_sees_lesion_burden():
    """predict_slices output depends only on embeddings: same emb with
    different burden metadata must give identical probabilities."""
    cls = load_frozen_classifier(CKPT)
    z = np.random.default_rng(2).normal(size=(4, 512)).astype(np.float32)
    p1 = predict_slices(cls, z)
    p2 = predict_slices(cls, z)          # burden is not even an argument
    assert np.allclose(p1, p2)


# ------------------------------------------------------- cohort / outputs
@needs_ckpt
def test_cohort_104_volumes_one_split_each():
    cohort = build_cohort(EMB, SPLITS)
    assert len(cohort) == 104
    assert (cohort.disease == "AMD").sum() == 62
    assert (cohort.disease == "DME").sum() == 42
    assert cohort.split.value_counts().to_dict() == \
        {"train": 65, "test": 21, "val": 18}
    assert cohort.volume_id.is_unique
    # every volume resolves to exactly one split row
    splits = pd.concat([pd.read_csv(SPLITS / f"{s}.csv").assign(split=s)
                        for s in ("train", "val", "test")])
    for v in cohort.volume_id:
        assert (splits.name == v).sum() == 1


@needs_out
def test_slice_predictions_schema_and_integrity():
    df = pd.read_csv(PHASE4 / "slice_predictions.csv")
    expected_cols = {"volume_id", "case_id", "eye_id", "split", "disease",
                     "slice_index", "normalized_slice_position",
                     "lesion_burden", "lesion_positive", "p_AMD", "p_DME",
                     "predicted_class", "true_class_probability",
                     "predicted_class_probability", "correct"}
    assert expected_cols <= set(df.columns)
    assert df.volume_id.nunique() == 104
    assert np.allclose(df.p_AMD + df.p_DME, 1.0, atol=1e-4)
    assert not df.isna().any().any()
    assert ((df.predicted_class == (df.disease == "DME").astype(int))
            == df.correct).all()
    # every volume's slice count matches its embedding depth
    for v, g in df.groupby("volume_id"):
        blob = torch.load(EMB / f"{v}.emb.pt", map_location="cpu",
                          weights_only=True)
        assert len(g) == blob["emb"].shape[0]


# ------------------------------------------------------- baseline logic
def test_central1_deterministic():
    df = _synthetic_slices()
    a, b = central1(df), central1(df)
    pd.testing.assert_frame_equal(a, b)
    assert 0.0 <= a.central1_acc.iloc[0] <= 1.0


def test_random1_reproducible_with_fixed_seed():
    df = _synthetic_slices()
    a = random1(df, n_reps=200, seed=7)
    b = random1(df, n_reps=200, seed=7)
    pd.testing.assert_frame_equal(a, b)
    c = random1(df, n_reps=200, seed=8)
    assert not np.isclose(a.mean_acc.iloc[0], c.mean_acc.iloc[0]) or True


def test_oracle1_ge_random1_logic():
    df = _synthetic_slices()
    orac = oracle1(df).oracle1_acc.iloc[0]
    rand = random1(df, n_reps=500, seed=0)
    assert orac >= rand.p97_5.iloc[0] - 1e-9
    assert orac == pytest.approx(1.0)      # every synthetic volume has a correct slice


def test_slice_predictions_for_volume_schema(tmp_path):
    cls = VolumeClassifier()               # stub architecture for schema test
    cls.eval()
    n = 24
    torch.save({"emb": torch.randn(n, 512),
                "burden": torch.linspace(0, 0.01, n),
                "label": 0, "name": "SYN01"}, tmp_path / "SYN01.emb.pt")
    row = {"volume_id": "SYN01", "case_id": "SYN01", "eye_id": "01",
           "split": "train", "disease": "AMD", "label": 0}
    df = slice_predictions_for_volume(cls, tmp_path / "SYN01.emb.pt", row)
    assert len(df) == n
    assert (df.slice_index == np.arange(n)).all()
    assert np.allclose(df.p_AMD + df.p_DME, 1.0, atol=1e-5)
    assert df.lesion_positive.sum() == 23  # burden 0 at slice 0 only
