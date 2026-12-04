"""Fold-isolation tests (protocol G1/G4): the sealed cv_folds_v21.csv has
zero grouping-key overlap between folds, and every fold probe's training
lists (incl. the deterministic internal val split) exclude the held-out
fold's volumes AND keys.
"""

# COPIED from v21_research/tests/test_fold_isolation.py @ a046f819b279d83eddf74c3cdcf9c0a8e424888f into v21_finalization
# for the bounded M4 experiment (sealed pre-registration
# reports/V21_FINALIZATION_PREREGISTRATION.md section 9). The
# v21_research original is READ-ONLY; edit only this copy.
import pandas as pd

from src.probes.fold_probe import (FOLDS_CSV, fold_split,
                                   internal_val_split, load_folds)


def test_cv_folds_zero_key_overlap():
    df = load_folds(FOLDS_CSV)
    keys_by_fold = {f: set(g["grouping_key"]) for f, g in df.groupby("fold")}
    folds = sorted(keys_by_fold)
    assert folds == [0, 1, 2, 3, 4]
    for i, f1 in enumerate(folds):
        for f2 in folds[i + 1:]:
            overlap = keys_by_fold[f1] & keys_by_fold[f2]
            assert not overlap, f"key overlap folds {f1}/{f2}: {overlap}"


def test_cv_folds_expected_shape():
    df = pd.read_csv(FOLDS_CSV)
    assert len(df) == 160                    # V2 train+val pool
    assert set(df.columns) >= {"name", "disease", "labeled", "grouping_key",
                               "fold"}
    assert df["name"].is_unique


def test_fold_probe_training_excludes_held_out_fold():
    df = load_folds(FOLDS_CSV)
    for f in range(5):
        pool, held = fold_split(df, f)
        # volume-level and key-level exclusion
        assert not set(pool["name"]) & set(held["name"])
        assert not set(pool["grouping_key"]) & set(held["grouping_key"])
        assert len(pool) + len(held) == len(df)
        # internal val: subset of pool, key-grouped (no straddle)
        tr, val = internal_val_split(pool)
        assert not set(tr["name"]) & set(val["name"])
        assert not set(tr["grouping_key"]) & set(val["grouping_key"])
        assert len(tr) + len(val) == len(pool)
        assert len(val) > 0                   # selection signal exists
        # internal val rule is deterministic
        tr2, val2 = internal_val_split(pool)
        assert tr["name"].tolist() == tr2["name"].tolist()
        assert val["name"].tolist() == val2["name"].tolist()
