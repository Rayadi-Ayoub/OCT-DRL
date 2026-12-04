"""A8: Single-scan saturation analysis on the CLEAN V2 pipeline.

V2 amendment-8 rerun of V1 Phase 4 (reports/04_single_scan_informativeness.md)
using data/embeddings_v2/ and the clean-split V2 probe
checkpoints/v2/classifier.pt (md5 9fd5392341f14204cb4a7b10e7047af9).

Cohort discipline (binding): TRAIN+VAL labeled volumes only (83).
data/splits/v2/test.csv is NEVER read — the 21 test volumes are sealed for
the final evaluation. Lesion burden is post-hoc ground truth only; it never
enters the classifier.

Reuses src/evaluation/single_scan_analysis.py functions unchanged; only the
cohort builder, checkpoint loader (different md5), uniform-K, and
full-volume pooled baselines are new.

Outputs: results/v2_patient_clean/saturation/*.csv|json
Seeds: analysis/bootstrap seed 42; Random-1 1000 reps seed 42.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from src.evaluation.single_scan_analysis import (  # noqa: E402
    bootstrap_volume_mean,
    central1,
    lesion_strata,
    load_frozen_classifier,
    oracle1,
    position_profile,
    predict_slices,
    random1,
    slice_predictions_for_volume,
    spearman_burden_confidence,
    volume_summary,
)

V2_CLASSIFIER_MD5 = "9fd5392341f14204cb4a7b10e7047af9"
SEED = 42
OUT = ROOT / "results/v2_patient_clean/saturation"
OUT.mkdir(parents=True, exist_ok=True)


def build_cohort_v2():
    """TRAIN+VAL labeled volumes only. test.csv is never touched."""
    emb_dir = ROOT / "data/embeddings_v2"
    splits = pd.concat([
        pd.read_csv(ROOT / "data/splits/v2/train.csv").assign(split="train"),
        pd.read_csv(ROOT / "data/splits/v2/val.csv").assign(split="val"),
    ])
    splits = splits[splits.labeled]
    rows = []
    for f in sorted(emb_dir.glob("*.emb.pt")):
        name = f.name[: -len(".emb.pt")]
        hit = splits[splits.name == name]
        if len(hit) == 0:
            continue  # unlabeled or sealed-test volume: excluded
        assert len(hit) == 1, f"{name}: expected exactly one split row"
        row = hit.iloc[0]
        label = int(row.label)
        assert (row.disease == "AMD") == (label == 0), f"{name}: label mismatch"
        rows.append({"volume_id": name, "disease": row.disease,
                     "label": label, "split": row.split,
                     "case_id": row.case_id, "eye_id": str(row.eye_id)})
    return pd.DataFrame(rows)


def uniform_k_accs(cohort, cls, ks=(1, 2, 5, 10)):
    """Uniform-K: mean-pool K interior-uniformly-spaced slices, classify.

    Indices: round(linspace(0, n-1, K+2)[1:-1]) — endpoints excluded, so
    K=1 is the central slice (uniform-1 == Central-1 by construction).
    Deterministic; no seed needed.
    """
    rows = []
    for k in ks:
        recs = []
        for _, v in cohort.iterrows():
            import torch
            blob = torch.load(ROOT / "data/embeddings_v2"
                              / f"{v.volume_id}.emb.pt",
                              map_location="cpu", weights_only=True)
            emb = blob["emb"].numpy()
            n = emb.shape[0]
            idx = np.round(np.linspace(0, n - 1, k + 2)[1:-1]).astype(int)
            pooled = emb[idx].mean(axis=0, keepdims=True).astype(np.float32)
            pred = int(predict_slices(cls, pooled).argmax(axis=1)[0])
            recs.append({"volume_id": v.volume_id, "split": v.split,
                         "disease": v.disease, "correct": pred == v.label})
        df = pd.DataFrame(recs)
        for split, sdf in df.groupby("split"):
            rows.append({"K": k, "split": split, "n_volumes": len(sdf),
                         "acc": float(sdf.correct.mean())})
        for disease, sdf in df.groupby("disease"):
            rows.append({"K": k, "split": f"all_{disease}",
                         "n_volumes": len(sdf),
                         "acc": float(sdf.correct.mean())})
        rows.append({"K": k, "split": "all", "n_volumes": len(df),
                     "acc": float(df.correct.mean())})
    return pd.DataFrame(rows)


def full_volume_accs(cohort, cls):
    """Full-volume pooled (all slices mean-pooled) — the dense upper bound."""
    recs = []
    for _, v in cohort.iterrows():
        import torch
        blob = torch.load(ROOT / "data/embeddings_v2"
                          / f"{v.volume_id}.emb.pt",
                          map_location="cpu", weights_only=True)
        emb = blob["emb"].numpy()
        pooled = emb.mean(axis=0, keepdims=True).astype(np.float32)
        pred = int(predict_slices(cls, pooled).argmax(axis=1)[0])
        recs.append({"volume_id": v.volume_id, "split": v.split,
                     "disease": v.disease, "correct": pred == v.label})
    df = pd.DataFrame(recs)
    rows = [{"split": s, "n_volumes": len(g), "acc": float(g.correct.mean())}
            for s, g in df.groupby("split")]
    rows += [{"split": f"all_{d}", "n_volumes": len(g),
              "acc": float(g.correct.mean())} for d, g in df.groupby("disease")]
    rows.append({"split": "all", "n_volumes": len(df),
                 "acc": float(df.correct.mean())})
    return pd.DataFrame(rows), df


def central_vs_peripheral(slices):
    """Central = normalized position in [0.4, 0.6); peripheral = <0.1 or >=0.9."""
    df = slices.copy()
    pos = df.normalized_slice_position
    df["zone"] = np.where((pos >= 0.4) & (pos < 0.6), "central",
                 np.where((pos < 0.1) | (pos >= 0.9), "peripheral", "mid"))
    df = df[df.zone != "mid"]
    out = df.groupby(["disease", "zone"], as_index=False).agg(
        n_slices=("slice_index", "size"),
        accuracy=("correct", "mean"),
        mean_true_class_prob=("true_class_probability", "mean"),
        mean_pred_class_prob=("predicted_class_probability", "mean"),
    )
    allz = df.groupby("zone", as_index=False).agg(
        n_slices=("slice_index", "size"),
        accuracy=("correct", "mean"),
        mean_true_class_prob=("true_class_probability", "mean"),
        mean_pred_class_prob=("predicted_class_probability", "mean"),
    ).assign(disease="ALL")
    return pd.concat([out, allz], ignore_index=True)


def burden_bins(slices):
    """Confidence (p_true / max prob) across lesion-burden bins, per disease.

    Bins: burden==0, then terciles of the positive-burden slices.
    """
    rows = []
    for disease, sdf in slices.groupby("disease"):
        pos = sdf[sdf.lesion_burden > 0]
        edges = [0.0] + list(np.quantile(pos.lesion_burden, [1/3, 2/3])) \
            + [pos.lesion_burden.max() + 1e-12]
        bins = pd.cut(sdf.lesion_burden, bins=[-1e-12, 0.0] + edges[1:],
                      labels=["zero", "pos_low", "pos_mid", "pos_high"],
                      include_lowest=True)
        tmp = sdf.assign(burden_bin=bins)
        g = tmp.groupby("burden_bin", observed=True, as_index=False).agg(
            n_slices=("slice_index", "size"),
            accuracy=("correct", "mean"),
            mean_true_class_prob=("true_class_probability", "mean"),
            mean_pred_class_prob=("predicted_class_probability", "mean"),
            mean_burden=("lesion_burden", "mean"),
        ).assign(disease=disease)
        rows.append(g)
    return pd.concat(rows, ignore_index=True)


def main():
    cls = load_frozen_classifier(ROOT / "checkpoints/v2/classifier.pt",
                                 expected_md5=V2_CLASSIFIER_MD5)
    cohort = build_cohort_v2()
    print(f"cohort: {len(cohort)} volumes "
          f"({(cohort.split == 'train').sum()} train / "
          f"{(cohort.split == 'val').sum()} val); "
          f"{(cohort.disease == 'AMD').sum()} AMD / "
          f"{(cohort.disease == 'DME').sum()} DME")

    frames = [slice_predictions_for_volume(
        cls, ROOT / "data/embeddings_v2" / f"{v.volume_id}.emb.pt", v)
        for _, v in cohort.iterrows()]
    slices = pd.concat(frames, ignore_index=True)
    slices.to_csv(OUT / "slice_predictions.csv", index=False)
    print(f"slices: {len(slices)} rows")

    vsum = volume_summary(slices)
    vsum.to_csv(OUT / "volume_summary.csv", index=False)

    # A. slice-level accuracy + volume-macro frac correct + bootstrap CI
    slice_acc = slices.groupby("split").correct.mean()
    macro = {}
    for split, g in vsum.groupby("split"):
        m, lo, hi = bootstrap_volume_mean(g.frac_correct.to_numpy(),
                                          n_boot=10_000, seed=SEED)
        macro[split] = {"n_volumes": len(g),
                        "mean_frac_correct": float(g.frac_correct.mean()),
                        "median_frac_correct": float(g.frac_correct.median()),
                        "sd": float(g.frac_correct.std()),
                        "min": float(g.frac_correct.min()),
                        "max": float(g.frac_correct.max()),
                        "boot_mean": m, "boot_ci95": [lo, hi]}
    macro["all"] = {"n_volumes": len(vsum),
                    "mean_frac_correct": float(vsum.frac_correct.mean()),
                    "median_frac_correct": float(vsum.frac_correct.median())}

    # B. true-class probability summary
    p_true = {s: {"mean_of_means": float(g.mean_true_class_prob.mean()),
                  "median": float(g.median_true_class_prob.median()),
                  "mean_of_max": float(g.max_true_class_prob.mean()),
                  "mean_of_min": float(g.min_true_class_probability.mean())}
              for s, g in vsum.groupby("split")}

    # C. position deciles (accuracy + confidence vs position)
    pos = position_profile(slices, n_bins=10)
    pos.to_csv(OUT / "position_deciles.csv", index=False)

    # D. lesion strata + spearman + burden bins
    strata = lesion_strata(slices)
    strata.to_csv(OUT / "lesion_strata.csv", index=False)
    spear = spearman_burden_confidence(slices)
    spear.to_csv(OUT / "spearman_burden_confidence.csv", index=False)
    bb = burden_bins(slices)
    bb.to_csv(OUT / "burden_bins.csv", index=False)

    # E. central vs peripheral
    cvp = central_vs_peripheral(slices)
    cvp.to_csv(OUT / "central_vs_peripheral.csv", index=False)

    # F. baselines
    r1 = random1(slices, n_reps=1000, seed=SEED)
    c1 = central1(slices)
    o1 = oracle1(slices)
    baselines = r1.merge(c1, on="split").merge(o1, on="split")
    baselines.to_csv(OUT / "baselines.csv", index=False)

    # G. uniform-K + full-volume pooled
    uk = uniform_k_accs(cohort, cls)
    uk.to_csv(OUT / "uniform_k.csv", index=False)
    fv, fv_per_vol = full_volume_accs(cohort, cls)
    fv.to_csv(OUT / "full_volume.csv", index=False)
    fv_per_vol.to_csv(OUT / "full_volume_per_volume.csv", index=False)

    # per-disease slice accuracy by split
    per_dis = slices.groupby(["split", "disease"]).correct.mean().unstack()

    summary = {
        "classifier": "checkpoints/v2/classifier.pt",
        "classifier_md5": V2_CLASSIFIER_MD5,
        "classifier_val_acc_at_selection": 0.667,
        "classifier_val_auc": 0.933,
        "cohort": {"n_volumes": len(cohort),
                   "splits": {s: int((cohort.split == s).sum())
                              for s in ("train", "val")},
                   "diseases": {d: int((cohort.disease == d).sum())
                                for d in ("AMD", "DME")},
                   "test_volumes": "SEALED — never read (21 volumes)",
                   "n_slices": int(len(slices))},
        "seed": SEED,
        "slice_accuracy": {s: float(v) for s, v in slice_acc.items()},
        "slice_accuracy_all": float(slices.correct.mean()),
        "slice_accuracy_by_disease": {
            s: {d: float(v) for d, v in row.items()}
            for s, row in per_dis.iterrows()},
        "volume_macro_frac_correct": macro,
        "true_class_prob": p_true,
        "baselines": baselines.to_dict("records"),
        "uniform_k": uk.to_dict("records"),
        "full_volume": fv.to_dict("records"),
        "lesion_strata": strata.to_dict("records"),
        "spearman_burden_confidence": spear.to_dict("records"),
        "central_vs_peripheral": cvp.to_dict("records"),
    }
    (OUT / "saturation_summary.json").write_text(json.dumps(summary, indent=1))

    # console digest
    print("\n=== digest ===")
    print("slice acc:", {s: round(float(v), 3) for s, v in slice_acc.items()},
          "all:", round(float(slices.correct.mean()), 3))
    print("per-disease slice acc:\n", per_dis.round(3))
    print("macro:", {s: (round(m["mean_frac_correct"], 3),
                         [round(x, 3) for x in m["boot_ci95"]])
                     for s, m in macro.items() if "boot_ci95" in m})
    print("baselines:\n", baselines.round(3))
    print("uniform-K:\n", uk.round(3))
    print("full-volume:\n", fv.round(3))
    print("strata:\n", strata.round(3))
    print("spearman:\n", spear.round(4))
    print("central vs peripheral:\n", cvp.round(3))
    print(f"\nwrote {OUT}")


if __name__ == "__main__":
    main()
