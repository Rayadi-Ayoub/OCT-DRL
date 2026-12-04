"""A3: State sufficiency — how much diagnostic information is in the
observation at reset (the current scan's embedding z_t alone)?

Read-only. Uses results/phase4/slice_predictions.csv (existing Phase-4
artifact) + the frozen probe on val embeddings. Design-relevant numbers are
computed on train+val only; test rows are never used for conclusions.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent / "out"
OUT.mkdir(exist_ok=True)


def main():
    df = pd.read_csv(ROOT / "results/phase4/slice_predictions.csv")
    dev = df[df.split.isin(["train", "val"])].copy()

    results = {}

    # (1) single-scan accuracy by position decile (train+val), per disease
    dev["pos_decile"] = pd.cut(dev.normalized_slice_position,
                               bins=np.linspace(0, 1, 11),
                               labels=False, include_lowest=True)
    pos_tab = (dev.groupby(["disease", "pos_decile"])
               .agg(acc=("correct", "mean"),
                    p_true=("true_class_probability", "mean"),
                    burden=("lesion_burden", "mean"),
                    n=("correct", "size"))
               .reset_index())
    results["accuracy_by_position_decile_trainval"] = pos_tab.to_dict("records")

    # (2) confidence vs burden (Spearman, train+val, per disease)
    from scipy.stats import spearmanr
    sp = {}
    for dis in ("AMD", "DME"):
        sub = dev[dev.disease == dis]
        rho, p = spearmanr(sub.lesion_burden, sub.true_class_probability)
        sp[dis] = {"rho": float(rho), "p": float(p)}
    results["spearman_burden_confidence_trainval"] = sp

    # (3) lesion-negative slice performance (train+val)
    strata = (dev.groupby(["disease", "lesion_positive"])
              .agg(acc=("correct", "mean"),
                   p_true=("true_class_probability", "mean"),
                   n=("correct", "size")).reset_index())
    results["lesion_strata_trainval"] = strata.to_dict("records")

    # (4) the reset observation is z_t + position + budget + hist: quantify
    # how well a policy could do knowing ONLY position (position-only policy
    # = pick the decile with the highest accuracy) vs needing z_t content.
    # Central-1 numbers from Phase 4 (train/val): 0.938 / 0.944.
    # Position-only oracle per volume: accuracy of the single best decile.
    best_decile_acc = (dev.groupby("pos_decile").acc.mean() if "acc" in dev
                       else pos_tab.groupby("pos_decile").acc.mean())
    results["position_only_signal"] = {
        "best_decile": int(best_decile_acc.idxmax()),
        "best_decile_acc_trainval": float(best_decile_acc.max()),
        "worst_decile_acc_trainval": float(best_decile_acc.min()),
        "note": "a memoryless position-only rule (always go to decile "
                f"{int(best_decile_acc.idxmax())}) attains this slice "
                "accuracy without reading z_t at all",
    }

    # (5) z_t content at a RANDOM reset position: per-slice accuracy and
    # true-class prob (train+val) = what the observation at reset shows
    # the agent about the current scan.
    results["reset_observation_content_trainval"] = {
        "random_slice_acc": float(dev.correct.mean()),
        "random_slice_p_true_mean": float(dev.true_class_probability.mean()),
        "random_slice_p_true_median": float(dev.true_class_probability.median()),
        "frac_slices_p_true_gt_0.9": float(
            (dev.true_class_probability > 0.9).mean()),
        "frac_slices_p_true_lt_0.6": float(
            (dev.true_class_probability < 0.6).mean()),
    }

    # (6) correlation of slice correctness with its NEIGHBORS: does z_t tell
    # the agent about adjacent scans (smoothness => local moves suffice)?
    recs = []
    for vid, sub in dev.groupby("volume_id"):
        sub = sub.sort_values("slice_index")
        c = sub.correct.to_numpy(dtype=float)
        if len(c) > 33:
            recs.append(np.corrcoef(c[:-8], c[8:])[0, 1])
    results["slice_correctness_autocorr_lag8_trainval"] = {
        "mean": float(np.nanmean(recs)),
        "median": float(np.nanmedian(recs)),
        "note": "lag-8 autocorrelation of per-slice correctness within a "
                "volume; high value => z_t is locally informative about "
                "nearby scans (short-range moves suffice for search)",
    }

    out_path = OUT / "a3_state_sufficiency.json"
    out_path.write_text(json.dumps(results, indent=1))
    print(out_path)
    print("position deciles (train+val):")
    print(pos_tab.pivot(index="pos_decile", columns="disease",
                        values="acc").round(3))
    print(json.dumps(results["reset_observation_content_trainval"], indent=1))
    print(json.dumps(results["slice_correctness_autocorr_lag8_trainval"],
                     indent=1))
    print(json.dumps(results["lesion_strata_trainval"], indent=1))


if __name__ == "__main__":
    main()
