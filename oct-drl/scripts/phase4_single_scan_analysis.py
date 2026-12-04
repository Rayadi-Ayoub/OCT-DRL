"""Phase 4 runner — single-B-scan informativeness analysis.

Run from repo root:
    python -m scripts.phase4_single_scan_analysis

Uses ONLY the verified frozen checkpoint checkpoints/classifier.pt
(md5-checked, eval mode, gradients disabled). Nothing is trained. Lesion
burden is post-hoc analysis only.

Outputs:
    results/phase4/slice_predictions.csv
    results/phase4/volume_summary.csv
    results/phase4/random1_summary.csv
    results/phase4/phase4_summary.json
    reports/figures/phase4/*.png
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.evaluation.single_scan_analysis import (
    bootstrap_volume_mean, build_cohort, central1, lesion_strata, oracle1,
    position_profile, predict_slices, random1, load_frozen_classifier,
    slice_predictions_for_volume, spearman_burden_confidence, volume_summary,
)

EMB_DIR = Path("data/embeddings")
SPLITS = Path("data/splits")
CKPT = Path("checkpoints/classifier.pt")
OUT = Path("results/phase4")
FIG = Path("reports/figures/phase4")
SEED = 42
N_REPS = 1000


def figures(slices, vols, rand, pos, strata):
    FIG.mkdir(parents=True, exist_ok=True)
    colors = {"AMD": "tab:red", "DME": "tab:blue", "ALL": "black"}

    # 1. per-volume fraction correct
    fig, ax = plt.subplots(figsize=(7, 4))
    for split, df in vols.groupby("split"):
        ax.hist(df["frac_correct"], bins=20, alpha=0.55, label=f"{split} (n={len(df)})")
    ax.set_xlabel("fraction of single B-scans correct per volume")
    ax.set_ylabel("# volumes")
    ax.set_title("Per-volume single-scan correctness (volume-macro)")
    ax.legend()
    fig.tight_layout(); fig.savefig(FIG / "1_volume_frac_correct.png", dpi=110)
    plt.close(fig)

    # 2/3. accuracy & true-class probability vs normalized position
    for metric, ylabel, fname in [("accuracy", "accuracy", "2_accuracy_vs_position"),
                                  ("mean_true_class_prob", "mean true-class probability",
                                   "3_prob_vs_position")]:
        fig, ax = plt.subplots(figsize=(7, 4))
        for disease, df in pos.groupby("disease"):
            ax.plot(df["bin_center"], df[metric], ".-", color=colors[disease],
                    label=disease, alpha=0.8)
        ax.set_xlabel("normalized B-scan position"); ax.set_ylabel(ylabel)
        ax.set_title(f"{ylabel} vs slice position (20 bins)")
        ax.legend(); fig.tight_layout()
        fig.savefig(FIG / f"{fname}.png", dpi=110); plt.close(fig)

    # 4/5. true-class probability vs lesion burden per disease
    for disease in ("AMD", "DME"):
        df = slices[slices.disease == disease]
        fig, ax = plt.subplots(figsize=(6.5, 4))
        ax.scatter(df["lesion_burden"], df["true_class_probability"],
                   s=2, alpha=0.08, color=colors[disease])
        ax.set_xlabel("lesion burden (post-hoc)")
        ax.set_ylabel("true-class probability")
        ax.set_title(f"{disease}: confidence vs lesion burden")
        fig.tight_layout()
        fig.savefig(FIG / f"{'4' if disease=='AMD' else '5'}_prob_vs_burden_{disease}.png",
                    dpi=110)
        plt.close(fig)

    # 6. lesion-positive vs zero-burden confidence
    fig, ax = plt.subplots(figsize=(7, 4))
    data, labels = [], []
    for disease in ("AMD", "DME"):
        for lp, lab in ((False, "zero-burden"), (True, "lesion+")):
            data.append(slices[(slices.disease == disease)
                               & (slices.lesion_positive == lp)]
                        ["true_class_probability"])
            labels.append(f"{disease}\n{lab}")
    ax.boxplot(data, tick_labels=labels, showfliers=False)
    ax.set_ylabel("true-class probability")
    ax.set_title("Confidence: lesion-positive vs zero-burden slices")
    fig.tight_layout(); fig.savefig(FIG / "6_lesion_vs_zero_confidence.png", dpi=110)
    plt.close(fig)

    # 7. representative volume profiles (documented selection: per disease,
    #    the volumes with highest / lowest per-volume Spearman corr)
    from scipy.stats import spearmanr
    fig, axes = plt.subplots(2, 2, figsize=(12, 7))
    for col, disease in enumerate(("AMD", "DME")):
        cors = []
        for v, g in slices[slices.disease == disease].groupby("volume_id"):
            if g["lesion_burden"].max() > 0 and len(g) > 2:
                cors.append((spearmanr(g["lesion_burden"],
                                       g["true_class_probability"]).statistic, v))
        cors.sort()
        for row, (lab, pick) in enumerate((("lowest corr", cors[0]),
                                           ("highest corr", cors[-1]))):
            rho, v = pick
            g = slices[slices.volume_id == v]
            ax = axes[row, col]
            ax.plot(g["slice_index"], g["true_class_probability"],
                    color="black", lw=1, label="true-class prob")
            ax2 = ax.twinx()
            ax2.fill_between(g["slice_index"], g["lesion_burden"],
                             color="tab:orange", alpha=0.4, label="lesion burden")
            ax2.set_ylabel("lesion burden", color="tab:orange")
            ax.set_title(f"{v} ({disease}) — {lab} (rho={rho:.2f})", fontsize=9)
            ax.set_xlabel("B-scan index")
    fig.suptitle("Representative volume profiles: confidence vs burden")
    fig.tight_layout(); fig.savefig(FIG / "7_volume_profiles.png", dpi=110)
    plt.close(fig)

    # 8. Random-1 accuracy distribution (re-sample to show spread)
    rng = np.random.default_rng(SEED)
    fig, ax = plt.subplots(figsize=(7, 4))
    for split, sdf in slices.groupby("split"):
        vols = [g["correct"].to_numpy() for _, g in sdf.groupby("volume_id")]
        accs = [sum(g[rng.integers(len(g))] for g in vols) / len(vols)
                for _ in range(N_REPS)]
        ax.hist(accs, bins=30, alpha=0.55, label=f"{split}")
    ax.set_xlabel("Random-1 volume accuracy"); ax.set_ylabel("# repetitions")
    ax.set_title(f"Random-1 distribution ({N_REPS} reps, seed={SEED})")
    ax.legend(); fig.tight_layout()
    fig.savefig(FIG / "8_random1_distribution.png", dpi=110); plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    cls = load_frozen_classifier(CKPT)
    cohort = build_cohort(EMB_DIR, SPLITS)

    print("=== cohort ===")
    print(cohort.groupby(["split", "disease"]).size().unstack(fill_value=0))
    print("total:", len(cohort))

    frames = []
    for _, row in cohort.iterrows():
        frames.append(slice_predictions_for_volume(
            cls, EMB_DIR / f"{row.volume_id}.emb.pt", row))
    slices = pd.concat(frames, ignore_index=True)
    slices.to_csv(OUT / "slice_predictions.csv", index=False)
    assert not slices[["p_AMD", "p_DME"]].isna().any().any()
    assert np.allclose(slices.p_AMD + slices.p_DME, 1.0, atol=1e-4)
    print(f"\nslice rows: {len(slices)} "
          f"(= {cohort.shape[0]} volumes x slices)")

    vols = volume_summary(slices)
    vols.to_csv(OUT / "volume_summary.csv", index=False)

    rand = random1(slices, n_reps=N_REPS, seed=SEED)
    rand.to_csv(OUT / "random1_summary.csv", index=False)
    cent = central1(slices)
    orac = oracle1(slices)
    strata = lesion_strata(slices)
    pos = position_profile(slices)
    spear = spearman_burden_confidence(slices)

    print("\n=== slice-level accuracy (descriptive, correlated slices) ===")
    print(slices.groupby("split")["correct"].mean().round(4))
    print("\n=== volume-macro fraction correct ===")
    for split, df in vols.groupby("split"):
        m, lo, hi = bootstrap_volume_mean(df["frac_correct"].to_numpy(), seed=SEED)
        s = df["frac_correct"]
        print(f"{split:5s} mean={s.mean():.4f} median={s.median():.4f} "
              f"sd={s.std():.4f} IQR=[{s.quantile(.25):.4f},{s.quantile(.75):.4f}] "
              f"min={s.min():.4f} max={s.max():.4f} | boot95=[{lo:.4f},{hi:.4f}]")
    print("\n=== true-class probability (volume means across volumes) ===")
    for split, df in vols.groupby("split"):
        print(f"{split:5s} mean-of-mean={df.mean_true_class_prob.mean():.4f} "
              f"median={df.mean_true_class_prob.median():.4f} "
              f"mean-of-max={df.max_true_class_prob.mean():.4f} "
              f"mean-of-min={df.min_true_class_probability.mean():.4f}")
    print("\n=== Random-1 (1000 reps, seed 42) ===\n", rand.round(4))
    print("\n=== Central-1 ===\n", cent.round(4))
    print("\n=== Oracle-1 (POST-HOC, NOT DEPLOYABLE) ===\n", orac.round(4))
    print("\n=== lesion strata ===\n", strata.round(4))
    print("\n=== Spearman(burden, confidence) ===\n", spear.round(4))

    summary = {
        "seed": SEED, "n_reps_random1": N_REPS,
        "classifier_md5": "76b468f6c7690f2669bb39de64f77fcd",
        "cohort": {
            "total_volumes": int(len(cohort)),
            "amd": int((cohort.disease == "AMD").sum()),
            "dme": int((cohort.disease == "DME").sum()),
            "by_split": cohort.split.value_counts().to_dict(),
            "total_slices": int(len(slices)),
            "variable_depth_volumes": vols[vols.n_slices != 512]
                .volume_id.tolist(),
        },
        "slice_accuracy_by_split": slices.groupby("split")["correct"]
            .mean().to_dict(),
        "volume_macro_frac_correct": {
            s: {"mean": float(g.frac_correct.mean()),
                "median": float(g.frac_correct.median()),
                "std": float(g.frac_correct.std()),
                "iqr": [float(g.frac_correct.quantile(.25)),
                        float(g.frac_correct.quantile(.75))],
                "min": float(g.frac_correct.min()),
                "max": float(g.frac_correct.max())}
            for s, g in vols.groupby("split")},
        "random1": rand.to_dict("records"),
        "central1": cent.to_dict("records"),
        "oracle1_posthoc": orac.to_dict("records"),
        "lesion_strata": strata.to_dict("records"),
        "spearman_burden_confidence": spear.to_dict("records"),
    }
    (OUT / "phase4_summary.json").write_text(json.dumps(summary, indent=2))
    figures(slices, vols, rand, pos, strata)
    print(f"\noutputs -> {OUT}; figures -> {FIG}")


if __name__ == "__main__":
    main()
