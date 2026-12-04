"""A1: Reward decomposition from existing C4_step_high validation traces.

Read-only. Parses runs/5c_level6/*/seed*/val_traces_ep*.jsonl and quantifies
each reward component's magnitude across real episodes. No files modified;
outputs JSON to experiments/v2_patient_clean/analysis/out/.
"""
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent / "out"
OUT.mkdir(exist_ok=True)

COMPONENTS = ["r_clinical", "r_lesion", "r_step", "r_revisit", "r_terminal",
              "r_invalid"]

# Frozen final-test checkpoints per seed (results/final_test/final_test_summary.json)
FROZEN_EP = {"seed1": "3000", "seed2": "4500", "seed3": "4000"}


def load_traces(config, seed, ep):
    p = ROOT / "runs/5c_level6" / config / seed / f"val_traces_ep{ep}.jsonl"
    if not p.exists():
        return []
    return [json.loads(l) for l in p.read_text().splitlines() if l.strip()]


def summarize(rows):
    n = len(rows)
    comp = {c: np.array([r["reward_component_totals"][c] for r in rows])
            for c in COMPONENTS}
    total = sum(comp.values())
    out = {
        "n_episodes": n,
        "total_reward_mean": float(total.mean()),
        "components": {},
        "lesion_share_of_positive": float(
            comp["r_lesion"].sum() /
            max(1e-12, (comp["r_clinical"].clip(min=0).sum()
                        + comp["r_lesion"].sum()
                        + comp["r_terminal"].clip(min=0).sum()))),
        "termination": {},
        "n_selected_hist": {},
    }
    for c in COMPONENTS:
        v = comp[c]
        out["components"][c] = {
            "mean": float(v.mean()), "std": float(v.std()),
            "median": float(np.median(v)),
            "p95": float(np.percentile(v, 95)),
            "max": float(v.max()), "min": float(v.min()),
            "frac_zero": float((v == 0).mean()),
        }
    for tt in ("stop", "truncated"):
        sel = [r for r in rows if r["termination_type"] == tt]
        out["termination"][tt] = {
            "n": len(sel), "frac": len(sel) / n,
            "mean_reward": float(np.mean(
                [sum(r["reward_component_totals"].values()) for r in sel]))
            if sel else None,
            "mean_n_selected": float(np.mean([r["n_selected"] for r in sel]))
            if sel else None,
            "mean_correct": float(np.mean(
                [r["terminal_pred"] == r["true_label"] for r in sel]))
            if sel and tt == "stop" else None,
        }
    from collections import Counter
    out["n_selected_hist"] = dict(Counter(r["n_selected"] for r in rows))
    out["frac_episodes_lt2_selected"] = float(
        np.mean([r["n_selected"] < 2 for r in rows]))
    out["frac_zero_selected"] = float(np.mean([r["n_selected"] == 0 for r in rows]))
    out["mean_steps"] = float(np.mean([r["n_steps"] for r in rows]))
    out["mean_inspection_ratio"] = float(np.mean(
        [r["inspection_ratio"] for r in rows]))
    return out


def main():
    results = {}
    for config in ("C0_ref", "C4_step_high", "C6_revisit_high"):
        for seed in ("seed1", "seed2", "seed3"):
            # end-of-training snapshot
            rows = load_traces(config, seed, "5000")
            if rows:
                results[f"{config}/{seed}/ep5000"] = summarize(rows)
            # frozen-checkpoint snapshot (C4 only, defined by final test)
            if config == "C4_step_high":
                rows = load_traces(config, seed, FROZEN_EP[seed])
                if rows:
                    results[f"{config}/{seed}/ep{FROZEN_EP[seed]}_FROZEN"] = \
                        summarize(rows)

    # C4 training evolution (seed1): component means across checkpoints
    evo = {}
    for ep in range(250, 5001, 250):
        rows = load_traces("C4_step_high", "seed1", f"{ep:04d}")
        if rows:
            comp = {c: float(np.mean([r["reward_component_totals"][c]
                                      for r in rows])) for c in COMPONENTS}
            comp["mean_n_selected"] = float(np.mean(
                [r["n_selected"] for r in rows]))
            comp["frac_stop"] = float(np.mean(
                [r["termination_type"] == "stop" for r in rows]))
            evo[ep] = comp
    results["_evolution_C4_seed1"] = evo

    # lesion-vs-clinical direct comparison on frozen C4 traces
    comp_rows = []
    for seed in ("seed1", "seed2", "seed3"):
        rows = load_traces("C4_step_high", seed, FROZEN_EP[seed])
        for r in rows:
            comp_rows.append((r["reward_component_totals"]["r_clinical"],
                              r["reward_component_totals"]["r_lesion"],
                              r["lesion_coverage"]))
    cl = np.array([x[0] for x in comp_rows])
    le = np.array([x[1] for x in comp_rows])
    cov = np.array([x[2] if x[2] is not None else np.nan for x in comp_rows])
    results["_frozen_C4_lesion_vs_clinical"] = {
        "n": len(comp_rows),
        "clinical_mean": float(cl.mean()),
        "lesion_mean": float(le.mean()),
        "lesion_over_clinical": float(le.mean() / cl.mean()),
        "lesion_frac_zero": float((le == 0).mean()),
        "lesion_max": float(le.max()),
        "coverage_mean": float(np.nanmean(cov)),
        "coverage_frac_zero": float(np.nanmean(cov == 0)),
        "frac_episodes_lesion_exceeds_clinical": float((le > cl).mean()),
    }

    out_path = OUT / "a1_reward_decomposition.json"
    out_path.write_text(json.dumps(results, indent=1))
    print(out_path)
    # console digest
    for k in sorted(results):
        if k.startswith("_"):
            continue
        r = results[k]
        print(f"{k}: total={r['total_reward_mean']:+.3f} "
              f"clin={r['components']['r_clinical']['mean']:+.3f} "
              f"les={r['components']['r_lesion']['mean']:+.4f} "
              f"step={r['components']['r_step']['mean']:+.3f} "
              f"rev={r['components']['r_revisit']['mean']:+.4f} "
              f"term={r['components']['r_terminal']['mean']:+.3f} "
              f"n_sel<2={r['frac_episodes_lt2_selected']:.2f}")


if __name__ == "__main__":
    main()
