"""A2: STOP economics — does the frozen Reward-V2 surface rationally favor
1-scan episodes?

Read-only analysis:
 (a) empirical returns by episode structure from frozen C4 val traces;
 (b) telescoping bound on the clinical channel;
 (c) counterfactual clinical gain of a SECOND SELECT, computed with the
     frozen probe classifier on val-split embeddings (allowed; test.csv and
     test embeddings are NOT touched);
 (d) discount-factor arithmetic on the terminal reward.
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
OUT = Path(__file__).resolve().parent / "out"
OUT.mkdir(exist_ok=True)

from src.training.baselines import _load_classifier  # noqa: E402

GAMMA = 0.99
STEP_COST = 0.02
W_CLINICAL = 1.0
W_TERMINAL = 1.0
FROZEN_EP = {"seed1": "3000", "seed2": "4500", "seed3": "4000"}


def load_traces(seed, ep):
    p = ROOT / "runs/5c_level6/C4_step_high" / seed / f"val_traces_ep{ep}.jsonl"
    return [json.loads(l) for l in p.read_text().splitlines() if l.strip()]


def main():
    results = {}

    # (a) empirical returns by structure on the three frozen policies
    rows = []
    for seed, ep in FROZEN_EP.items():
        rows += load_traces(seed, ep)
    by_struct = {}
    for r in rows:
        key = (r["termination_type"], min(r["n_selected"], 3))
        by_struct.setdefault(key, []).append(
            sum(r["reward_component_totals"].values()))
    results["empirical_return_by_(termination,n_selected_capped3)"] = {
        f"{k[0]}|nsel={k[1]}": {"n": len(v), "mean": float(np.mean(v)),
                                "std": float(np.std(v))}
        for k, v in sorted(by_struct.items())}

    # (b) telescoping bound: sum of r_clinical over an episode equals
    # w_clinical * (logp_true(final pooled g) - log(0.5)), hence in
    # (-inf, +0.6932]. Verified against traces: component sum equals
    # final logp - log(0.5).
    clin_sums = np.array([r["reward_component_totals"]["r_clinical"]
                          for r in rows])
    results["clinical_channel_bound"] = {
        "theory_max": float(-np.log(0.5)),
        "observed_max_episode_sum": float(clin_sums.max()),
        "observed_mean_episode_sum": float(clin_sums.mean()),
        "frac_episodes_within_0.02_of_max": float(
            (clin_sums > -np.log(0.5) - 0.02).mean()),
        "note": "entire clinical channel telescopes to <= +0.6932 no matter "
                "how many scans are SELECTed",
    }

    # (c) counterfactual: value of a 2nd SELECT on val volumes
    clf = _load_classifier(ROOT / "checkpoints/classifier.pt")
    val_csv = ROOT / "data/splits/val.csv"
    import pandas as pd
    df = pd.read_csv(val_csv)
    df = df[df.labeled].reset_index(drop=True)

    def logp_true(g, label):
        with torch.no_grad():
            out = clf(torch.from_numpy(g).float().unsqueeze(0))
            # forward mean-pools dim 0 -> logits shape (2,)
            lp = torch.log_softmax(out, dim=-1)[label]
        return float(lp)

    per_volume = []
    for _, row in df.iterrows():
        d = torch.load(ROOT / "data/embeddings" / f"{row['name']}.emb.pt",
                       weights_only=True)
        z = d["emb"].numpy().astype(np.float32)
        burden = d["burden"].numpy()
        label = int(row["label"])
        n = z.shape[0]
        central = n // 2
        # first SELECT = central scan (Central-1 policy, the strongest
        # deterministic baseline per Phase 4)
        lp1 = logp_true(z[central], label)
        # ORACLE second scan: max over all other positions of logp of the
        # running mean of {central, j} — an upper bound no policy can exceed.
        # forward() would pool all rows into one volume, so apply the head
        # per candidate pooled vector (Phase 4 verified head == one-row
        # forward to 1e-6).
        gs = (z[central][None, :] + z) / 2.0
        with torch.no_grad():
            out = clf.head(torch.from_numpy(gs).float())  # (n, 2)
            lps = torch.log_softmax(out, dim=-1)[:, label].numpy()
        best_j = int(lps.argmax())
        lp2_oracle = float(lps[best_j])
        # random-1 neighbor second scan (±8 typical move)
        j2 = min(n - 1, central + 8)
        lp2_near = logp_true((z[central] + z[j2]) / 2.0, label)
        # full-volume pooled logp (upper reference)
        lp_full = logp_true(z.mean(axis=0), label)
        per_volume.append({
            "volume": row["name"], "label": label,
            "lp_central1": lp1,
            "d_logp_oracle_2nd": lp2_oracle - lp1,
            "oracle_2nd_pos": best_j,
            "d_logp_near_2nd": lp2_near - lp1,
            "d_logp_full_volume": lp_full - lp1,
            "p_true_central": float(np.exp(lp1)),
        })

    dv = pd.DataFrame(per_volume)
    results["counterfactual_second_select_val"] = {
        "n_volumes": len(dv),
        "p_true_after_central1_mean": float(dv.p_true_central.mean()),
        "p_true_after_central1_median": float(dv.p_true_central.median()),
        "d_logp_oracle_2nd_mean": float(dv.d_logp_oracle_2nd.mean()),
        "d_logp_oracle_2nd_median": float(dv.d_logp_oracle_2nd.median()),
        "d_logp_oracle_2nd_max": float(dv.d_logp_oracle_2nd.max()),
        "frac_volumes_oracle_2nd_gain_gt_step_cost":
            float((dv.d_logp_oracle_2nd > STEP_COST).mean()),
        "d_logp_near_2nd_mean": float(dv.d_logp_near_2nd.mean()),
        "d_logp_full_volume_mean": float(dv.d_logp_full_volume.mean()),
        "step_cost": STEP_COST,
        "per_volume": per_volume,
    }

    # (d) discount arithmetic: present value of a correct terminal (+~0.99)
    # and of the bounded clinical channel, as a function of stop step t
    disc = {}
    for t in (2, 5, 10, 20, 40, 64):
        disc[t] = {"gamma^t": float(GAMMA ** t),
                   "PV_terminal_+1": float(GAMMA ** t * 1.0)}
    results["discounting"] = {
        "gamma": GAMMA, "per_t": disc,
        "note": "PV gap between stopping at t=2 vs t=64 for the SAME "
                "correct terminal: +0.98 vs +0.53 — a ~0.45 guaranteed "
                "present-value bonus for stopping immediately",
    }

    out_path = OUT / "a2_stop_economics.json"
    out_path.write_text(json.dumps(results, indent=1))
    print(out_path)
    print(json.dumps({k: v for k, v in results.items()
                      if k != "counterfactual_second_select_val"}, indent=1))
    c = results["counterfactual_second_select_val"]
    print({k: v for k, v in c.items() if k != "per_volume"})


if __name__ == "__main__":
    main()
