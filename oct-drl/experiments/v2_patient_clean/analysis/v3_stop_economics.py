"""V3 stop economics — exact expected returns of k-scan policies, k = 1..K,
under Reward V2-old (telescoping) vs Reward V3 (non-telescoping).

Purpose (pre-registered in reports/v2_reward_design.md):
  Numeric demonstration that the 1-scan policy, provably the rational optimum
  of the telescoping Reward-V2-old surface, is no longer identically optimal
  under Reward V3. For every labeled volume of a given split (intended:
  data/splits/v2/train.csv with data/embeddings_v2/ + the V2 probe), compute
  the EXACT undiscounted episode return of deterministic k-scan-then-STOP
  policies under both reward parameterizations, and report the argmax-k
  distribution per reward model.

STATUS / GOVERNANCE:
  - RUN ONLY against V2 embeddings (data/embeddings_v2/) + the pinned V2
    probe classifier, on TRAIN or VAL splits. TEST is sealed: this script
    REFUSES any split csv whose name is test.csv.
  - A smoke run against V1 embeddings/classifier on 2 volumes is permitted
    solely to prove the script executes; such output is NON-FINAL and must
    be labeled as such (--tag SMOKE_V1_NONFINAL).

Idealized navigation model (documented, analytic): the agent starts at the
first selected position; moving between consecutively selected positions
costs ceil(|dpos| / 32) steps (max jump per action); each SELECT costs 1
step; no revisits occur (r_revisit = 0). This is an upper-bound-efficiency
model: it favors neither reward parameterization, and it makes returns
exactly computable without rollouts.

Reward models (full definitions in reports/v2_reward_design.md):
  V2-old (reference, frozen C0 coefficients):
    R(k) = w_clinical*(logp_pooled(S_k) - log(1/C))          [telescopes]
         + w_lesion*Coverage(S_k)
         - lambda*n_steps
         + w_terminal*(+1 if correct else -1)*max(e_min, 1 - n_steps/N)
  V3 (reference candidate R0: beta=0.05, kappa=0.03, P_trunc=1.0):
    R_stop(k)  = w_clinical*sum_{i in S_k} (logp_i - log(1/C))  [per-scan,
                 signed, non-telescoping]
               + beta*k                                         [evidence]
               + w_lesion*Coverage(S_k)                         [PBRS]
               - lambda*n_steps
               + w_q*(logp_pooled(S_k) - log(1/C)) - kappa*k    [terminal]
    R_trunc(k) = same + w_q*(logp_pooled - log(1/C)) - kappa*k - P_trunc
    (truncation pays the forced-classification outcome value minus the
     pre-registered penalty; differs from a valid STOP by exactly P_trunc)

Selection policies compared (deterministic given the probe):
  greedy_pooled   : first scan = central (Central-1, the V2-old-optimal
                    start); each next scan greedily maximizes the POOLED
                    logp of the selected set (oracle-greedy upper bound on
                    what navigation can harvest from the pooled channel).
  greedy_evidence : scans ordered by individual per-scan logp descending
                    (the policy the V3 per-scan clinical channel pays for;
                    also the probe-evidence top-K baseline form).
  uniform         : k evenly spaced positions across [0, N).
"""

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from src.training.baselines import _load_classifier  # noqa: E402

LOG_HALF = math.log(0.5)  # zero-information baseline, C = 2 classes
MAX_JUMP = 32             # largest |dpos| per action

V2_OLD = dict(w_clinical=1.0, w_lesion=2.0, step_cost=0.01,
              w_terminal=1.0, e_min=0.2)
V3_REF = dict(w_clinical=1.0, w_lesion=2.0, step_cost=0.01,
              beta=0.05, kappa=0.03, p_trunc=1.0, w_q=1.0)


class Probe:
    """Thin wrapper: per-scan and pooled log P_true through the frozen head.

    Phase 4 verified head(z) on one row == forward() on a one-row volume to
    1e-6; _load_classifier sets eval() (dropout disabled) and no-grad params.
    """

    def __init__(self, clf, label):
        self.head = clf.head
        self.label = label

    def _logp(self, gs):
        with torch.no_grad():
            out = self.head(torch.from_numpy(gs).float())
            return torch.log_softmax(out, dim=-1)[..., self.label].numpy()

    def per_scan(self, z):
        return self._logp(z)                      # (n,)

    def pooled(self, z, idxs):
        return float(self._logp(z[list(idxs)].mean(axis=0, keepdims=True))[0])

    def pooled_batch(self, gs):
        return self._logp(gs)                     # (m,)

    def correct(self, z, idxs):
        g = torch.from_numpy(z[list(idxs)].mean(axis=0, keepdims=True)).float()
        with torch.no_grad():
            logits = self.head(g)
        return bool(int(logits.argmax(dim=-1)[0]) == self.label)


def nav_steps(order):
    """Idealized step count: start AT order[0]; each hop costs
    ceil(|dpos|/32) moves; each SELECT costs 1 step; no revisits."""
    steps = sum(math.ceil(abs(b - a) / MAX_JUMP)
                for a, b in zip(order[:-1], order[1:]))
    return steps + len(order)


def coverage(burden, idxs):
    b_tot = float(burden.sum())
    if b_tot <= 0:
        return 0.0
    return float(min(1.0, burden[list(idxs)].sum() / b_tot))


def build_policies(probe, z, lps, k_max):
    """Return {name: (orders[k-1], pooled_logp[k-1])} for k = 1..k_max."""
    n = z.shape[0]
    central = n // 2

    # greedy_pooled: central first, then oracle-greedy on pooled logp
    gp_orders, gp_lps = [central], [probe.pooled(z, [central])]
    zt = z.astype(np.float32)
    for _ in range(k_max - 1):
        chosen = set(gp_orders)
        cand = [j for j in range(n) if j not in chosen]
        k1 = len(gp_orders) + 1
        gs = (zt[gp_orders].sum(axis=0, keepdims=True) + zt[cand]) / k1
        gains = probe.pooled_batch(gs)
        j = cand[int(np.argmax(gains))]
        gp_orders.append(j)
        gp_lps.append(float(np.max(gains)))

    # greedy_evidence: individual per-scan logp ranking
    ge_order = [int(j) for j in np.argsort(-lps)[:k_max]]
    ge_orders = [ge_order[:k] for k in range(1, k_max + 1)]
    ge_lps = [probe.pooled(z, o) for o in ge_orders]

    # uniform: k evenly spaced positions (k=1 -> central)
    uni_orders, uni_lps = [], []
    for k in range(1, k_max + 1):
        idxs = ([central] if k == 1 else
                sorted({int(round(i * (n - 1) / (k - 1))) for i in range(k)}))
        uni_orders.append(idxs)
        uni_lps.append(probe.pooled(z, idxs))

    gp_orders = [gp_orders[:k] for k in range(1, k_max + 1)]
    return {"greedy_pooled": (gp_orders, gp_lps),
            "greedy_evidence": (ge_orders, ge_lps),
            "uniform": (uni_orders, uni_lps)}


def exact_returns(probe, z, lps, burden, order, pooled_lp):
    """Exact returns of one k-scan-then-STOP prefix under both rewards."""
    n = z.shape[0]
    k = len(order)
    steps = nav_steps(order)
    cov = coverage(burden, order)
    evid_sum = float(np.sum(lps[order] - LOG_HALF))  # signed per-scan sum
    correct = probe.correct(z, order)

    r2 = (V2_OLD["w_clinical"] * (pooled_lp - LOG_HALF)
          + V2_OLD["w_lesion"] * cov
          - V2_OLD["step_cost"] * steps
          + V2_OLD["w_terminal"] * (1.0 if correct else -1.0)
          * max(V2_OLD["e_min"], 1.0 - steps / n))

    nonterm = (V3_REF["w_clinical"] * evid_sum
               + V3_REF["beta"] * k
               + V3_REF["w_lesion"] * cov
               - V3_REF["step_cost"] * steps)
    term = V3_REF["w_q"] * (pooled_lp - LOG_HALF) - V3_REF["kappa"] * k
    r3_stop = nonterm + term
    r3_trunc = nonterm + term - V3_REF["p_trunc"]

    return {
        "k": k, "n_steps": steps, "coverage": cov,
        "evidence_sum": evid_sum, "pooled_logp": pooled_lp,
        "correct": correct,
        "R_v2old": r2, "R_v3_stop": r3_stop, "R_v3_trunc": r3_trunc,
        # rational-continue diagnostic: marginal clinical+evidence value of
        # the k-th selected scan minus its terminal evidence cost kappa
        "v3_marginal_w_clin_ell_plus_beta_minus_kappa":
            V3_REF["w_clinical"] * float(lps[order[-1]] - LOG_HALF)
            + V3_REF["beta"] - V3_REF["kappa"],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--embeddings-dir", required=True)
    ap.add_argument("--classifier", required=True)
    ap.add_argument("--split-csv", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--k-max", type=int, default=20)
    ap.add_argument("--limit", type=int, default=0,
                    help=">0: only the first N labeled volumes (smoke runs)")
    ap.add_argument("--tag", default="",
                    help="mandatory for smoke runs, e.g. SMOKE_V1_NONFINAL")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    split_path = Path(args.split_csv)
    if split_path.name == "test.csv":
        raise SystemExit("REFUSED: TEST split is sealed. "
                         "This script accepts train/val only.")

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    clf_path = Path(args.classifier)
    clf = _load_classifier(clf_path if clf_path.is_absolute()
                           else ROOT / clf_path)

    df = pd.read_csv(split_path)
    df = df[df.labeled].reset_index(drop=True)
    if args.limit > 0:
        df = df.head(args.limit)

    emb_dir = Path(args.embeddings_dir)
    k_max = args.k_max

    per_volume = []
    for _, row in df.iterrows():
        name = row["name"]
        emb_path = emb_dir / f"{name}.emb.pt"
        if not emb_path.exists():
            per_volume.append({"volume": name, "error": "embedding missing"})
            continue
        d = torch.load(emb_path, weights_only=True)
        z = d["emb"].numpy().astype(np.float32)
        burden = d["burden"].numpy().astype(np.float64)
        label = int(row["label"])
        n = z.shape[0]
        probe = Probe(clf, label)
        lps = probe.per_scan(z)

        vol = {"volume": name, "label": label, "n_scans": n,
               "p_true_central": float(math.exp(lps[n // 2])),
               "per_scan_logp_median": float(np.median(lps)),
               "policies": {}}
        for pname, (orders, plps) in build_policies(probe, z, lps,
                                                    k_max).items():
            rows = [exact_returns(probe, z, lps, burden, orders[k - 1],
                                  plps[k - 1])
                    for k in range(1, k_max + 1)]
            best2 = max(rows, key=lambda r: r["R_v2old"])
            best3 = max(rows, key=lambda r: r["R_v3_stop"])
            vol["policies"][pname] = {
                "per_k": rows,
                "argmax_k_v2old": best2["k"],
                "R_v2old_at_argmax": best2["R_v2old"],
                "argmax_k_v3": best3["k"],
                "R_v3_stop_at_argmax": best3["R_v3_stop"],
                "k1_optimal_v2old": best2["k"] == 1,
                "k1_optimal_v3": best3["k"] == 1,
                "R_v3_trunc_at_kmax": rows[-1]["R_v3_trunc"],
            }
        per_volume.append(vol)

    ok = [v for v in per_volume if "policies" in v]
    summary = {"n_volumes_requested": len(per_volume),
               "n_volumes_evaluated": len(ok),
               "k_max": k_max,
               "reward_models": {"v2_old": V2_OLD, "v3_ref": V3_REF},
               "tag": args.tag or "FINAL_CANDIDATE",
               "split_csv": str(split_path),
               "embeddings_dir": str(emb_dir),
               "classifier": str(args.classifier),
               "seed": args.seed}
    for pname in ("greedy_pooled", "greedy_evidence", "uniform"):
        ks2 = [v["policies"][pname]["argmax_k_v2old"] for v in ok]
        ks3 = [v["policies"][pname]["argmax_k_v3"] for v in ok]
        summary[pname] = {
            "argmax_k_v2old_hist": {int(k): ks2.count(k)
                                    for k in sorted(set(ks2))},
            "argmax_k_v3_hist": {int(k): ks3.count(k)
                                 for k in sorted(set(ks3))},
            "frac_k1_optimal_v2old":
                float(np.mean([k == 1 for k in ks2])) if ok else None,
            "frac_k1_optimal_v3":
                float(np.mean([k == 1 for k in ks3])) if ok else None,
            "mean_argmax_k_v2old": float(np.mean(ks2)) if ok else None,
            "mean_argmax_k_v3": float(np.mean(ks3)) if ok else None,
        }

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({"summary": summary,
                                    "per_volume": per_volume}, indent=1))
    print(out_path)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
