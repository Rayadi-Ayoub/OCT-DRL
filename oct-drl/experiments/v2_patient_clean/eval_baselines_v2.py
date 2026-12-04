"""V2 Phase J/K — selection baselines + budget curves on the VALIDATION cohort.

Cohort discipline (binding): the 18 LABELED val volumes only
(data/splits/v2/val.csv, labeled==True; 11 AMD / 7 DME, 17 case keys —
AMD30 contributes the fellow-eye pair AMD3001/AMD3002, which moves together
in every bootstrap resample). data/splits/v2/test.csv and
data/splits/test.csv are NEVER read (refused by name).

Probe: checkpoints/v2/classifier.pt, md5-verified
(9fd5392341f14204cb4a7b10e7047af9), frozen, eval mode, gradients disabled.
Classification path = VolumeClassifier.forward on the mean-pooled selected
embeddings (identical to the V2 env's terminal/forced-classification path
and to the a8 saturation analysis). Per-slice scores for probe_topk use the
documented head(z_row) path (predict_slices).

Methods
-------
  full_volume            all N embeddings pooled; K-independent (K = null).
  random_k               K unique uniform draws; N_BASELINE_DRAWS=1000 draws,
                         ONE np.random.default_rng(42) stream consumed in
                         fixed volume -> K -> draw order (rng.choice(n, k,
                         replace=False)), mirroring src/training/baselines.py
                         stream discipline. Per-volume values are draw
                         EXPECTATIONS: `correct` is the expected per-draw
                         accuracy contribution (fraction in [0,1]); the AUC/F1
                         score is the draw-mean p_AMD.
  uniform_k              interior-uniform indices
                         round(linspace(0, n-1, K+2)[1:-1]) — the a8
                         convention, so Uniform-1 == Central-1 (asserted).
  central_k              contiguous block of K scans centered at N//2
                         (start = N//2 - K//2; K=1 -> exactly N//2, the
                         Central-1 convention).
  oracle_burden_topk     top-K by GROUND-TRUTH lesion burden.
                         *** NEVER-DEPLOYABLE — privileged-information,
                         evaluation-only upper bound. ***
  probe_topk             top-K by the frozen probe's per-slice evidence
                         score, margin = |p_AMD - p_DME| (max-prob margin;
                         class-agnostic confidence; zero-training,
                         Wang-MICCAI-2022-style scan ranking).
  probe_topk_pamd        sensitivity variant: rank by p_AMD (directed
                         evidence score; picks the most AMD-confident scans).
  drl_R12_seed{0,1,2}_full
                         native frozen selection from
                         runs/v2_patient_clean/R12_lesion5_ptrunc2_gamma099/
                         seed{s}/val_traces_ep5000.jsonl — terminal_probs and
                         selected_indices used as-is (frozen screening_gates
                         convention: volume pred = argmax of restart-mean
                         terminal probs). K = null; native budget = mean
                         n_selected.
  drl_R12_seed{0,1,2}_prefix
                         PREFIX evaluation at budget K: the first K
                         uniquely-selected scans in trajectory order per
                         restart (verified by full trajectory replay against
                         the trace), re-classified by the frozen probe on the
                         mean-pooled prefix. Capped at the restart's actual
                         selections (K beyond n_selected = the native set).
                         NOTE: prefix evaluation PENALIZES late-selecting
                         policies — a scan selected at step 60 counts at K
                         but the policy may have gathered its evidence late.
                         Zero-selection restarts contribute the EMPTY SET:
                         counted as INCORRECT for accuracy, coverage 0.0, and
                         an uninformative p_AMD = 0.5 in the AUC score
                         (documented placeholder, not a probe output).
                         Restart->volume aggregation for prefix mode is
                         restart-level correctness averaged per volume
                         (differs from _full's mean-probs-argmax: an empty
                         restart cannot contribute probabilities, and the
                         assignment requires it to count as incorrect).
                         n_visited / InspectionRatio for prefix mode count
                         unique positions visited up to and including the
                         step of the K-th unique selection (replayed).

Metrics per method x K (volume = unit): accuracy, AUC (sklearn
roc_auc_score; AMD is the POSITIVE class — label encoding AMD=0 verified
against val.csv per volume, so the score is p_AMD and y = (label == 0)),
F1 (pos_label = AMD = 0), lesion coverage (burden(selected)/B_v, min 1.0;
volumes with B_v = 0 would be excluded from coverage ONLY — checked: none,
all 18 val volumes have B_v > 0), n visited/selected, InspectionRatio
(n_unique_visited / N).

Uncertainty: case-key-clustered bootstrap (resampling unit = case_id, e.g.
AMD30 -> {AMD3001, AMD3002} together — fellow-eye caveat honored), 10000
draws, seed 44, percentile 95% CIs for accuracy and coverage at each K.
DESCRIPTIVE ONLY — never gates or significance tests.

Outputs: results/v2_patient_clean/baselines/budget_curves.csv (long:
method, K, volume_id, ...), budget_curves_summary.json,
figures/{auc,accuracy,coverage}_vs_k.png (dark_background, 150 dpi).

Seeds: random_k draws 42; bootstrap 44; DRL traces are frozen artifacts
(per-restart reset seeds recorded inside the traces themselves).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.evaluation.single_scan_analysis import (  # noqa: E402
    load_frozen_classifier,
    predict_slices,
)
from src.models.dqn import ACTIONS  # noqa: E402

# ---------------------------------------------------------------- constants
V2_CLASSIFIER_MD5 = "9fd5392341f14204cb4a7b10e7047af9"
BASELINE_SEED = 42          # random_k draws (baselines.py discipline)
N_BASELINE_DRAWS = 1000
BOOTSTRAP_SEED = 44         # pre-registered (src/training/test_evaluation.py)
N_BOOTSTRAP = 10000
BUDGETS = [1, 2, 5, 10, 20, 40]
R12_CONFIG = "R12_lesion5_ptrunc2_gamma099"
DRL_SEEDS = [0, 1, 2]
DRL_EPISODE = 5000
# Frozen ep5000 val accuracies (governance-fixed; asserted, never recomputed
# from anything else): the _full mode MUST reproduce these exactly.
EXPECTED_DRL_FULL_NCORRECT = {0: 12, 1: 16, 2: 13}
EMPTY_PREFIX_SCORE = 0.5    # documented placeholder p_AMD for empty restarts

OUT = ROOT / "results" / "v2_patient_clean" / "baselines"
FIG_DIR = OUT / "figures"


def _refuse_test(path_like) -> None:
    if "test" in Path(path_like).name.lower():
        raise SystemExit(f"REFUSED: TEST split is sealed ({path_like}).")


# ------------------------------------------------------------------ loading
def build_val_cohort() -> pd.DataFrame:
    """The 18 labeled val volumes; label encoding asserted (AMD == 0)."""
    val_csv = ROOT / "data" / "splits" / "v2" / "val.csv"
    _refuse_test(val_csv)
    df = pd.read_csv(val_csv)
    df = df[df.labeled].reset_index(drop=True)
    assert len(df) == 18, f"expected 18 labeled val volumes, got {len(df)}"
    for _, r in df.iterrows():
        assert (r.disease == "AMD") == (int(r.label) == 0), \
            f"{r['name']}: label encoding mismatch (AMD must be 0)"
        assert (ROOT / "data" / "embeddings_v2" / f"{r['name']}.emb.pt").exists()
    df = df.rename(columns={"name": "volume_id"})
    df["case_key"] = df["case_id"]  # bootstrap unit (fellow eyes together)
    return df[["volume_id", "disease", "label", "case_key",
               "eye_id"]].sort_values("volume_id").reset_index(drop=True)


def load_embeddings(cohort: pd.DataFrame) -> dict:
    out = {}
    for _, v in cohort.iterrows():
        blob = torch.load(ROOT / "data" / "embeddings_v2"
                          / f"{v.volume_id}.emb.pt",
                          map_location="cpu", weights_only=True)
        emb = blob["emb"].numpy()
        burden = blob["burden"].numpy()
        assert emb.shape[0] == burden.shape[0]
        assert int(blob["label"]) == int(v.label)
        out[v.volume_id] = {"emb": emb, "burden": burden,
                            "n": emb.shape[0], "b_total": float(burden.sum())}
    return out


def load_drl_traces() -> dict:
    """seed -> sorted trace list (volume_idx, restart_id)."""
    traces = {}
    for s in DRL_SEEDS:
        path = (ROOT / "runs" / "v2_patient_clean" / R12_CONFIG / f"seed{s}"
                / f"val_traces_ep{DRL_EPISODE:04d}.jsonl")
        rows = [json.loads(line) for line in open(path, encoding="utf-8")
                if line.strip()]
        traces[s] = sorted(rows, key=lambda t: (t["volume_idx"],
                                                t["restart_id"]))
    return traces


# ------------------------------------------------------- trajectory replay
def replay_trace(t: dict) -> dict:
    """Re-simulate positions from start_pos + action_sequence (read-only
    replay of the frozen env mechanics: ACTIONS moves with boundary clip —
    a boundary-clipped non-move counts no visit; SELECT appends the current
    position if novel; STOPs do not move). Returns selection order, the
    1-based step of each unique selection, and per-step unique-visit counts.
    """
    n = int(t["volume_depth"])
    pos = int(t["start_pos"])
    selected: list[int] = []
    select_step: list[int] = []
    visited = [pos]
    unique = {pos}
    uniq_after_step: list[int] = []
    for step, a in enumerate(t["action_sequence"], start=1):
        a = int(a)
        if a < 6:
            delta = ACTIONS[a]
            new = int(np.clip(pos + delta, 0, n - 1))
            if not (new == pos and (pos + delta < 0 or pos + delta > n - 1)):
                pos = new
                visited.append(new)
                unique.add(new)
        elif a == 6 and pos not in selected:
            selected.append(pos)
            select_step.append(step)
        uniq_after_step.append(len(unique))
    rec = {"selected": selected, "select_step": select_step,
           "visited": visited, "uniq_after_step": uniq_after_step}
    # Verification against the frozen trace (hard assert — replay must be
    # exact, otherwise prefix bookkeeping is untrustworthy).
    assert selected == [int(i) for i in t["selected_indices"]], \
        f"replay mismatch (selected) {t['volume_id']} r{t['restart_id']}"
    assert visited == [int(i) for i in t["visited_indices"]], \
        f"replay mismatch (visited) {t['volume_id']} r{t['restart_id']}"
    assert len(unique) == int(t["n_unique_visited"])
    return rec


# ------------------------------------------------------------ classification
def pooled_probs(cls, emb: np.ndarray, idx) -> np.ndarray | None:
    """softmax(VolumeClassifier.forward(mean-pool(emb[idx]))) -> [p_AMD, p_DME].

    Identical to the V2 env terminal/forced-classification path. None on the
    empty set (probe is never queried on empty evidence).
    """
    idx = list(idx)
    if not idx:
        return None
    z = torch.from_numpy(emb[idx].mean(axis=0, keepdims=True)
                         .astype(np.float32))
    with torch.no_grad():
        out = cls(z)
    p = torch.softmax(out, dim=-1)
    p = p if p.dim() == 1 else p[0]
    return p.numpy()


def coverage_of(burden: np.ndarray, b_total: float, idx) -> float:
    if b_total <= 0:
        return float("nan")  # undefined; excluded from coverage only
    idx = list(idx)
    if not idx:
        return 0.0
    return min(1.0, float(burden[idx].sum()) / b_total)


# --------------------------------------------------------------- evaluators
def eval_full_volume(cls, cohort, embs) -> list[dict]:
    rows = []
    for _, v in cohort.iterrows():
        e = embs[v.volume_id]
        probs = pooled_probs(cls, e["emb"], range(e["n"]))
        rows.append({"method": "full_volume", "K": None,
                     "volume_id": v.volume_id, "score_p_amd": float(probs[0]),
                     "pred": int(probs.argmax()),
                     "correct": float(probs.argmax() == v.label),
                     "coverage": coverage_of(e["burden"], e["b_total"],
                                             range(e["n"])),
                     "n_selected": float(e["n"]), "n_visited": float(e["n"]),
                     "inspection_ratio": 1.0})
    return rows


def eval_deterministic(cls, cohort, embs, method, selector) -> list[dict]:
    """uniform_k / central_k / oracle_burden_topk / probe_topk(_pamd)."""
    rows = []
    for k in BUDGETS:
        for _, v in cohort.iterrows():
            e = embs[v.volume_id]
            idx = selector(e, k)
            probs = pooled_probs(cls, e["emb"], idx)
            rows.append({"method": method, "K": k, "volume_id": v.volume_id,
                         "score_p_amd": float(probs[0]),
                         "pred": int(probs.argmax()),
                         "correct": float(probs.argmax() == v.label),
                         "coverage": coverage_of(e["burden"], e["b_total"],
                                                 idx),
                         "n_selected": float(len(idx)),
                         "n_visited": float(len(idx)),
                         "inspection_ratio": len(idx) / e["n"]})
    return rows


def uniform_idx(e, k):
    n = e["n"]
    return np.round(np.linspace(0, n - 1, k + 2)[1:-1]).astype(int).tolist()


def central_idx(e, k):
    start = e["n"] // 2 - k // 2
    return list(range(start, start + k))


def oracle_idx(e, k):  # NEVER-DEPLOYABLE: ground-truth burden ranking
    return np.argsort(-e["burden"], kind="stable")[:k].tolist()


def e_key(e):  # embeddings dict entries carry no id; attach one at build
    return e["_volume_id"]


def eval_random_k(cls, cohort, embs) -> list[dict]:
    """ONE default_rng(42) stream, volume -> K -> draw order (frozen
    baselines.py discipline); per-volume values are draw expectations."""
    rng = np.random.default_rng(BASELINE_SEED)
    draws: dict[tuple, np.ndarray] = {}
    for _, v in cohort.iterrows():           # sorted volume order
        n = embs[v.volume_id]["n"]
        for k in BUDGETS:
            draws[(v.volume_id, k)] = np.stack(
                [rng.choice(n, size=k, replace=False)
                 for _ in range(N_BASELINE_DRAWS)])
    rows = []
    for _, v in cohort.iterrows():
        e = embs[v.volume_id]
        for k in BUDGETS:
            sel = draws[(v.volume_id, k)]                # (1000, k)
            pooled = np.stack([e["emb"][d].mean(axis=0) for d in sel]) \
                .astype(np.float32)                       # (1000, 512)
            probs = predict_slices(cls, pooled)          # head row-wise
            p_amd = probs[:, 0]
            correct_d = (probs.argmax(axis=1) == v.label).astype(float)
            cov_d = np.array([coverage_of(e["burden"], e["b_total"], d)
                              for d in sel])
            rows.append({"method": "random_k", "K": k,
                         "volume_id": v.volume_id,
                         "score_p_amd": float(p_amd.mean()),
                         "pred": int(p_amd.mean() < 0.5),  # 1=DME if p_AMD<.5
                         "correct": float(correct_d.mean()),
                         "coverage": float(cov_d.mean()),
                         "n_selected": float(k), "n_visited": float(k),
                         "inspection_ratio": k / e["n"]})
    return rows


def eval_drl(cls, cohort, embs, traces) -> tuple[list[dict], dict]:
    """_full (frozen trace convention) and _prefix (budget-K replay)."""
    rows, native = [], {}
    for s in DRL_SEEDS:
        by_vol: dict[str, list[dict]] = {}
        for t in traces[s]:
            by_vol.setdefault(t["volume_id"], []).append(t)
        n_correct_full = 0
        for _, v in cohort.iterrows():
            e = embs[v.volume_id]
            rs = by_vol[v.volume_id]
            assert len(rs) == 3
            # ---- full: argmax of restart-mean terminal probs (frozen) ----
            p_amd_full = [float(t["terminal_probs"][0]) for t in rs]
            cov_full, nsel_full, nvis_full, ir_full = [], [], [], []
            # ---- prefix budgets ----
            prefix = {k: {"p": [], "ok": [], "cov": [], "nsel": [],
                          "nvis": [], "ir": []} for k in BUDGETS}
            for t in rs:
                rec = replay_trace(t)
                sel, sel_step = rec["selected"], rec["select_step"]
                cov_full.append(coverage_of(e["burden"], e["b_total"], sel))
                nsel_full.append(len(sel))
                nvis_full.append(int(t["n_unique_visited"]))
                ir_full.append(int(t["n_unique_visited"]) / e["n"])
                for k in BUDGETS:
                    k_eff = min(k, len(sel))
                    pre = sel[:k_eff]
                    probs = pooled_probs(cls, e["emb"], pre)
                    if probs is None:      # zero-selection restart: empty set
                        p, ok = EMPTY_PREFIX_SCORE, 0.0
                        nvis = int(t["n_unique_visited"])
                    else:
                        p, ok = float(probs[0]), float(
                            int(probs.argmax()) == int(t["true_label"]))
                        step = sel_step[k_eff - 1]
                        nvis = (rec["uniq_after_step"][step - 1]
                                if k_eff < len(sel)
                                else int(t["n_unique_visited"]))
                    d = prefix[k]
                    d["p"].append(p)
                    d["ok"].append(ok)
                    d["cov"].append(coverage_of(e["burden"], e["b_total"],
                                                pre))
                    d["nsel"].append(float(k_eff))
                    d["nvis"].append(float(nvis))
                    d["ir"].append(nvis / e["n"])
            mean_p = float(np.mean(p_amd_full))
            pred_full = 0 if mean_p >= 0.5 else 1  # argmax([p_amd, p_dme])
            n_correct_full += int(pred_full == v.label)
            rows.append({"method": f"drl_R12_seed{s}_full", "K": None,
                         "volume_id": v.volume_id, "score_p_amd": mean_p,
                         "pred": pred_full,
                         "correct": float(pred_full == v.label),
                         "coverage": float(np.mean(cov_full)),
                         "n_selected": float(np.mean(nsel_full)),
                         "n_visited": float(np.mean(nvis_full)),
                         "inspection_ratio": float(np.mean(ir_full))})
            for k in BUDGETS:
                d = prefix[k]
                rows.append({"method": f"drl_R12_seed{s}_prefix", "K": k,
                             "volume_id": v.volume_id,
                             "score_p_amd": float(np.mean(d["p"])),
                             "pred": int(np.mean(d["p"]) < 0.5),
                             "correct": float(np.mean(d["ok"])),
                             "coverage": float(np.mean(d["cov"])),
                             "n_selected": float(np.mean(d["nsel"])),
                             "n_visited": float(np.mean(d["nvis"])),
                             "inspection_ratio": float(np.mean(d["ir"]))})
        assert n_correct_full == EXPECTED_DRL_FULL_NCORRECT[s], (
            f"seed{s}: full-mode accuracy {n_correct_full}/18 != frozen "
            f"{EXPECTED_DRL_FULL_NCORRECT[s]}/18")
        native[s] = {"mean_n_selected": float(np.mean(
            [r["n_selected"] for r in rows
             if r["method"] == f"drl_R12_seed{s}_full"])),
            "n_correct": n_correct_full}
    return rows, native


# --------------------------------------------------------------- bootstrap
def clustered_boot_ci(values: np.ndarray, case_keys: np.ndarray,
                      n_boot=N_BOOTSTRAP, seed=BOOTSTRAP_SEED):
    """Case-key-clustered percentile 95% CI of the volume-level mean.

    Resampling unit = case key (fellow eyes move together). Fresh
    default_rng(44) per call — deterministic per (method, K, metric).
    """
    keys = sorted(set(case_keys))
    key_sum = np.array([values[case_keys == kk].sum() for kk in keys])
    key_n = np.array([int((case_keys == kk).sum()) for kk in keys])
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(keys), size=(n_boot, len(keys)))
    stat = key_sum[draws].sum(axis=1) / key_n[draws].sum(axis=1)
    return [float(np.percentile(stat, 2.5)),
            float(np.percentile(stat, 97.5))]


# -------------------------------------------------------------- aggregation
def aggregate(rows: list[dict], cohort: pd.DataFrame) -> dict:
    df = pd.DataFrame(rows)
    df = df.merge(cohort[["volume_id", "case_key", "label", "disease"]],
                  on="volume_id", validate="m:1")
    summary: dict = {}
    for (method, k), g in df.groupby(["method", "K"], dropna=False):
        y = g["label"].to_numpy()
        y_amd = (y == 0).astype(int)
        score = g["score_p_amd"].to_numpy()
        pred = g["pred"].to_numpy()
        keys = g["case_key"].to_numpy()
        cov = g["coverage"].dropna().to_numpy()
        cov_keys = g.loc[g["coverage"].notna(), "case_key"].to_numpy()
        entry = {
            "n_volumes": int(len(g)),
            "accuracy": float(g["correct"].mean()),
            "accuracy_ci95": clustered_boot_ci(
                g["correct"].to_numpy(), keys),
            "auc_amd_positive": float(roc_auc_score(y_amd, score)),
            "f1_amd_positive": float(f1_score(y, pred, pos_label=0,
                                              zero_division=0)),
            "amd_recall": float(g.loc[g.label == 0, "correct"].mean()),
            "dme_recall": float(g.loc[g.label == 1, "correct"].mean()),
            "coverage_mean": float(cov.mean()) if len(cov) else None,
            "coverage_ci95": clustered_boot_ci(cov, cov_keys)
            if len(cov) else None,
            "coverage_n_defined": int(len(cov)),
            "mean_n_selected": float(g["n_selected"].mean()),
            "mean_n_visited": float(g["n_visited"].mean()),
            "inspection_ratio_mean": float(g["inspection_ratio"].mean()),
        }
        summary.setdefault(method, {})["native" if pd.isna(k) else str(int(k))
                                       ] = entry
    return df, summary


# ----------------------------------------------------------------- figures
LINE_STYLE = {
    "random_k": {"color": "#aaaaaa", "ls": ":", "marker": "o"},
    "uniform_k": {"color": "#4cc9f0", "ls": "-", "marker": "s"},
    "central_k": {"color": "#f72585", "ls": "-", "marker": "^"},
    "oracle_burden_topk": {"color": "#ffd166", "ls": "--", "marker": "D"},
    "probe_topk": {"color": "#80ed99", "ls": "-", "marker": "v"},
    "probe_topk_pamd": {"color": "#80ed99", "ls": ":", "marker": "v"},
    "drl_R12_seed0_prefix": {"color": "#ff9f1c", "ls": "-", "marker": "o"},
    "drl_R12_seed1_prefix": {"color": "#e71d36", "ls": "-", "marker": "o"},
    "drl_R12_seed2_prefix": {"color": "#b565e0", "ls": "-", "marker": "o"},
}


def make_figures(summary: dict, native: dict) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    metrics = [("auc_amd_positive", "AUC (AMD positive)", "auc_vs_k.png"),
               ("accuracy", "Accuracy", "accuracy_vs_k.png"),
               ("coverage_mean", "Lesion coverage", "coverage_vs_k.png")]
    for metric, ylabel, fname in metrics:
        plt.style.use("dark_background")
        fig, ax = plt.subplots(figsize=(9, 5.5), dpi=150)
        fv = summary["full_volume"]["native"][metric]
        ax.axhline(fv, color="#ffffff", lw=1.0, ls="--", alpha=0.6,
                   label=f"full_volume ({fv:.3f})")
        for method, st in LINE_STYLE.items():
            xs = [k for k in BUDGETS if str(k) in summary.get(method, {})]
            ys = [summary[method][str(k)][metric] for k in xs]
            ax.plot(xs, ys, label=method, lw=1.4, ms=4, alpha=0.9, **st)
        for s in DRL_SEEDS:  # native full-selection operating points
            m = f"drl_R12_seed{s}_full"
            ax.scatter([native[s]["mean_n_selected"]],
                       [summary[m]["native"][metric]],
                       color=LINE_STYLE[f"drl_R12_seed{s}_prefix"]["color"],
                       marker="*", s=160, zorder=5, edgecolors="white",
                       linewidths=0.6,
                       label=f"{m} @ native K≈{native[s]['mean_n_selected']:.1f}")
        ax.set_xscale("log", base=2)
        ax.set_xticks(BUDGETS)
        ax.set_xticklabels([str(k) for k in BUDGETS])
        ax.set_xlabel("budget K (selected B-scans)")
        ax.set_ylabel(ylabel)
        ax.set_title(f"V2 validation (n=18): {ylabel} vs selection budget")
        ax.grid(alpha=0.25)
        ax.legend(fontsize=7, loc="center left", bbox_to_anchor=(1.01, 0.5))
        fig.tight_layout()
        fig.savefig(FIG_DIR / fname)
        plt.close(fig)
        print(f"wrote {FIG_DIR / fname}")


# -------------------------------------------------------------------- main
def main() -> None:
    cls = load_frozen_classifier(ROOT / "checkpoints" / "v2" / "classifier.pt",
                                 expected_md5=V2_CLASSIFIER_MD5)
    cohort = build_val_cohort()
    embs = load_embeddings(cohort)
    for vid, e in embs.items():
        e["_volume_id"] = vid
    n_zero_burden = sum(1 for e in embs.values() if e["b_total"] <= 0)
    print(f"cohort: {len(cohort)} val volumes; B_v==0: {n_zero_burden} "
          "(coverage undefined there — excluded from coverage only)")

    # per-slice probe scores for probe_topk ranking (head(z_row) path)
    slice_probs = {v.volume_id: predict_slices(cls, embs[v.volume_id]["emb"])
                   for _, v in cohort.iterrows()}
    margin = {vid: np.abs(p[:, 0] - p[:, 1]) for vid, p in slice_probs.items()}
    p_amd = {vid: p[:, 0] for vid, p in slice_probs.items()}

    rows = []
    rows += eval_full_volume(cls, cohort, embs)
    rows += eval_deterministic(cls, cohort, embs, "uniform_k", uniform_idx)
    rows += eval_deterministic(cls, cohort, embs, "central_k", central_idx)
    rows += eval_deterministic(cls, cohort, embs, "oracle_burden_topk",
                               oracle_idx)
    rows += eval_deterministic(
        cls, cohort, embs, "probe_topk",
        lambda e, k: np.argsort(-margin[e_key(e)], kind="stable")[:k].tolist())
    rows += eval_deterministic(
        cls, cohort, embs, "probe_topk_pamd",
        lambda e, k: np.argsort(-p_amd[e_key(e)], kind="stable")[:k].tolist())
    rows += eval_random_k(cls, cohort, embs)
    drl_rows, native = eval_drl(cls, cohort, embs, load_drl_traces())
    rows += drl_rows

    df, summary = aggregate(rows, cohort)

    # ---- verification block ----
    u1 = df[(df.method == "uniform_k") & (df.K == 1)].set_index("volume_id")
    c1 = df[(df.method == "central_k") & (df.K == 1)].set_index("volume_id")
    assert (u1["pred"] == c1["pred"]).all(), "Uniform-1 != Central-1"
    fv_acc = summary["full_volume"]["native"]["accuracy"]
    c1_acc = summary["central_k"]["1"]["accuracy"]
    verification = {
        "classifier_md5_verified": V2_CLASSIFIER_MD5,
        "label_encoding_amd_eq_0": "asserted per volume vs val.csv",
        "cohort_n": int(len(cohort)),
        "n_case_keys": int(cohort["case_key"].nunique()),
        "fellow_eye_pair": "AMD30 -> {AMD3001, AMD3002} (moves together in "
                           "every bootstrap resample)",
        "n_volumes_B_v_eq_0": int(n_zero_burden),
        "uniform1_eq_central1": "asserted (pred identical per volume)",
        "drl_trajectory_replay": "selected_indices / visited_indices / "
                                 "n_unique_visited reproduced EXACTLY for all "
                                 "162 traces (hard-asserted per trace)",
        "drl_full_accuracy_matches_frozen": {
            str(s): f"{native[s]['n_correct']}/18" for s in DRL_SEEDS},
        "full_volume_acc": fv_acc,
        "full_volume_acc_matches_saturation_12_18": bool(
            abs(fv_acc - 12 / 18) < 1e-9),
        "central1_acc": c1_acc,
        "central1_acc_matches_saturation_11_18": bool(
            abs(c1_acc - 11 / 18) < 1e-9),
    }
    assert verification["full_volume_acc_matches_saturation_12_18"]
    assert verification["central1_acc_matches_saturation_11_18"]

    # ---- headline: DRL (native + prefix) vs probe_topk / oracle / uniform --
    headline = {"note": "DRL native budget ≈ 3.4–3.9 selected scans; nearest "
                        "budgets K=2 and K=5 shown. ORACLE is "
                        "NEVER-DEPLOYABLE (ground-truth burden ranking).",
                "native_full": {f"seed{s}": {
                    "mean_n_selected": native[s]["mean_n_selected"],
                    **summary[f"drl_R12_seed{s}_full"]["native"]}
                    for s in DRL_SEEDS}}
    for k in (2, 5):
        headline[f"at_K{k}"] = {
            m: summary[m][str(k)]
            for m in ["uniform_k", "central_k", "random_k", "probe_topk",
                      "probe_topk_pamd", "oracle_burden_topk",
                      "drl_R12_seed0_prefix", "drl_R12_seed1_prefix",
                      "drl_R12_seed2_prefix"]}

    OUT.mkdir(parents=True, exist_ok=True)
    df_out = df[["method", "K", "volume_id", "case_key", "disease", "label",
                 "score_p_amd", "pred", "correct", "coverage", "n_selected",
                 "n_visited", "inspection_ratio"]]
    df_out.to_csv(OUT / "budget_curves.csv", index=False)
    doc = {
        "provenance": {
            "script": str(Path(__file__).relative_to(ROOT)),
            "cohort": "data/splits/v2/val.csv, labeled==True (18 volumes; "
                      "test.csv NEVER read — refused by name)",
            "classifier": "checkpoints/v2/classifier.pt",
            "embeddings": "data/embeddings_v2/",
            "drl_traces": f"runs/v2_patient_clean/{R12_CONFIG}/"
                          f"seed{{0,1,2}}/val_traces_ep{DRL_EPISODE}.jsonl",
            "budgets": BUDGETS,
            "seeds": {"random_k": BASELINE_SEED, "bootstrap": BOOTSTRAP_SEED,
                      "n_bootstrap": N_BOOTSTRAP,
                      "n_random_k_draws": N_BASELINE_DRAWS,
                      "drl": "frozen traces (per-restart reset seeds inside)"},
            "conventions": {
                "classification": "frozen probe on mean-pooled selected "
                                  "embeddings (env terminal path)",
                "uniform_k": "round(linspace(0, n-1, K+2)[1:-1]); "
                             "Uniform-1 == Central-1 (asserted)",
                "central_k": "contiguous block centered at N//2 "
                             "(start = N//2 - K//2)",
                "probe_topk": "rank by |p_AMD - p_DME| (max-prob margin; "
                              "stable argsort, ties -> lower index); "
                              "probe_topk_pamd = p_AMD-ranked sensitivity",
                "oracle_burden_topk": "NEVER-DEPLOYABLE — ground-truth "
                                      "burden ranking, evaluation-only "
                                      "upper bound",
                "random_k": "1000 seeded draws, volume->K->draw stream; "
                            "per-volume values are draw expectations",
                "drl_prefix": "first K unique selections in trajectory "
                              "order (replay-verified); capped at actual "
                              "selections; PENALIZES late-selecting "
                              "policies; zero-selection restart = empty set "
                              "= incorrect, coverage 0, score 0.5",
                "auc": "AMD positive (label 0 verified); score = p_AMD",
                "f1": "pos_label = AMD (0)",
                "bootstrap": "case-key-clustered, 10000 draws, seed 44; "
                             "descriptive only",
            },
        },
        "verification": verification,
        "summary": summary,
        "headline": headline,
    }
    with open(OUT / "budget_curves_summary.json", "w",
              encoding="utf-8") as f:
        json.dump(doc, f, indent=1)
    print(f"wrote {OUT / 'budget_curves.csv'} ({len(df_out)} rows)")
    print(f"wrote {OUT / 'budget_curves_summary.json'}")
    make_figures(summary, native)

    # console digest
    print("\n=== headline ===")
    for s in DRL_SEEDS:
        h = headline["native_full"][f"seed{s}"]
        print(f"drl_R12_seed{s}_full  K~{h['mean_n_selected']:.2f}  "
              f"acc {h['accuracy']:.3f}  auc {h['auc_amd_positive']:.3f}  "
              f"cov {h['coverage_mean']:.3f}")
    for k in (2, 5):
        print(f"-- K={k} --")
        for m, e in headline[f"at_K{k}"].items():
            print(f"  {m:<24} acc {e['accuracy']:.3f}  "
                  f"auc {e['auc_amd_positive']:.3f}  "
                  f"cov {e['coverage_mean']:.3f}")
    print("\nALL VERIFICATION CHECKS PASS")


if __name__ == "__main__":
    sys.exit(main())
