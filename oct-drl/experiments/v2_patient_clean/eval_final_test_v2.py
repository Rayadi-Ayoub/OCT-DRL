"""V2 FINAL — ONE-TIME TEST evaluation (CORE evaluator: diagnostics,
baselines, budget curves) on the unsealed V2 TEST cohort.

Authorization: owner-approved one-time unseal, logged in
data/splits/v2/TEST_ACCESS_LOG.md (entry 1, 2026-10-25T14:31:21Z). Protocol:
reports/v2_final_test_protocol.md (FROZEN 2026-10-25). This is a TERMINAL
measurement: nothing computed here feeds back into any model, parameter, or
threshold choice. data/splits/test.csv (V1), results/final_test/ and
results/5d_adaptivity/ are NEVER touched.

Adapted from experiments/v2_patient_clean/eval_baselines_v2.py (validation
budget-curve machinery reused verbatim where split-agnostic) and from the
validation-time harness of experiments/v2_patient_clean/train_rl_v2.py
(masked greedy episodes, deterministic schedule). Cohort: the 21 LABELED
volumes of data/splits/v2/test.csv (13 AMD / 8 DME, asserted). Volume =
statistical unit; seed x volume is never a biological sample.

Integrity gates (ALL verified BEFORE the test file is read; any mismatch
aborts before TEST evaluation, per protocol §3):
  - SHA-256 + size of the three frozen R12 checkpoints vs the pinned table;
  - checkpoint meta (config name, episodes=5000, pinned classifier MD5);
  - MD5 of the frozen probe checkpoints/v2/classifier.pt;
  - refuse-to-overwrite: the one-time output files must not already exist.

TEST trace generation mirrors src/training/validation.py /
train_rl_v2.validate_agent_v2 semantics EXACTLY, on OCTNavigationEnvV2 with
the frozen R12 env kwargs (gamma=0.99, max_steps=64): deterministic schedule
from val_seed=0 + actual TEST depths, 3 restarts/volume, greedy MASKED
policy (amendment 7), terminal probabilities from the episode's actual final
classification (valid STOP -> stored STOP classification; truncation ->
amendment-6 FORCED classification, zero-pool included). Traces are written
to results/v2_final/test_traces/seed{0,1,2}_test_traces.jsonl.

Computed (protocol §5, CORE subset):
  1. Diagnostics per seed + 3-seed mean+-SD: accuracy (volume-level,
     restart-mean terminal probs -> argmax), ROC-AUC (AMD positive,
     score = p_AMD), macro F1, per-class recall (AMD=0 / DME=1), specificity,
     balanced accuracy, confusion matrix, diagnostic_complete, calibration
     (ECE 10-bin equal-width over max-prob + Brier full-vector and
     predicted-class — pooled over 3 x 21 volume predictions, conventions
     identical to results/v2_patient_clean/systems/failure_analysis_v2.json),
     plus Wilson 95% CIs (descriptive only, n=21 power honesty).
  2. Navigation metrics per seed + pooled, frozen definitions of
     results/v2_patient_clean/navigation/navigation_metrics.json
     (InspectionRatio, SelectionRatio, revisits + revisit rate, truncation /
     valid-STOP / invalid-STOP rates, premature-STOP share, stop-step /
     stop-position normalization, duplicate-SELECT share, zero-selection
     episodes, Precision@K / Recall@K, oscillation count, action
     distribution, first-select vs max-burden Spearman). Per-step positions
     reconstructed from start_pos + action_sequence and hard-validated
     against the logged trace fields.
  3. Lesion coverage + selection-matched Random-K bar per seed:
     BASELINE_SEED=42, N_BASELINE_DRAWS=1000, ONE rng stream per seed
     consumed in volume_idx -> restart -> draw order; per restart the A2
     draw (K = actual n_selected) is followed by the A3 draw
     (M = n_unique_visited), consumed and discarded — the frozen
     src/training/baselines.py / screening_gates.py stream discipline.
  4. Budget curves on TEST at K in {1,2,5,10,20,40}: full_volume, random_k
     (1000 seeded draws, volume -> K -> draw order), uniform_k (Uniform-1 ==
     Central-1 asserted), central_k, probe_topk (margin |p_AMD - p_DME|),
     probe_topk_pamd, ORACLE_burden_topk (*** NEVER-DEPLOYABLE — ground-truth
     burden ranking, evaluation-only upper bound ***), attention_mil top-K
     per seed (SEE NULL FLAG BELOW), DRL R12 seed{0,1,2} full (native
     operating point) and prefix-at-K (replay-verified against the TEST
     traces; zero-selection restart = empty set = incorrect, coverage 0,
     score 0.5 placeholder — same documented convention as validation).
  5. Uncertainty: case-key-clustered bootstrap 95% percentile CIs, 10000
     draws, BOOTSTRAP_SEED=44, resampling unit = case key (eye), for
     accuracy / AUC / coverage at every K and each method's native operating
     point. DESCRIPTIVE ONLY — no pass/fail gate, no significance threshold.

ATTENTION-MIL NULL FLAG (protocol-honest): the frozen MIL training script
experiments/v2_patient_clean/attention_mil_v2.py NEVER persisted model
weights (verified: no torch.save anywhere in the script; only
attention_mil_budget.csv + attention_mil_summary.json exist under
results/v2_patient_clean/baselines/). Reload-by-retraining is FORBIDDEN by
the assignment/protocol (fixed 200-epoch budget was trained on V2-train
only; re-running it now would be a post-unseal action). All attention_mil
TEST metrics are therefore NULL with this documented reason.

Outputs (NEW files only, under results/v2_final/):
  test_traces/seed{0,1,2}_test_traces.jsonl
  test_diagnostics.json
  test_budget_curves.csv
  test_budget_curves_summary.json
  figures/{accuracy,auc,coverage}_vs_k.png   (dark_background, 150 dpi)

Seeds: schedule val_seed=0 (validation-frozen); random_k draws 42; matched
Random-K coverage 42; bootstrap 44; DRL traces are generated deterministically
(per-restart reset seeds derive from val_seed=0 + TEST depths only).
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from scipy.stats import rankdata, spearmanr
from sklearn.metrics import confusion_matrix, f1_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import train_rl_v2 as t2  # noqa: E402  (masked agent, schedule, trace runner)
from src.env.oct_navigation_env_v2 import OCTNavigationEnvV2  # noqa: E402
import eval_baselines_v2 as eb  # noqa: E402  (validation-curve machinery)

# ---------------------------------------------------------------- constants
V2_CLASSIFIER_MD5 = "9fd5392341f14204cb4a7b10e7047af9"
R12_CONFIG = "R12_lesion5_ptrunc2_gamma099"
DRL_SEEDS = [0, 1, 2]
VAL_SEED = 0               # validation-frozen schedule seed (run_config.json)
RESTARTS = 3
BUDGETS = [1, 2, 5, 10, 20, 40]
BASELINE_SEED = 42         # random_k draws + matched Random-K coverage bar
N_BASELINE_DRAWS = 1000
BOOTSTRAP_SEED = 44
N_BOOTSTRAP = 10000
MAX_STEPS = 64
EMPTY_PREFIX_SCORE = 0.5   # documented placeholder p_AMD for empty restarts
N_CALIBRATION_BINS = 10

# Protocol §3 pinned table (path suffix -> (size bytes, sha256)).
PINNED_CHECKPOINTS = {
    0: (5_376_675,
        "38af8d8affa390d5883dd8a9d70ee2fc2f7dbd4078320219f65d2447f1d7d10d"),
    1: (5_376_675,
        "c6253eb3a7c6f51115c241ccfb7789107bbfdb3eef6ded095c66a2608328d85e"),
    2: (5_376_675,
        "e49c187b5c4aa60113f45ab212e3079559c10872aa8c368723263483c53b1a56"),
}

R12_ENV_KWARGS = {"w_clinical": 1.0, "w_lesion": 5.0, "beta": 0.05,
                  "step_cost": 0.01, "revisit_pen": 0.05, "w_term_q": 1.0,
                  "kappa": 0.03, "trunc_pen": 2.0, "invalid_pen": 0.05}

TEST_CSV = ROOT / "data" / "splits" / "v2" / "test.csv"
EMB_DIR = ROOT / "data" / "embeddings_v2"
CLASSIFIER_PATH = ROOT / "checkpoints" / "v2" / "classifier.pt"
RUN_DIR = ROOT / "runs" / "v2_patient_clean" / R12_CONFIG

OUT = ROOT / "results" / "v2_final"
TRACE_DIR = OUT / "test_traces"
FIG_DIR = OUT / "figures"
ONE_TIME_OUTPUTS = [OUT / "test_diagnostics.json",
                    OUT / "test_budget_curves.csv",
                    OUT / "test_budget_curves_summary.json",
                    *(TRACE_DIR / f"seed{s}_test_traces.jsonl"
                      for s in DRL_SEEDS)]

ATTENTION_MIL_NULL_REASON = (
    "Frozen attention-MIL weights were NEVER persisted: "
    "experiments/v2_patient_clean/attention_mil_v2.py contains no torch.save "
    "call and results/v2_patient_clean/baselines/ holds only "
    "attention_mil_budget.csv + attention_mil_summary.json (verified at "
    "unseal). Reload-by-retraining is forbidden after unseal (terminal "
    "measurement; the 200-epoch budget was trained on V2-train only and "
    "re-running it now would be a post-unseal action). All attention_mil "
    "TEST metrics are null — no substitute is invented.")


# ------------------------------------------------------------- integrity
def verify_integrity() -> dict:
    """All pre-TEST identity checks. Any mismatch: SystemExit BEFORE the
    test split is read (protocol §3: STOP BEFORE TEST EVALUATION)."""
    for p in ONE_TIME_OUTPUTS:
        if p.exists():
            raise SystemExit(
                f"REFUSED: one-time output already exists: {p}. The TEST "
                "evaluation runs exactly once; remove nothing, re-run nothing.")
    rec = {"checkpoints": {}, "probe_md5": None}
    for s in DRL_SEEDS:
        p = RUN_DIR / f"seed{s}" / "checkpoints" / "agent_final.pt"
        if not p.is_file():
            raise SystemExit(f"STOP: frozen checkpoint missing: {p}")
        blob = p.read_bytes()
        size_ok = len(blob) == PINNED_CHECKPOINTS[s][0]
        sha = hashlib.sha256(blob).hexdigest()
        sha_ok = sha == PINNED_CHECKPOINTS[s][1]
        rec["checkpoints"][f"seed{s}"] = {
            "path": str(p.relative_to(ROOT)), "size_bytes": len(blob),
            "sha256": sha, "size_matches_pin": size_ok,
            "sha256_matches_pin": sha_ok}
        if not (size_ok and sha_ok):
            raise SystemExit(
                f"STOP BEFORE TEST EVALUATION: checkpoint {p} fails the "
                f"pinned identity check (size_ok={size_ok}, sha_ok={sha_ok}).")
    md5 = hashlib.md5(CLASSIFIER_PATH.read_bytes()).hexdigest()
    rec["probe_md5"] = md5
    rec["probe_md5_matches_pin"] = (md5 == V2_CLASSIFIER_MD5)
    if md5 != V2_CLASSIFIER_MD5:
        raise SystemExit(
            f"STOP BEFORE TEST EVALUATION: probe MD5 {md5} != pinned "
            f"{V2_CLASSIFIER_MD5}.")
    rec["test_csv_sha256"] = hashlib.sha256(TEST_CSV.read_bytes()).hexdigest()
    return rec


# ------------------------------------------------------------------ cohort
def build_test_cohort() -> pd.DataFrame:
    """THE one-time read of data/splits/v2/test.csv: 21 labeled volumes,
    13 AMD / 8 DME; label encoding AMD == 0 asserted per volume."""
    df = pd.read_csv(TEST_CSV)
    df = df[df.labeled].reset_index(drop=True)
    assert len(df) == 21, f"expected 21 labeled test volumes, got {len(df)}"
    n_amd = int((df.label == 0).sum())
    n_dme = int((df.label == 1).sum())
    assert (n_amd, n_dme) == (13, 8), \
        f"expected 13 AMD / 8 DME, got {n_amd}/{n_dme}"
    for _, r in df.iterrows():
        assert (r.disease == "AMD") == (int(r.label) == 0), \
            f"{r['name']}: label encoding mismatch (AMD must be 0)"
        assert (EMB_DIR / f"{r['name']}.emb.pt").exists(), r["name"]
    df = df.rename(columns={"name": "volume_id"})
    df["case_key"] = df["case_id"]  # bootstrap unit (fellow eyes together)
    df["env_idx"] = range(len(df))  # env.df order == CSV labeled order
    return df[["volume_id", "disease", "label", "case_key", "eye_id",
               "env_idx"]].sort_values("volume_id").reset_index(drop=True)


def load_embeddings(cohort: pd.DataFrame) -> dict:
    return eb.load_embeddings(cohort)  # asserts emb/burden/label consistency


# ------------------------------------------------------------- test traces
def run_test_traces(cls, cohort: pd.DataFrame) -> dict:
    """Greedy masked episodes of the three frozen R12 agents on the TEST
    cohort — train_rl_v2.validate_agent_v2 mechanics (schedule from
    val_seed=0 + TEST depths, 3 restarts/volume, masked greedy, terminal
    probs from the episode's actual final classification)."""
    traces = {}
    for s in DRL_SEEDS:
        ckpt = RUN_DIR / f"seed{s}" / "checkpoints" / "agent_final.pt"
        agent = t2.MaskedDQNAgent(1042, device="cpu", gamma=0.99, double=True,
                                  dueling=True, seed=s, **t2.DQN_HYPERPARAMS)
        meta = agent.load(ckpt)
        if meta.get("config_name") != R12_CONFIG:
            raise SystemExit(f"{ckpt}: unexpected config "
                             f"{meta.get('config_name')}")
        if meta.get("classifier_md5") != V2_CLASSIFIER_MD5:
            raise SystemExit(f"{ckpt}: classifier MD5 mismatch in meta")
        if int(meta.get("episodes", -1)) != 5000:
            raise SystemExit(f"{ckpt}: expected 5000 episodes")
        agent.q.eval()
        for p in agent.q.parameters():
            p.requires_grad_(False)

        env = OCTNavigationEnvV2(EMB_DIR, TEST_CSV, classifier=cls,
                                 random_start=True, device="cpu",
                                 max_steps=MAX_STEPS, gamma=0.99,
                                 **R12_ENV_KWARGS)
        assert len(env.df) == 21
        depths = [int(env._load(i)[0].shape[0]) for i in range(len(env.df))]
        schedule = t2.build_val_schedule(depths, val_seed=VAL_SEED,
                                         restarts=RESTARTS)
        assert len(schedule) == 21 * RESTARTS
        with torch.no_grad():
            rows = [t2._run_restart_v2(env, agent, entry)
                    for entry in schedule]
        rows = sorted(rows, key=lambda t: (t["volume_idx"], t["restart_id"]))
        # sanity: exactly the 21 labeled test volumes x 3 restarts
        by_vol = {}
        for t in rows:
            by_vol.setdefault(t["volume_id"], []).append(t)
        assert len(by_vol) == 21 and all(len(v) == 3 for v in by_vol.values())
        env_names = [env.df.iloc[i]["name"] for i in range(len(env.df))]
        assert set(by_vol) == set(env_names) == set(cohort.volume_id)
        for t in rows:
            r = cohort[cohort.volume_id == t["volume_id"]].iloc[0]
            assert int(t["true_label"]) == int(r.label)
            assert t["terminal_probs"] is not None  # forced cls at truncation
        traces[s] = rows
        out_path = TRACE_DIR / f"seed{s}_test_traces.jsonl"
        with open(out_path, "w", encoding="utf-8") as f:
            for t in rows:
                f.write(json.dumps(t, default=t2._jsonable) + "\n")
        print(f"wrote {out_path} ({len(rows)} traces)")
    return traces


# --------------------------------------------------------------- diagnostics
def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> list[float]:
    p = k / n
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return [float(center - half), float(center + half)]


def volume_predictions(traces: list[dict]) -> list[dict]:
    """validation.py semantics: restart terminal_probs -> mean -> argmax;
    one prediction per volume (truncated restarts contribute their forced
    classification, so all 21 volumes are evaluable)."""
    by_vol: dict[str, list[dict]] = {}
    for t in traces:
        by_vol.setdefault(t["volume_id"], []).append(t)
    vols = []
    for vid in sorted(by_vol):
        vt = sorted(by_vol[vid], key=lambda t: t["restart_id"])
        valid = [t for t in vt if t["terminal_probs"] is not None]
        mp = [float(np.mean([t["terminal_probs"][c] for t in valid]))
              for c in (0, 1)] if valid else None
        vols.append({"volume_id": vid, "disease": vt[0]["disease"],
                     "true_label": int(vt[0]["true_label"]),
                     "n_restarts": len(vt),
                     "n_valid_diagnostic_restarts": len(valid),
                     "mean_terminal_probs": mp,
                     "volume_pred": int(np.argmax(mp)) if mp else None,
                     "confidence": max(mp) if mp else None})
    return vols


def seed_diagnostics(vols: list[dict], cohort: pd.DataFrame) -> dict:
    keys = (cohort.set_index("volume_id")
            .loc[[v["volume_id"] for v in vols], "case_key"].to_numpy())
    y = np.array([v["true_label"] for v in vols])
    pred = np.array([v["volume_pred"] for v in vols])
    p_amd = np.array([v["mean_terminal_probs"][0] for v in vols])
    correct = (pred == y).astype(float)
    y_amd = (y == 0).astype(int)
    cm = confusion_matrix(y, pred, labels=[0, 1])
    n_correct = int(correct.sum())
    amd_recall = float(correct[y == 0].mean())
    dme_recall = float(correct[y == 1].mean())
    ece_brier = calibration_block(vols)
    return {
        "n_volumes": int(len(vols)),
        "diagnostic_complete": bool(len(vols) == 21 and all(
            v["volume_pred"] is not None for v in vols)),
        "n_correct": n_correct,
        "accuracy": float(correct.mean()),
        "accuracy_wilson_ci95": wilson_ci(n_correct, len(vols)),
        "accuracy_cluster_boot_ci95": eb.clustered_boot_ci(correct, keys),
        "auc_amd_positive": float(roc_auc_score(y_amd, p_amd)),
        "f1_macro": float(f1_score(y, pred, average="macro",
                                   zero_division=0)),
        "f1_amd_positive": float(f1_score(y, pred, pos_label=0,
                                          zero_division=0)),
        "amd_recall_sensitivity": amd_recall,
        "dme_recall": dme_recall,
        "specificity": dme_recall,  # AMD positive convention: specificity
                                    # over the DME (negative) class
        "balanced_accuracy": float((amd_recall + dme_recall) / 2),
        "confusion_matrix_labels_0amd_1dme": cm.tolist(),
        "pred_amd_count": int((pred == 0).sum()),
        "pred_dme_count": int((pred == 1).sum()),
        "calibration": ece_brier,
        "per_volume": vols,
    }


def calibration_block(vols: list[dict]) -> dict:
    """ECE (10 equal-width bins over max-prob; empty bins excluded) + Brier
    (full-vector and predicted-class) — conventions identical to
    results/v2_patient_clean/systems/failure_analysis_v2.json."""
    preds = [v for v in vols if v["volume_pred"] is not None]
    edges = np.linspace(0.0, 1.0, N_CALIBRATION_BINS + 1)
    bins, ece, n = [], 0.0, len(preds)
    for i in range(N_CALIBRATION_BINS):
        lo, hi = float(edges[i]), float(edges[i + 1])
        if i < N_CALIBRATION_BINS - 1:
            members = [p for p in preds if lo <= p["confidence"] < hi]
        else:  # rightmost bin is closed to include confidence == 1.0
            members = [p for p in preds if lo <= p["confidence"] <= hi]
        if members:
            mean_conf = float(np.mean([p["confidence"] for p in members]))
            acc = float(np.mean([p["volume_pred"] == p["true_label"]
                                 for p in members]))
            ece += (len(members) / n) * abs(acc - mean_conf)
        else:
            mean_conf = acc = None
        bins.append({"bin_index": i, "lo": lo, "hi": hi,
                     "count": len(members), "mean_confidence": mean_conf,
                     "empirical_accuracy": acc})
    brier_full = float(np.mean([
        sum((p["mean_terminal_probs"][c]
             - (1.0 if c == p["true_label"] else 0.0)) ** 2 for c in (0, 1))
        for p in preds])) if preds else None
    brier_pred = float(np.mean([
        (p["confidence"]
         - (1.0 if p["volume_pred"] == p["true_label"] else 0.0)) ** 2
        for p in preds])) if preds else None
    return {"binning": "10 equal-width bins over max-prob in [0, 1]; empty "
                       "bins are null and excluded from ECE",
            "bins": bins, "ece": float(ece) if preds else None,
            "brier_score_full_vector": brier_full,
            "brier_score_predicted_class": brier_pred,
            "brier_definition": "full vector: mean sum_c (p_c - y_c)^2 over "
                                "the two classes (range [0, 2]); predicted "
                                "class: mean (max_prob - correct)^2",
            "n_predictions": n}


# ------------------------------------------------------------ navigation
MOVE_DELTAS = (-32, -8, -1, +1, +8, +32)
ACTION_NAMES = ("-32", "-8", "-1", "+1", "+8", "+32", "SELECT", "STOP")


def _reconstruct_positions(t: dict) -> list[int]:
    pos, n = int(t["start_pos"]), int(t["volume_depth"])
    positions = [pos]
    for a in t["action_sequence"]:
        a = int(a)
        if a < 6:
            pos = int(np.clip(pos + MOVE_DELTAS[a], 0, n - 1))
        positions.append(pos)
    return positions


def _validate_reconstruction(t: dict, positions: list[int]) -> None:
    vid = f"{t['volume_id']} r{t['restart_id']}"
    successful_moves = [positions[0]]
    for i in range(1, len(positions)):
        if int(t["action_sequence"][i - 1]) < 6 \
                and positions[i] != positions[i - 1]:
            successful_moves.append(positions[i])
    assert successful_moves == [int(i) for i in t["visited_indices"]], \
        f"RECONSTRUCTION MISMATCH (visited_indices) on {vid}"
    assert len(set(positions)) == int(t["n_unique_visited"]), \
        f"RECONSTRUCTION MISMATCH (n_unique_visited) on {vid}"
    sel = [int(i) for i in t["selected_indices"]]
    assert sorted(set(sel)) == sorted(sel) and set(sel) <= set(positions), \
        f"RECONSTRUCTION MISMATCH (selected_indices) on {vid}"
    expected_len = int(t["n_steps"]) + (1 if t["terminated"] else 0)
    assert len(t["action_sequence"]) == expected_len, \
        f"RECONSTRUCTION MISMATCH (n_steps) on {vid}"
    if t["terminated"]:
        assert int(t["action_sequence"][-1]) == 7, \
            f"RECONSTRUCTION MISMATCH (final STOP) on {vid}"


def _oscillations(positions: list[int]) -> int:
    p = positions
    return sum(1 for i in range(len(p) - 2)
               if p[i] == p[i + 2] and p[i] != p[i + 1])


def _summary(vals: list[float]) -> dict:
    a = np.asarray(vals, dtype=float)
    return {"mean": float(a.mean()), "std": float(a.std(ddof=0)),
            "median": float(np.median(a)), "min": float(a.min()),
            "max": float(a.max())}


def navigation_block(traces: list[dict], embs: dict) -> dict:
    """Frozen definitions of navigation_metrics.json, recomputed on TEST
    traces (deterministic; reconstruction hard-validated per trace)."""
    episodes = []
    for t in traces:
        positions = _reconstruct_positions(t)
        _validate_reconstruction(t, positions)
        burden = embs[t["volume_id"]]["burden"]
        n, k = int(t["volume_depth"]), int(t["n_selected"])
        sel = [int(i) for i in t["selected_indices"]]
        b_pos = burden > 0
        n_burden_pos = int(b_pos.sum())
        sel_pos = sum(1 for s_ in sel if burden[s_] > 0)
        b_total = float(burden.sum())
        mass_cov = min(1.0, float(burden[sel].sum()) / b_total) \
            if b_total > 0 and sel else 0.0
        logged_cov = t.get("lesion_coverage")
        if logged_cov is not None:
            assert abs(mass_cov - float(logged_cov)) <= 1e-6, \
                f"COVERAGE MISMATCH on {t['volume_id']} r{t['restart_id']}"
        stopped = t["termination_type"] == "stop"
        episodes.append({
            "termination_type": t["termination_type"],
            "terminated": bool(t["terminated"]),
            "truncated": bool(t["truncated"]),
            "unique_visited": int(t["n_unique_visited"]),
            "inspection_ratio": int(t["n_unique_visited"]) / n,
            "selected": k, "selection_ratio": k / n,
            "revisits": int(t["n_revisits"]),
            "revisit_rate": int(t["n_revisits"]) / int(t["n_steps"]),
            "episode_length": int(t["n_steps"]),
            "stop_step_norm": (int(t["stop_step"]) / MAX_STEPS)
            if stopped else None,
            "stop_pos_norm": (positions[-1] / (n - 1)) if stopped else None,
            "invalid_stop_count": int(t["invalid_stop_count"]),
            "invalid_stop_rate": int(t["invalid_stop_count"])
            / int(t["n_steps"]),
            "lesion_coverage": mass_cov if b_total > 0 else None,
            "precision_at_k": (sel_pos / k) if k > 0 else None,
            "recall_at_k": (sel_pos / n_burden_pos)
            if n_burden_pos > 0 else None,
            "n_k0": k == 0,
            "premature_stop": bool(stopped and k < 2),
            "first_select_position": t["first_select_position"],
            "max_burden_position": int(np.argmax(burden)),
            "oscillations": _oscillations(positions),
            "mask_blocked": int(t.get("n_mask_blocked_steps", 0)),
            "correct": bool(int(t["terminal_pred"]) == int(t["true_label"])),
        })
    actions = np.zeros(8, dtype=np.int64)
    total_steps = 0
    for t in traces:
        for a in t["action_sequence"]:
            actions[int(a)] += 1
        total_steps += int(t["n_steps"])
    n_ep = len(episodes)
    stopped = [e for e in episodes if e["termination_type"] == "stop"]
    first_sel = [e for e in episodes
                 if e["first_select_position"] is not None]

    def col(name):
        return [e[name] for e in episodes if e[name] is not None]

    agg = {
        "n_episodes": n_ep,
        "n_stopped": len(stopped),
        "stop_rate": len(stopped) / n_ep,
        "truncation_rate": sum(e["truncated"] for e in episodes) / n_ep,
        "unique_visited": _summary(col("unique_visited")),
        "inspection_ratio": _summary(col("inspection_ratio")),
        "selected": _summary(col("selected")),
        "selection_ratio": _summary(col("selection_ratio")),
        "k0_episodes": int(sum(e["n_k0"] for e in episodes)),
        "select_actions_total": int(actions[6]),
        "duplicate_select_total": int(actions[6])
        - sum(e["selected"] for e in episodes),
        "duplicate_select_share_of_select_actions": float(
            (int(actions[6]) - sum(e["selected"] for e in episodes))
            / actions[6]) if actions[6] else None,
        "revisits_total": int(sum(e["revisits"] for e in episodes)),
        "revisits": _summary(col("revisits")),
        "revisit_rate": _summary(col("revisit_rate")),
        "episode_length": _summary(col("episode_length")),
        "stop_step_norm": _summary(col("stop_step_norm")) if stopped else None,
        "stop_pos_norm": _summary(col("stop_pos_norm")) if stopped else None,
        "invalid_stop_total": int(sum(e["invalid_stop_count"]
                                      for e in episodes)),
        "invalid_stop_rate": _summary(col("invalid_stop_rate")),
        "lesion_coverage": _summary(col("lesion_coverage")),
        "precision_at_k": _summary(col("precision_at_k")),
        "precision_at_k_n_defined": len(col("precision_at_k")),
        "recall_at_k": _summary(col("recall_at_k")),
        "recall_at_k_n_defined": len(col("recall_at_k")),
        "premature_stop_count": int(sum(e["premature_stop"]
                                        for e in episodes)),
        "premature_stop_share_of_stops": (
            sum(e["premature_stop"] for e in stopped) / len(stopped))
        if stopped else None,
        "premature_stop_share_of_episodes":
            sum(e["premature_stop"] for e in episodes) / n_ep,
        "accuracy_restarts": float(np.mean([e["correct"]
                                            for e in episodes])),
        "oscillation_episodes": int(sum(e["oscillations"] > 0
                                        for e in episodes)),
        "oscillations_total": int(sum(e["oscillations"] for e in episodes)),
        "action_distribution": {ACTION_NAMES[i]: {
            "count": int(actions[i]),
            "share": float(actions[i] / actions.sum())} for i in range(8)},
        "mask_blocked_total": int(sum(e["mask_blocked"] for e in episodes)),
        "total_budget_steps": int(total_steps),
    }
    if len(first_sel) >= 3:
        rho, p = spearmanr([e["first_select_position"] for e in first_sel],
                           [e["max_burden_position"] for e in first_sel])
        agg["first_select_vs_max_burden_spearman"] = {
            "rho": float(rho), "p_value": float(p), "n": len(first_sel)}
    else:
        agg["first_select_vs_max_burden_spearman"] = None
    return agg


# --------------------------------------------- coverage + matched Random-K
def coverage_matched_random_k(traces: list[dict], embs: dict) -> dict:
    """Per-seed coverage + selection-matched Random-K bar.

    ONE np.random.default_rng(42) stream per seed, consumed in volume_idx ->
    restart -> draw order; per restart the A2 draw (K = actual n_selected) is
    followed by the A3 draw (M = n_unique_visited), consumed and discarded —
    the frozen baselines.py / screening_gates.py stream discipline, unchanged.
    """
    rng = np.random.default_rng(BASELINE_SEED)
    by_volume: dict[int, list[dict]] = {}
    for t in traces:
        by_volume.setdefault(int(t["volume_idx"]), []).append(t)
    volumes = []
    for volume_idx in sorted(by_volume):
        restarts = sorted(by_volume[volume_idx],
                          key=lambda t: t["restart_id"])
        rk_restart_means, covs = [], []
        for t in restarts:
            n, k, m = (int(t["volume_depth"]), int(t["n_selected"]),
                       int(t["n_unique_visited"]))
            burden = embs[t["volume_id"]]["burden"]
            b_total = float(burden.sum())
            cov_draws = []
            for _ in range(N_BASELINE_DRAWS):
                sel = rng.choice(n, size=k, replace=False)   # A2
                rng.choice(n, size=m, replace=False)         # A3 (stream only)
                if b_total > 0:
                    cov_draws.append(
                        min(1.0, float(burden[sel].sum()) / b_total))
            rk_restart_means.append(
                float(np.mean(cov_draws)) if cov_draws else None)
            sel_idx = [int(i) for i in t["selected_indices"]]
            covs.append(min(1.0, float(burden[sel_idx].sum()) / b_total)
                        if sel_idx else 0.0)
        volumes.append({
            "volume_id": restarts[0]["volume_id"],
            "coverage_mean": float(np.mean(covs)),
            "random_k_coverage_mean": float(np.mean(
                [r for r in rk_restart_means if r is not None]))})
    cov_mean = float(np.mean([v["coverage_mean"] for v in volumes]))
    bar = float(np.mean([v["random_k_coverage_mean"] for v in volumes]))
    return {"coverage_mean": cov_mean, "random_k_coverage_bar": bar,
            "coverage_advantage": cov_mean - bar,
            "n_volumes": len(volumes), "per_volume": volumes,
            "baseline_seed": BASELINE_SEED,
            "n_baseline_draws": N_BASELINE_DRAWS}


# ------------------------------------------------------------------- DRL
def eval_drl_test(cls, cohort, embs, traces) -> tuple[list[dict], dict]:
    """eval_baselines_v2.eval_drl adapted to TEST: identical full/prefix
    conventions and hard-asserted trajectory replay, minus the frozen
    validation-accuracy assert (no TEST expectation exists — terminal
    measurement)."""
    rows, native = [], {}
    for s in DRL_SEEDS:
        by_vol: dict[str, list[dict]] = {}
        for t in traces[s]:
            by_vol.setdefault(t["volume_id"], []).append(t)
        n_correct_full = 0
        for _, v in cohort.iterrows():
            e = embs[v.volume_id]
            rs = sorted(by_vol[v.volume_id], key=lambda t: t["restart_id"])
            assert len(rs) == 3
            p_amd_full = [float(t["terminal_probs"][0]) for t in rs]
            cov_full, nsel_full, nvis_full, ir_full = [], [], [], []
            prefix = {k: {"p": [], "ok": [], "cov": [], "nsel": [],
                          "nvis": [], "ir": []} for k in BUDGETS}
            for t in rs:
                rec = eb.replay_trace(t)  # hard-asserts vs trace fields
                sel, sel_step = rec["selected"], rec["select_step"]
                cov_full.append(eb.coverage_of(e["burden"], e["b_total"], sel))
                nsel_full.append(len(sel))
                nvis_full.append(int(t["n_unique_visited"]))
                ir_full.append(int(t["n_unique_visited"]) / e["n"])
                for k in BUDGETS:
                    k_eff = min(k, len(sel))
                    pre = sel[:k_eff]
                    probs = eb.pooled_probs(cls, e["emb"], pre)
                    if probs is None:  # zero-selection restart: empty set
                        p, ok = EMPTY_PREFIX_SCORE, 0.0
                        nvis = int(t["n_unique_visited"])
                    else:
                        p = float(probs[0])
                        ok = float(int(probs.argmax()) == int(t["true_label"]))
                        step = sel_step[k_eff - 1]
                        nvis = (rec["uniq_after_step"][step - 1]
                                if k_eff < len(sel)
                                else int(t["n_unique_visited"]))
                    d = prefix[k]
                    d["p"].append(p)
                    d["ok"].append(ok)
                    d["cov"].append(eb.coverage_of(e["burden"], e["b_total"],
                                                   pre))
                    d["nsel"].append(float(k_eff))
                    d["nvis"].append(float(nvis))
                    d["ir"].append(nvis / e["n"])
            mean_p = float(np.mean(p_amd_full))
            pred_full = 0 if mean_p >= 0.5 else 1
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
        native[s] = {"mean_n_selected": float(np.mean(
            [r["n_selected"] for r in rows
             if r["method"] == f"drl_R12_seed{s}_full"])),
            "n_correct": n_correct_full}
    return rows, native


# --------------------------------------------------------------- bootstrap
def _auc_rank(y: np.ndarray, s: np.ndarray) -> float | None:
    """Mann-Whitney AUC with midranks (== sklearn roc_auc_score on binary y;
    equality asserted against sklearn on every point estimate)."""
    n_pos = int((y == 1).sum())
    n_neg = int((y == 0).sum())
    if n_pos == 0 or n_neg == 0:
        return None
    r = rankdata(s)
    return float((r[y == 1].sum() - n_pos * (n_pos + 1) / 2)
                 / (n_pos * n_neg))


def clustered_boot_auc(scores: np.ndarray, y_amd: np.ndarray,
                       case_keys: np.ndarray,
                       n_boot=N_BOOTSTRAP, seed=BOOTSTRAP_SEED) -> dict:
    """Case-key-clustered percentile 95% CI of AUC (resampling unit = case
    key; fellow eyes move together). Draws with a single class are undefined
    and skipped (counted). Fresh default_rng(44) per call."""
    keys = sorted(set(case_keys))
    per_key = {kk: (y_amd[case_keys == kk], scores[case_keys == kk])
               for kk in keys}
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(keys), size=(n_boot, len(keys)))
    stats, n_undef = [], 0
    key_list = keys
    for row in draws:
        ys = np.concatenate([per_key[key_list[i]][0] for i in row])
        ss = np.concatenate([per_key[key_list[i]][1] for i in row])
        v = _auc_rank(ys, ss)
        if v is None:
            n_undef += 1
        else:
            stats.append(v)
    stats = np.asarray(stats)
    return {"ci95": [float(np.percentile(stats, 2.5)),
                     float(np.percentile(stats, 97.5))],
            "n_draws_defined": int(len(stats)),
            "n_draws_undefined_single_class": int(n_undef)}


# -------------------------------------------------------------- aggregation
def aggregate(rows: list[dict], cohort: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """eval_baselines_v2.aggregate extended with clustered AUC CIs (same
    seeds/discipline). Volume = unit; AMD positive (score = p_AMD)."""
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
        auc_point = float(roc_auc_score(y_amd, score))
        assert abs(auc_point - _auc_rank(y_amd, score)) < 1e-12
        entry = {
            "n_volumes": int(len(g)),
            "accuracy": float(g["correct"].mean()),
            "accuracy_ci95": eb.clustered_boot_ci(g["correct"].to_numpy(),
                                                  keys),
            "auc_amd_positive": auc_point,
            "auc_ci95": clustered_boot_auc(score, y_amd, keys),
            "f1_amd_positive": float(f1_score(y, pred, pos_label=0,
                                              zero_division=0)),
            "amd_recall": float(g.loc[g.label == 0, "correct"].mean()),
            "dme_recall": float(g.loc[g.label == 1, "correct"].mean()),
            "coverage_mean": float(cov.mean()) if len(cov) else None,
            "coverage_ci95": eb.clustered_boot_ci(cov, cov_keys)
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
LINE_STYLE = eb.LINE_STYLE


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
                       label=f"{m} @ native K~{native[s]['mean_n_selected']:.1f}")
        ax.set_xscale("log", base=2)
        ax.set_xticks(BUDGETS)
        ax.set_xticklabels([str(k) for k in BUDGETS])
        ax.set_xlabel("budget K (selected B-scans)")
        ax.set_ylabel(ylabel)
        ax.set_title(f"V2 TEST (n=21, one-time unseal): {ylabel} vs "
                     "selection budget\n(attention_mil absent — frozen "
                     "weights never persisted, metrics null)")
        ax.grid(alpha=0.25)
        ax.legend(fontsize=7, loc="center left", bbox_to_anchor=(1.01, 0.5))
        fig.tight_layout()
        fig.savefig(FIG_DIR / fname)
        plt.close(fig)
        print(f"wrote {FIG_DIR / fname}")


# -------------------------------------------------------------------- main
def main() -> None:
    integrity = verify_integrity()  # ALL pins BEFORE the test read
    print("integrity gates pass: 3x checkpoint SHA-256+size, probe MD5, "
          "no pre-existing outputs")

    cls, _ = t2.load_frozen_classifier(CLASSIFIER_PATH, "cpu")
    cohort = build_test_cohort()     # THE one-time test.csv read
    embs = load_embeddings(cohort)
    for vid, e in embs.items():
        e["_volume_id"] = vid
    n_zero_burden = sum(1 for e in embs.values() if e["b_total"] <= 0)
    print(f"cohort: {len(cohort)} labeled TEST volumes "
          f"({int((cohort.label == 0).sum())} AMD / "
          f"{int((cohort.label == 1).sum())} DME); "
          f"B_v==0: {n_zero_burden} (coverage undefined there)")

    TRACE_DIR.mkdir(parents=True, exist_ok=True)
    traces = run_test_traces(cls, cohort)

    # ---------------- diagnostics (per seed + 3-seed summary) ------------
    per_seed_diag = {}
    for s in DRL_SEEDS:
        vols = volume_predictions(traces[s])
        per_seed_diag[f"seed{s}"] = seed_diagnostics(vols, cohort)
    pooled_vols = [v for s in DRL_SEEDS
                   for v in volume_predictions(traces[s])]
    cal_pooled = calibration_block(pooled_vols)
    diag_keys = ["accuracy", "auc_amd_positive", "f1_macro",
                 "f1_amd_positive", "amd_recall_sensitivity", "dme_recall",
                 "balanced_accuracy", "n_correct"]
    seed_summary = {}
    for key in diag_keys:
        vals = [per_seed_diag[f"seed{s}"][key] for s in DRL_SEEDS]
        seed_summary[key] = {"mean": float(np.mean(vals)),
                             "sd": float(np.std(vals, ddof=1)),
                             "per_seed": {f"seed{s}": per_seed_diag[
                                 f"seed{s}"][key] for s in DRL_SEEDS}}

    # ---------------- navigation (per seed + pooled) ----------------------
    nav = {f"seed{s}": navigation_block(traces[s], embs) for s in DRL_SEEDS}
    nav_pooled = navigation_block(
        [t for s in DRL_SEEDS for t in traces[s]], embs)

    # ---------------- coverage + matched Random-K -------------------------
    cov_seed = {f"seed{s}": coverage_matched_random_k(traces[s], embs)
                for s in DRL_SEEDS}
    cov_summary = {
        "per_seed": {k: {kk: vv for kk, vv in v.items()
                         if kk != "per_volume"}
                     for k, v in cov_seed.items()},
        "coverage_mean_3seed_mean": float(np.mean(
            [cov_seed[f"seed{s}"]["coverage_mean"] for s in DRL_SEEDS])),
        "coverage_mean_3seed_sd": float(np.std(
            [cov_seed[f"seed{s}"]["coverage_mean"] for s in DRL_SEEDS],
            ddof=1)),
        "random_k_bar_3seed_mean": float(np.mean(
            [cov_seed[f"seed{s}"]["random_k_coverage_bar"]
             for s in DRL_SEEDS])),
        "advantage_3seed_mean": float(np.mean(
            [cov_seed[f"seed{s}"]["coverage_advantage"] for s in DRL_SEEDS])),
        "advantage_3seed_sd": float(np.std(
            [cov_seed[f"seed{s}"]["coverage_advantage"] for s in DRL_SEEDS],
            ddof=1)),
    }

    # ---------------- budget curves on TEST --------------------------------
    slice_probs = {v.volume_id: eb.predict_slices(cls, embs[v.volume_id]["emb"])
                   for _, v in cohort.iterrows()}
    margin = {vid: np.abs(p[:, 0] - p[:, 1])
              for vid, p in slice_probs.items()}
    p_amd_map = {vid: p[:, 0] for vid, p in slice_probs.items()}

    rows = []
    rows += eb.eval_full_volume(cls, cohort, embs)
    rows += eb.eval_deterministic(cls, cohort, embs, "uniform_k",
                                  eb.uniform_idx)
    rows += eb.eval_deterministic(cls, cohort, embs, "central_k",
                                  eb.central_idx)
    rows += eb.eval_deterministic(cls, cohort, embs, "oracle_burden_topk",
                                  eb.oracle_idx)
    rows += eb.eval_deterministic(
        cls, cohort, embs, "probe_topk",
        lambda e, k: np.argsort(-margin[eb.e_key(e)], kind="stable")[:k]
        .tolist())
    rows += eb.eval_deterministic(
        cls, cohort, embs, "probe_topk_pamd",
        lambda e, k: np.argsort(-p_amd_map[eb.e_key(e)], kind="stable")[:k]
        .tolist())
    rows += eb.eval_random_k(cls, cohort, embs)
    drl_rows, native = eval_drl_test(cls, cohort, embs, traces)
    rows += drl_rows

    df, summary = aggregate(rows, cohort)

    # attention_mil: NULL + flag (frozen weights never persisted; retraining
    # forbidden after unseal — see module docstring / ATTENTION_MIL_NULL_REASON)
    for s in DRL_SEEDS:
        summary[f"attention_mil_seed{s}"] = {
            str(k): None for k in BUDGETS}

    # ---------------- verification block ----------------------------------
    u1 = df[(df.method == "uniform_k") & (df.K == 1)].set_index("volume_id")
    c1 = df[(df.method == "central_k") & (df.K == 1)].set_index("volume_id")
    assert (u1["pred"] == c1["pred"]).all(), "Uniform-1 != Central-1"
    verification = {
        "checkpoint_sha256_verified": {f"seed{s}": integrity["checkpoints"]
                                       [f"seed{s}"]["sha256"]
                                       for s in DRL_SEEDS},
        "probe_md5_verified": integrity["probe_md5"],
        "test_csv_sha256": integrity["test_csv_sha256"],
        "label_encoding_amd_eq_0": "asserted per volume vs test.csv",
        "cohort_n": int(len(cohort)),
        "cohort_amd_dme": [int((cohort.label == 0).sum()),
                           int((cohort.label == 1).sum())],
        "n_case_keys": int(cohort["case_key"].nunique()),
        "n_volumes_B_v_eq_0": int(n_zero_burden),
        "uniform1_eq_central1": "asserted (pred identical per volume)",
        "schedule": "val_seed=0, 3 restarts/volume, depths = actual TEST "
                    "depths; build_val_schedule byte-identical to "
                    "src/training/validation.py (parity asserted at "
                    "preflight)",
        "traces_per_seed": {f"seed{s}": len(traces[s]) for s in DRL_SEEDS},
        "drl_trajectory_replay": "selected_indices / visited_indices / "
                                 "n_unique_visited / n_steps / final-STOP "
                                 "reproduced EXACTLY for all 189 TEST traces "
                                 "(hard-asserted per trace)",
        "terminal_probs_complete": "all 63 restarts/seed carry terminal "
                                   "probabilities (forced classification at "
                                   "truncation; zero-pool included)",
        "coverage_matches_trace": "recomputed burden-mass coverage == "
                                  "logged lesion_coverage (|diff| <= 1e-6) "
                                  "per trace",
        "auc_rank_impl": "Mann-Whitney midrank AUC asserted == sklearn "
                         "roc_auc_score (< 1e-12) on every point estimate",
    }

    # ---------------- headline ---------------------------------------------
    headline = {
        "note": "DRL native budget = mean n_selected per seed (see "
                "mean_n_selected). ORACLE_burden_topk is NEVER-DEPLOYABLE "
                "(ground-truth burden ranking; evaluation-only upper "
                "bound). attention_mil: null (frozen weights never "
                "persisted). n=21 -> Wilson 95% half-widths ~+-15pp; "
                "descriptive interval statements only, no superiority "
                "claims.",
        "native_full": {f"seed{s}": {
            "mean_n_selected": native[s]["mean_n_selected"],
            **summary[f"drl_R12_seed{s}_full"]["native"]}
            for s in DRL_SEEDS}}
    for k in BUDGETS:
        headline[f"at_K{k}"] = {
            m: summary[m][str(k)]
            for m in ["uniform_k", "central_k", "random_k", "probe_topk",
                      "probe_topk_pamd", "oracle_burden_topk",
                      "drl_R12_seed0_prefix", "drl_R12_seed1_prefix",
                      "drl_R12_seed2_prefix"]}

    # ---------------- outputs ----------------------------------------------
    OUT.mkdir(parents=True, exist_ok=True)
    df_out = df[["method", "K", "volume_id", "case_key", "disease", "label",
                 "score_p_amd", "pred", "correct", "coverage", "n_selected",
                 "n_visited", "inspection_ratio"]]
    df_out.to_csv(OUT / "test_budget_curves.csv", index=False)

    provenance = {
        "script": str(Path(__file__).relative_to(ROOT)),
        "protocol": "reports/v2_final_test_protocol.md (FROZEN 2026-10-25)",
        "authorization": "owner-approved one-time unseal; "
                         "data/splits/v2/TEST_ACCESS_LOG.md entry 1 "
                         "(2026-10-25T14:31:21Z)",
        "cohort": "data/splits/v2/test.csv, labeled==True (21 volumes, "
                  "13 AMD / 8 DME; the ONLY read of the sealed TEST split; "
                  "V1 data/splits/test.csv never touched)",
        "classifier": "checkpoints/v2/classifier.pt (MD5 pinned, frozen)",
        "embeddings": "data/embeddings_v2/",
        "drl_checkpoints": f"runs/v2_patient_clean/{R12_CONFIG}/"
                           "seed{0,1,2}/checkpoints/agent_final.pt "
                           "(SHA-256 pinned, frozen)",
        "env": "OCTNavigationEnvV2, R12 env kwargs (w_clinical=1.0, "
               "w_lesion=5.0, beta=0.05, step_cost=0.01, revisit_pen=0.05, "
               "w_term_q=1.0, kappa=0.03, trunc_pen=2.0, invalid_pen=0.05), "
               "gamma=0.99, max_steps=64, greedy + amendment-7 masked",
        "budgets": BUDGETS,
        "seeds": {"schedule_val_seed": VAL_SEED, "restarts": RESTARTS,
                  "random_k": BASELINE_SEED,
                  "matched_random_k_coverage": BASELINE_SEED,
                  "bootstrap": BOOTSTRAP_SEED, "n_bootstrap": N_BOOTSTRAP,
                  "n_random_k_draws": N_BASELINE_DRAWS},
        "attention_mil_null_reason": ATTENTION_MIL_NULL_REASON,
        "scope_note": "CORE evaluator deliverable: diagnostics, navigation, "
                      "coverage, budget curves, bootstrap CIs. Failure-mode "
                      "taxonomy (protocol §5.6) and TEST-cohort latency "
                      "(§5.7) are the sibling evaluator's assignment.",
        "conventions": {
            "classification": "frozen probe on mean-pooled selected "
                              "embeddings (env terminal path)",
            "uniform_k": "round(linspace(0, n-1, K+2)[1:-1]); Uniform-1 == "
                         "Central-1 (asserted)",
            "central_k": "contiguous block centered at N//2 "
                         "(start = N//2 - K//2)",
            "probe_topk": "rank by |p_AMD - p_DME| (max-prob margin; stable "
                          "argsort); probe_topk_pamd = p_AMD-ranked "
                          "sensitivity variant",
            "oracle_burden_topk": "NEVER-DEPLOYABLE — ground-truth burden "
                                  "ranking, evaluation-only upper bound",
            "random_k": "1000 seeded draws, volume -> K -> draw stream; "
                        "per-volume values are draw expectations",
            "drl_prefix": "first K unique selections in trajectory order "
                          "(replay-verified vs TEST traces); capped at "
                          "actual selections; PENALIZES late-selecting "
                          "policies; zero-selection restart = empty set = "
                          "incorrect, coverage 0, score 0.5",
            "auc": "AMD positive (label 0 verified); score = p_AMD",
            "specificity": "AMD-positive convention: specificity = recall "
                           "of the DME (negative) class",
            "bootstrap": "case-key-clustered, 10000 draws, seed 44; "
                         "descriptive only; eye-level clean cohort with the "
                         "~8 unidentifiable fellow-eye straddle caveat "
                         "(reports/v2_provenance.md §6)",
        },
        "power_honesty": "n=21 TEST volumes -> Wilson 95% half-widths "
                         "~+-0.13..0.20 (protocol §7); ALL statements are "
                         "interval statements; no point-estimate or "
                         "superiority claims permitted",
    }

    doc_diag = {
        "label": "V2 FINAL TEST — ONE-TIME evaluation (terminal "
                 "measurement; decision freeze in force)",
        "provenance": provenance,
        "integrity": integrity,
        "cohort": {
            "n_volumes": int(len(cohort)),
            "n_amd": int((cohort.label == 0).sum()),
            "n_dme": int((cohort.label == 1).sum()),
            "n_case_keys": int(cohort["case_key"].nunique()),
            "volume_ids": sorted(cohort.volume_id.tolist()),
            "case_keys_sorted": sorted(cohort.case_key.unique().tolist()),
            "cleanliness": "case/eye-level clean; expected ~8 "
                           "unidentifiable fellow-eye straddle pairs "
                           "(reports/v2_provenance.md §6) — every claim "
                           "inherits this limitation",
        },
        "per_seed_diagnostics": per_seed_diag,
        "three_seed_summary_mean_sd": seed_summary,
        "calibration_pooled_3x21": cal_pooled,
        "navigation": {"definitions": "frozen in results/v2_patient_clean/"
                                      "navigation/navigation_metrics.json",
                       "per_seed": nav, "pooled": nav_pooled},
        "coverage_matched_random_k": cov_summary,
    }
    with open(OUT / "test_diagnostics.json", "w", encoding="utf-8") as f:
        json.dump(doc_diag, f, indent=1, default=t2._jsonable)
    print(f"wrote {OUT / 'test_diagnostics.json'}")

    doc_curves = {
        "label": "V2 FINAL TEST budget curves — one-time evaluation",
        "provenance": provenance,
        "verification": verification,
        "attention_mil_null": {"reason": ATTENTION_MIL_NULL_REASON,
                               "affected_methods":
                                   [f"attention_mil_seed{s}"
                                    for s in DRL_SEEDS]},
        "summary": summary,
        "headline": headline,
    }
    with open(OUT / "test_budget_curves_summary.json", "w",
              encoding="utf-8") as f:
        json.dump(doc_curves, f, indent=1, default=t2._jsonable)
    print(f"wrote {OUT / 'test_budget_curves.csv'} ({len(df_out)} rows)")
    print(f"wrote {OUT / 'test_budget_curves_summary.json'}")
    make_figures(summary, native)

    # ---------------- console digest ---------------------------------------
    print("\n=== TEST diagnostics (per seed, volume = unit, n=21) ===")
    for s in DRL_SEEDS:
        d = per_seed_diag[f"seed{s}"]
        w = d["accuracy_wilson_ci95"]
        print(f"seed{s}: acc {d['n_correct']}/21 ({d['accuracy']:.3f}) "
              f"Wilson [{w[0]:.3f},{w[1]:.3f}]  "
              f"auc {d['auc_amd_positive']:.3f}  f1m {d['f1_macro']:.3f}  "
              f"amd_r {d['amd_recall_sensitivity']:.3f}  "
              f"dme_r {d['dme_recall']:.3f}  ece {d['calibration']['ece']:.3f}")
    ss = seed_summary
    print(f"3-seed: acc {ss['accuracy']['mean']:.3f}+-{ss['accuracy']['sd']:.3f}"
          f"  auc {ss['auc_amd_positive']['mean']:.3f}+-"
          f"{ss['auc_amd_positive']['sd']:.3f}")
    print(f"pooled calibration (3x21): ece {cal_pooled['ece']:.3f}  "
          f"brier_full {cal_pooled['brier_score_full_vector']:.3f}  "
          f"brier_pred {cal_pooled['brier_score_predicted_class']:.3f}")
    print("\n=== coverage vs matched Random-K ===")
    for s in DRL_SEEDS:
        c = cov_seed[f"seed{s}"]
        print(f"seed{s}: cov {c['coverage_mean']:.4f}  bar "
              f"{c['random_k_coverage_bar']:.4f}  adv "
              f"{c['coverage_advantage']:+.4f}")
    print("\n=== headline budget points ===")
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
