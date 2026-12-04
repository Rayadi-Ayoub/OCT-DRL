"""V2.1 Phase-1 fold-aware evaluation harness (sealed protocol §4/§6/§8,
addendum A1 §4).

PROVENANCE: metric primitives and baseline index conventions are adapted
from ``neh_external_validation/src/metrics.py`` and
``neh_external_validation/src/baselines.py`` (which copied the frozen V2
conventions verbatim), and the trace/schedule/matched-K machinery is adapted
from the frozen V2 repo (frozen @ c752731):
``experiments/v2_patient_clean/train_rl_v2.py`` (build_val_schedule,
_run_restart_v2, _episode_probs), ``eval_final_test_v2.py`` (navigation_block,
coverage_matched_random_k, volume_predictions, calibration_block) and
``eval_baselines_v2.py`` (uniform_idx, central_idx, pooled_probs,
coverage_of, eval_random_k stream discipline). Adapted into ``v21_research``
per the sealed Phase 0/1 protocol (reports/V21_PHASE01_PROTOCOL.md). Frozen
conventions kept unless the V2.1 protocol says otherwise:

  * schedule: build_val_schedule(depths, val_seed=0, restarts=3) — byte-identical
    construction to the frozen V2 validation harness;
  * headline diagnostic convention (protocol C5): per-volume argmax of
    restart-meaned terminal probabilities; per-episode accuracy reported
    ALONGSIDE (secondary convention, unit = restart);
  * statistical unit = VOLUME (never episodes, never B-scans); Wilson 95% CI
    uses n = n_volumes; clustered bootstrap = percentile 95% CI, 10000 draws,
    seed 44, fresh default_rng per call, resampling unit = volume (one key
    per volume — the V2.1 protocol's volume-level resampling);
  * ECE: 10 equal-width bins over max-prob confidence, empty bins excluded,
    rightmost bin closed at 1.0; Brier: full-vector and predicted-class;
  * AUC: AMD positive (label 0), score = p_AMD;
  * baselines: uniform_k = round(linspace(0, n-1, K+2)[1:-1]) (Uniform-1 ==
    Central-1 at even N; differ by one index at N=350 under the frozen
    conventions — preserved verbatim); central_k contiguous block centered
    at N//2; Random-K and
    matched-K draws: ONE np.random.default_rng(42) stream per evaluator,
    1000 draws, frozen volume -> K -> draw order; matched-K keeps the frozen
    A2 (K = n_selected) then A3 (M = n_unique_visited, consumed and
    discarded) per-restart stream discipline;
  * "dense reference" (mean-pool ALL scans) is NEVER called a ceiling or
    upper bound (protocol C1).

V2.1 additions vs the frozen harness:
  * fold-aware: fold-f probe (data/probes/fold{f}/classifier.pt) + fold-f
    embeddings (data/embeddings_folds/fold{f}/) + held-out fold split
    (data/folds/fold{f}_val.csv, labeled volumes only — env filters);
  * trace schema = frozen V2 trace fields + mask fields (per-step action
    masks, full_mask flag, move jumps at native depth, fractional aliases);
  * navigation: moves-only A->B->A cycle detector (predeclared, protocol C3:
    any position sequence x->y->x within 3 consecutive movement actions,
    SELECT/STOP ignored, consecutive duplicate positions collapsed so a
    legacy no-op move inside a reversal still counts);
  * structural-zero verification for masked configs (M2/M3): executed
    duplicate SELECTs and invalid STOPs must be exactly 0 (enforced masking
    makes them structurally impossible); nonzero is an implementation
    failure and raises;
  * greedy-evidence-K baseline (protocol §6): scans ranked by per-scan probe
    evidence = logp(y_true | z_i) - log(0.5) — the SAME signed-evidence
    signal the reward's clinical channel uses. INFORMATION ACCESS (stated
    wherever this baseline appears): (a) evidence scoring sees ALL scans of
    the volume (no navigation cost), and (b) the evidence direction uses the
    GROUND-TRUTH label (the reward's signal is true-class evidence), so
    greedy-evidence-K is a non-deployable reference, not a selector that
    could be run at test time;
  * pooled out-of-fold (OOF) aggregation across the 5 folds (83 labeled
    volumes when complete), per seed and 3-seed mean+-SD.
"""

# COPIED from v21_research/src/eval_v21.py @ a046f819b279d83eddf74c3cdcf9c0a8e424888f into v21_finalization
# for the bounded M4 experiment (sealed pre-registration
# reports/V21_FINALIZATION_PREREGISTRATION.md section 9). The
# v21_research original is READ-ONLY; edit only this copy.
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score, precision_score, roc_auc_score

V21_ROOT = Path(__file__).resolve().parents[1]
if str(V21_ROOT) not in sys.path:
    sys.path.insert(0, str(V21_ROOT))

# v21_finalization adaptation (pre-registration §9): the large fold data
# (probes, embeddings, fold split CSVs) is NOT copied; it is read-only from
# the v21_research tree via this absolute path. Code/git provenance stays on
# V21_ROOT (v21_finalization).
RESEARCH_DATA = V21_ROOT.parent / "v21_research"

from src.agents.masked_dqn_v21 import MaskedDQNAgent  # noqa: E402
from src.env.oct_navigation_env_v21 import (  # noqa: E402
    A_SELECT, A_STOP, COMPONENT_KEYS, LOGP_PRIOR, N_MOVE_ACTIONS,
    OCTNavigationEnvV21, frac_jump)
from src.models.classifier import VolumeClassifier  # noqa: E402

# ---------------------------------------------------------------- constants
VAL_SEED = 0               # frozen V2 validation schedule seed (pinned)
RESTARTS = 3               # frozen V2 restarts/volume (pinned)
BASELINE_SEED = 42         # frozen V2 baseline convention (protocol §6)
N_BASELINE_DRAWS = 1000
BOOTSTRAP_SEED = 44
N_BOOTSTRAP = 10000
WILSON_Z = 1.959963984540054
N_CALIBRATION_BINS = 10
UNIFORM_KS = (1, 2, 4, 8)  # protocol §6 Uniform-K grid
EMPTY_POOL_SCORE = 0.5     # documented placeholder p_AMD for empty selections
EXPECTED_OOF_VOLUMES = 83  # pooled OOF across 5 folds (protocol §4, A1 §4)


def _jsonable(o):
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    return str(o)


def git_head(root: Path = V21_ROOT) -> str:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True,
                              text=True, check=True, cwd=root).stdout.strip()
    except Exception:
        return "unknown"


def md5_of(path: Path) -> str:
    return hashlib.md5(Path(path).read_bytes()).hexdigest()


# ============================================================ metrics
# (adapted from neh_external_validation/src/metrics.py — provenance above)
def wilson_ci(k: int, n: int, z: float = WILSON_Z) -> list[float]:
    """Frozen Wilson interval. n must be the number of VOLUMES."""
    if n == 0:
        return [float("nan"), float("nan")]
    p = k / n
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return [float(center - half), float(center + half)]


def ece(confs, corrects, n_bins: int = N_CALIBRATION_BINS) -> float:
    """ECE over max-prob confidence, frozen 10-bin convention."""
    confs = np.asarray(confs, dtype=float)
    corrects = np.asarray(corrects, dtype=float)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    out, n = 0.0, len(confs)
    if n == 0:
        return float("nan")
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        m = (confs >= lo) & (confs <= hi) if i == n_bins - 1 \
            else (confs >= lo) & (confs < hi)
        if m.any():
            out += (m.sum() / n) * abs(corrects[m].mean() - confs[m].mean())
    return float(out)


def brier_full(probs, y) -> float:
    """mean sum_c (p_c - 1[c==y])^2 over the two classes (range [0,2])."""
    probs = np.asarray(probs, dtype=float)
    y = np.asarray(y, dtype=int)
    return float(np.mean([sum((p[c] - (1.0 if c == t else 0.0)) ** 2
                              for c in (0, 1))
                          for p, t in zip(probs, y)]))


def brier_pred(confs, corrects) -> float:
    """mean (max_prob - correct)^2 (predicted-class Brier)."""
    return float(np.mean([(c - float(ok)) ** 2
                          for c, ok in zip(confs, corrects)]))


def clustered_boot_ci(values, keys, n_boot: int = N_BOOTSTRAP,
                      seed: int = BOOTSTRAP_SEED) -> list[float]:
    """Clustered percentile 95% CI of the mean (frozen convention).

    Fresh default_rng(seed) per call; resampling unit = cluster key. The
    V2.1 protocol's unit is the VOLUME: pass one key per volume.
    """
    values = np.asarray(values, dtype=float)
    keys = np.asarray(keys)
    uniq = sorted(set(keys.tolist()))
    key_sum = np.array([values[keys == k].sum() for k in uniq])
    key_n = np.array([int((keys == k).sum()) for k in uniq])
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(uniq), size=(n_boot, len(uniq)))
    stat = key_sum[draws].sum(axis=1) / key_n[draws].sum(axis=1)
    return [float(np.percentile(stat, 2.5)), float(np.percentile(stat, 97.5))]


def paired_boot_diff_ci(values_a, values_b, keys, n_boot: int = N_BOOTSTRAP,
                        seed: int = BOOTSTRAP_SEED) -> dict:
    """Clustered percentile 95% CI of the PAIRED per-volume difference
    mean(values_a - values_b) (protocol G5 convention: paired per volume,
    volume-level resampling, seed 44, 10000 draws)."""
    a = np.asarray(values_a, dtype=float)
    b = np.asarray(values_b, dtype=float)
    if a.shape != b.shape:
        raise ValueError("paired difference requires aligned per-volume values")
    diffs = a - b
    ci = clustered_boot_ci(diffs, keys, n_boot=n_boot, seed=seed)
    return {"mean_diff": float(diffs.mean()),
            "ci95": ci,
            "n_volumes": int(len(diffs)),
            "ci_excludes_zero": bool(ci[0] > 0 or ci[1] < 0)}


def diagnostic_metrics(y_true, y_pred, p_amd, keys=None) -> dict:
    """Volume-level binary diagnostic block. AMD=0 is the POSITIVE class
    (frozen convention: score = p_AMD, specificity = recall of DME).
    Wilson n == n_volumes (unit-of-analysis discipline)."""
    y = np.asarray(y_true, dtype=int)
    pred = np.asarray(y_pred, dtype=int)
    p_amd = np.asarray(p_amd, dtype=float)
    keys = np.arange(len(y)) if keys is None else np.asarray(keys)
    correct = (pred == y).astype(float)
    n = len(y)
    n_correct = int(correct.sum())
    amd = y == 0
    dme = y == 1
    amd_recall = float(correct[amd].mean()) if amd.any() else None
    dme_recall = float(correct[dme].mean()) if dme.any() else None
    confs = np.where(pred == 0, p_amd, 1.0 - p_amd)
    return {
        "unit_of_analysis": "volume",
        "n_volumes": n,
        "n_correct": n_correct,
        "accuracy": float(correct.mean()),
        "accuracy_wilson_ci95": wilson_ci(n_correct, n),
        "accuracy_cluster_boot_ci95": clustered_boot_ci(correct, keys),
        "balanced_accuracy": (None if amd_recall is None or dme_recall is None
                              else float((amd_recall + dme_recall) / 2)),
        "sensitivity_amd_recall": amd_recall,
        "specificity_dme_recall": dme_recall,
        "precision_amd": float(precision_score(y == 0, pred == 0,
                                               zero_division=0)),
        "precision_dme": float(precision_score(y == 1, pred == 1,
                                               zero_division=0)),
        "f1_amd_positive": float(f1_score(y, pred, pos_label=0,
                                          zero_division=0)),
        "f1_dme": float(f1_score(y, pred, pos_label=1, zero_division=0)),
        "f1_macro": float(f1_score(y, pred, average="macro",
                                   zero_division=0)),
        "roc_auc_amd_positive": (float(roc_auc_score(amd.astype(int), p_amd))
                                 if amd.any() and dme.any() else None),
        "ece": ece(confs, correct),
        "brier_full_vector": brier_full(
            np.stack([p_amd, 1.0 - p_amd], axis=1), y),
        "brier_predicted_class": brier_pred(confs, correct),
        "confusion_matrix_labels_0amd_1dme": [
            [int((amd & (pred == 0)).sum()), int((amd & (pred == 1)).sum())],
            [int((dme & (pred == 0)).sum()), int((dme & (pred == 1)).sum())]],
    }


def pooled_rows_metrics(rows: list[dict]) -> dict:
    """Pooled volume-level metrics over per-volume rows (DRL arms and
    baselines). Frozen dual convention (eval_baselines_v2.aggregate): the
    accuracy family (accuracy, per-class recalls, balanced accuracy) uses the
    row's "correct" field — the draw-expectation for Random-K/matched-K
    families, binary argmax-correctness for deterministic arms; F1/AUC and
    the calibration block use the score-based binary prediction (pred =
    argmax of the (draw-)mean probabilities). Wilson is only defined for
    binary correctness (integer successes); it is None for draw-expectation
    rows. A volume with no prediction (empty selection) counts as WRONG via
    the documented placeholder rule (pred := 1 - true_label)."""
    n = len(rows)
    keys = np.array([f"{r.get('fold', '?')}:{r['volume_id']}" for r in rows])
    y = np.array([int(r["true_label"]) for r in rows])
    pred = np.array([int(r["pred"]) if r["pred"] is not None
                     else 1 - int(r["true_label"]) for r in rows])
    p_amd = np.array([float(r["score_p_amd"]
                            if "score_p_amd" in r else
                            r["mean_terminal_probs"][0]) for r in rows])
    correct = np.array([
        float(r["correct"]) if r.get("correct") is not None
        else float((int(r["pred"]) if r["pred"] is not None
                    else -1) == int(r["true_label"])) for r in rows])
    binary = bool(np.all(np.isin(correct, [0.0, 1.0])))
    base = diagnostic_metrics(y, pred, p_amd, keys)  # score/pred-based block
    amd, dme = y == 0, y == 1
    amd_recall = float(correct[amd].mean()) if amd.any() else None
    dme_recall = float(correct[dme].mean()) if dme.any() else None
    base.update({
        "accuracy": float(correct.mean()),
        "n_correct": int(correct.sum()) if binary else float(correct.sum()),
        "accuracy_convention": (
            "frozen: per-volume 'correct' — draw-expectation of per-draw "
            "argmax correctness for Random-K/matched-K families; binary "
            "argmax of (restart-)meaned probabilities for deterministic "
            "arms and the DRL headline"),
        "accuracy_wilson_ci95": wilson_ci(int(correct.sum()), n)
        if binary else None,
        "accuracy_wilson_note": None if binary else
        "Wilson undefined for draw-expectation correctness (fractional "
        "successes); use the clustered bootstrap CI",
        "accuracy_cluster_boot_ci95": clustered_boot_ci(correct, keys),
        "sensitivity_amd_recall": amd_recall,
        "specificity_dme_recall": dme_recall,
        "balanced_accuracy": (None if amd_recall is None or dme_recall is None
                              else float((amd_recall + dme_recall) / 2)),
    })
    return base


def summarize(values) -> dict:
    """mean/median/sd/p95/min/max summary (NEH convention)."""
    a = np.asarray(list(values), dtype=float)
    if len(a) == 0:
        return {"n": 0, "mean": None, "median": None, "sd": None,
                "p95": None, "min": None, "max": None}
    return {"n": int(len(a)), "mean": float(a.mean()),
            "median": float(np.median(a)),
            "sd": float(a.std(ddof=1)) if len(a) > 1 else 0.0,
            "p95": float(np.percentile(a, 95)),
            "min": float(a.min()), "max": float(a.max())}


# ============================================================ schedule
def build_val_schedule(depths, val_seed: int = VAL_SEED, restarts: int = RESTARTS):
    """Deterministic schedule from val_seed + actual depths only.

    Byte-identical construction to the frozen V2
    ``train_rl_v2.build_val_schedule`` (provenance above): identical
    (val_seed, depths, restarts) -> identical schedule for every arm.
    """
    rng = np.random.default_rng(val_seed)
    schedule = []
    for volume_idx, depth in enumerate(depths):
        for restart_id in range(restarts):
            schedule.append({
                "volume_idx": int(volume_idx),
                "restart_id": int(restart_id),
                "reset_seed": int(rng.integers(0, 2**31 - 1)),
                "start_pos": int(rng.integers(0, int(depth))),
            })
    return schedule


# ============================================================ fold machinery
def load_fold_classifier(fold: int,
                         root: Path = RESEARCH_DATA) -> VolumeClassifier:
    """Fold-f probe classifier (protocol §4: all arms within a fold share
    that fold's probe). Data root defaults to RESEARCH_DATA (v21_research,
    read-only)."""
    ckpt = torch.load(Path(root) / "data" / "probes" / f"fold{fold}" /
                      "classifier.pt", weights_only=True)
    clf = VolumeClassifier()
    clf.load_state_dict(ckpt["classifier"])
    clf.eval()
    for p in clf.parameters():
        p.requires_grad_(False)
    return clf


def build_fold_env(cfg: dict, fold: int, clf, root: Path = RESEARCH_DATA,
                   split: str = "val") -> OCTNavigationEnvV21:
    """Held-out-fold env with the fold probe and the config's env kwargs."""
    emb_dir = Path(root) / "data" / "embeddings_folds" / f"fold{fold}"
    csv = Path(root) / "data" / "folds" / f"fold{fold}_{split}.csv"
    return OCTNavigationEnvV21(emb_dir, csv, classifier=clf,
                               max_steps=cfg["max_steps"], **cfg["env"])


def load_fold_embeddings(env: OCTNavigationEnvV21) -> dict:
    """{volume_id: {emb, burden, n, b_total, label}} for the env's labeled
    held-out volumes (frozen eval_baselines_v2.load_embeddings convention,
    adapted to the env's own df so index order is the env order)."""
    out = {}
    for i in range(len(env.df)):
        row = env.df.iloc[i]
        blob = torch.load(env.emb_dir / f"{row['name']}.emb.pt",
                          map_location="cpu", weights_only=True)
        emb = blob["emb"].numpy()
        burden = blob["burden"].numpy()
        assert emb.shape[0] == burden.shape[0]
        assert int(blob["label"]) == int(row["label"])
        out[str(row["name"])] = {"emb": emb, "burden": burden,
                                 "n": int(emb.shape[0]),
                                 "b_total": float(burden.sum()),
                                 "label": int(row["label"]),
                                 "env_idx": int(i)}
    return out


# ============================================================ trace runner
def _prob_vec(pred: int, prob_pred: float) -> list[float]:
    """2-class probability vector from an argmax pred + its probability
    (frozen train_rl_v2._prob_vec, verbatim semantics)."""
    return [float(prob_pred), float(1.0 - prob_pred)] if pred == 0 else \
        [float(1.0 - prob_pred), float(prob_pred)]


def episode_probs(env: OCTNavigationEnvV21):
    """(terminal_probs, diagnostic_source) from the episode's ACTUAL final
    classification (frozen train_rl_v2._episode_probs, verbatim semantics):
    valid STOP -> stored STOP classification; truncation -> the forced
    classification the env computed at truncation (zero-pool included)."""
    if env.cls is None:
        return None, "no_classifier"
    if env.termination_type == "stop":
        if env.pred is None or env.pred < 0:
            return None, "stop_no_prediction"
        return _prob_vec(env.pred, env.prob_pred), "stop"
    if env.termination_type == "truncated":
        tf = env.trunc_forced
        if tf is None or tf["pred"] is None or tf["pred"] < 0:
            return None, "truncation_no_forced_prediction"
        return _prob_vec(tf["pred"], tf["prob_pred"]), "truncation_forced"
    return None, "no_termination"


def run_episode_trace(env: OCTNavigationEnvV21, agent: MaskedDQNAgent,
                      entry: dict, meta: dict | None = None) -> dict:
    """One greedy masked episode per the schedule record; full V2.1 trace.

    Trace schema = the frozen V2 trace fields (train_rl_v2._run_restart_v2)
    PLUS mask fields: per-step action_mask (the mask the agent saw before
    each action), full_mask flag, move jumps + fractional aliases at the
    volume's native depth, and self-contained config/seed/fold metadata.
    Greedy masked action selection is the agent's evaluation path
    (MaskedDQNAgent.greedy_action) — identical masked-argmax mechanics to
    the frozen _greedy_masked_action, never touching agent.eps.
    """
    state, info = env.reset(seed=entry["reset_seed"],
                            options={"volume_idx": entry["volume_idx"],
                                     "start_pos": entry["start_pos"]})
    step_masks: list[list[bool]] = []
    n_mask_blocked = 0
    while True:
        mask = env.action_mask()
        if not bool(mask.all()):
            n_mask_blocked += 1  # at least one action was withheld this step
        step_masks.append([bool(b) for b in mask])
        action = agent.greedy_action(state, mask)
        state, _, terminated, truncated, _ = env.step(action)
        if terminated or truncated:
            break
    probs, diag_source = episode_probs(env)
    comp_totals = {k: 0.0 for k in COMPONENT_KEYS}
    invalid_stops = 0
    steps = []
    for i, step in enumerate(env.reward_history):
        for k, v in step["components"].items():
            comp_totals[k] += float(v)
        if step.get("note") == "invalid_stop_empty_selection":
            invalid_stops += 1
        entry_step = dict(step)
        entry_step["action_mask"] = step_masks[i]  # mask BEFORE this action
        steps.append(entry_step)
    n_sel = len(env.selected)
    trace = {
        # ---- frozen V2 trace fields (identical names/semantics) ----
        "volume_id": env.volume_name,
        "true_label": int(env.label),
        "disease": env.disease,
        "volume_idx": int(entry["volume_idx"]),
        "volume_depth": int(env.n),
        "restart_id": int(entry["restart_id"]),
        "reset_seed": int(entry["reset_seed"]),
        "start_pos": int(entry["start_pos"]),
        "action_sequence": list(env.action_history),
        "action_names": [env.action_names[a] for a in env.action_history],
        "visited_indices": list(env.visited_positions),
        "selected_indices": list(env.selected),
        "first_select_position": int(env.selected[0]) if n_sel else None,
        "stop_step": int(env.t) if env.termination_type == "stop" else None,
        "termination_type": env.termination_type,
        "terminated": bool(env.terminated_flag),
        "truncated": bool(env.truncated_flag),
        "truncation_forced_classification": env.trunc_forced,
        "diagnostic_source": diag_source,
        "terminal_probs": probs,
        "terminal_pred": int(np.argmax(probs)) if probs is not None else None,
        "n_steps": int(env.t),
        "n_unique_visited": len(env.unique_visited),
        "n_selected": n_sel,
        "n_revisits": int(env.n_revisits),
        "inspection_ratio": len(env.unique_visited) / env.n,
        "selection_ratio": n_sel / env.n,
        "n_selected_per_max_steps": n_sel / env.max_steps,
        "invalid_stop_count": invalid_stops,
        "n_mask_blocked_steps": int(n_mask_blocked),
        "reward_component_totals": comp_totals,
        "lesion_coverage": env.coverage,
        "reward_version": env.reward_version,
        # ---- V2.1 mask + action-semantics fields ----
        "full_mask": bool(env.full_mask),
        "action_space": "fractional_v21" if env.fractional else "absolute_v2",
        "move_jumps_at_native_depth": [int(j) for j in env.move_jumps()],
        "fractional_aliases": {str(j): [int(a) for a in acts] for j, acts in
                               env.fractional_aliases().items()},
        "steps": steps,
    }
    if meta:
        trace.update(meta)  # config / seed / fold / checkpoint provenance
    return trace


@torch.no_grad()
def run_fold_traces(env: OCTNavigationEnvV21, agent: MaskedDQNAgent,
                    val_seed: int = VAL_SEED, restarts: int = RESTARTS,
                    meta: dict | None = None) -> list[dict]:
    """Greedy masked traces on the env's labeled volumes via the frozen
    schedule (val_seed=0, 3 restarts/volume), sorted by (volume_idx,
    restart_id) — frozen run order == schedule order, sort is presentational.
    """
    depths = [int(env._load(i)[0].shape[0]) for i in range(len(env.df))]
    schedule = build_val_schedule(depths, val_seed=val_seed, restarts=restarts)
    was_training = agent.q.training
    agent.q.eval()
    try:
        traces = [run_episode_trace(env, agent, entry, meta=meta)
                  for entry in schedule]
    finally:
        if was_training:
            agent.q.train()
    return sorted(traces, key=lambda t: (t["volume_idx"], t["restart_id"]))


# ============================================================ volume preds
def volume_predictions(traces: list[dict]) -> list[dict]:
    """Headline convention (protocol C5): restart terminal_probs -> mean ->
    argmax; ONE prediction per volume (frozen validation.py semantics;
    truncated restarts contribute their forced classification)."""
    by_vol: dict[int, list[dict]] = {}
    for t in traces:
        by_vol.setdefault(int(t["volume_idx"]), []).append(t)
    vols = []
    for vidx in sorted(by_vol):
        vt = sorted(by_vol[vidx], key=lambda t: t["restart_id"])
        valid = [t for t in vt if t["terminal_probs"] is not None]
        mp = [float(np.mean([t["terminal_probs"][c] for t in valid]))
              for c in (0, 1)] if valid else None
        covs = [t["lesion_coverage"] for t in vt
                if t["lesion_coverage"] is not None]
        vols.append({
            "volume_idx": vidx,
            "volume_id": vt[0]["volume_id"],
            "disease": vt[0]["disease"],
            "true_label": int(vt[0]["true_label"]),
            "volume_depth": int(vt[0]["volume_depth"]),
            "n_restarts": len(vt),
            "n_valid_diagnostic_restarts": len(valid),
            "mean_terminal_probs": mp,
            "volume_pred": int(np.argmax(mp)) if mp else None,
            "confidence": max(mp) if mp else None,
            "correct": (bool(int(np.argmax(mp)) == int(vt[0]["true_label"]))
                        if mp else None),
            "mean_lesion_coverage": (float(np.mean(covs)) if covs else None),
            "mean_n_selected": float(np.mean([t["n_selected"] for t in vt])),
            "mean_n_unique_visited": float(np.mean(
                [t["n_unique_visited"] for t in vt])),
            "truncation_fraction": float(np.mean(
                [t["termination_type"] == "truncated" for t in vt])),
        })
    return vols


def episode_metrics(traces: list[dict]) -> dict:
    """Secondary convention (protocol C5): per-EPISODE (per-restart)
    diagnostic accuracy, reported alongside the volume-level headline.
    Unit = restart; no Wilson/bootstrap here (inferential unit stays the
    volume)."""
    valid = [t for t in traces if t["terminal_pred"] is not None]
    correct = [float(int(t["terminal_pred"]) == int(t["true_label"]))
               for t in valid]
    return {
        "unit_of_analysis": "episode (restart) — secondary convention (C5); "
                            "inferential statistics use volumes only",
        "n_episodes": len(traces),
        "n_diagnostic_episodes": len(valid),
        "accuracy_episodes": float(np.mean(correct)) if correct else None,
        "stop_rate": float(np.mean(
            [t["termination_type"] == "stop" for t in traces])),
        "truncation_rate": float(np.mean(
            [t["termination_type"] == "truncated" for t in traces])),
    }


# ============================================================ navigation
def count_aba_cycles_moves_only(action_sequence, pos_after_each_step,
                                start_pos: int) -> int:
    """Predeclared moves-only A->B->A cycle detector (protocol C3).

    Definition (predeclared here, before any M0-M3 evaluation): consider the
    MOVES-ONLY subsequence of the episode (movement actions 0..5; SELECT and
    STOP are ignored). Within any window of at most 3 consecutive movement
    actions, collapse consecutive duplicate boundary positions (a legacy
    no-op move inside a reversal still counts), and count one cycle for each
    starting movement whose collapsed window is exactly x -> y -> x with
    y != x. A 3-move pattern x -> y -> z -> x (z not in {x, y}) is NOT an
    A->B->A cycle and does not count. Each starting movement contributes at
    most one cycle.
    """
    actions = [int(a) for a in action_sequence]
    pos_after = [int(p) for p in pos_after_each_step]
    moves: list[tuple[int, int]] = []  # (pos_before, pos_after) per movement
    prev = int(start_pos)
    for a, p in zip(actions, pos_after):
        if a < N_MOVE_ACTIONS:
            moves.append((prev, p))
        prev = p
    count = 0
    for j in range(len(moves)):
        for span in (2, 3):
            if j + span > len(moves):
                continue
            stream = [moves[j][0]] + [moves[j + k][1] for k in range(span)]
            collapsed = [stream[0]]
            for p in stream[1:]:
                if p != collapsed[-1]:
                    collapsed.append(p)
            if len(collapsed) == 3 and collapsed[0] == collapsed[2] \
                    and collapsed[0] != collapsed[1]:
                count += 1
                break  # one cycle per starting movement
    return count


def _episode_positions(t: dict) -> list[int]:
    """pos after each executed step, from the per-step trace (authoritative —
    the env logged them; no re-simulation needed)."""
    return [int(s["pos"]) for s in t["steps"]]


def navigation_block(traces: list[dict], embs: dict,
                     masked_config: bool) -> dict:
    """Navigation metrics (frozen eval_final_test_v2.navigation_block
    definitions where applicable + the V2.1 moves-only A->B->A detector).

    masked_config=True (M2/M3): executed duplicate SELECTs and invalid STOPs
    are STRUCTURALLY impossible (enforced masking); nonzero counts are an
    implementation failure and raise AssertionError. M0/M1 (advisory legacy
    masking) report the measured counts.
    """
    episodes = []
    dup_select_total = 0
    for t in traces:
        positions = _episode_positions(t)
        n, k = int(t["volume_depth"]), int(t["n_selected"])
        sel = [int(i) for i in t["selected_indices"]]
        burden = embs[t["volume_id"]]["burden"]
        b_total = float(burden.sum())
        b_pos = burden > 0
        n_burden_pos = int(b_pos.sum())
        sel_pos = sum(1 for s_ in sel if burden[s_] > 0)
        mass_cov = min(1.0, float(burden[sel].sum()) / b_total) \
            if b_total > 0 and sel else (0.0 if b_total > 0 else None)
        n_select_actions = sum(1 for a in t["action_sequence"]
                               if int(a) == A_SELECT)
        dup_selects = n_select_actions - k  # executed duplicate SELECTs
        dup_select_total += dup_selects
        stopped = t["termination_type"] == "stop"
        episodes.append({
            "termination_type": t["termination_type"],
            "truncated": bool(t["truncated"]),
            "unique_visited": int(t["n_unique_visited"]),
            "inspection_ratio": int(t["n_unique_visited"]) / n,
            "selected": k,
            "selection_ratio": k / n,
            "duplicate_selects": dup_selects,
            "revisits": int(t["n_revisits"]),
            "revisit_rate": int(t["n_revisits"]) / max(1, int(t["n_steps"])),
            "episode_length": int(t["n_steps"]),
            "stop_step_norm": (int(t["stop_step"]) / 64) if stopped else None,
            "stop_pos_norm": (positions[-1] / (n - 1)) if stopped else None,
            "invalid_stop_count": int(t["invalid_stop_count"]),
            "lesion_coverage": mass_cov,
            "precision_at_k": (sel_pos / k) if k > 0 else None,
            "recall_at_k": (sel_pos / n_burden_pos)
            if n_burden_pos > 0 else None,
            "premature_stop": bool(stopped and k < 2),  # frozen definition
            "aba_cycles": count_aba_cycles_moves_only(
                t["action_sequence"], positions, int(t["start_pos"])),
            "mask_blocked": int(t.get("n_mask_blocked_steps", 0)),
            "correct": bool(t["terminal_pred"] is not None
                            and int(t["terminal_pred"]) == int(t["true_label"])),
        })
    n_ep = len(episodes)
    stopped_eps = [e for e in episodes if e["termination_type"] == "stop"]
    invalid_stop_total = int(sum(e["invalid_stop_count"] for e in episodes))

    # ---- structural-zero verification (protocol G1/H2, masked configs) ----
    structural = {
        "masked_config": bool(masked_config),
        "duplicate_select_total": int(dup_select_total),
        "invalid_stop_total": invalid_stop_total,
    }
    if masked_config:
        structural["duplicate_select_structurally_zero_verified"] = \
            dup_select_total == 0
        structural["invalid_stop_structurally_zero_verified"] = \
            invalid_stop_total == 0
        if dup_select_total != 0 or invalid_stop_total != 0:
            raise AssertionError(
                "IMPLEMENTATION FAILURE: masked config produced "
                f"{dup_select_total} executed duplicate SELECTs and "
                f"{invalid_stop_total} invalid STOPs — enforced masking "
                "makes these structurally impossible (protocol G1/H2)")
    else:
        structural["note"] = ("legacy advisory masking (M0/M1): counts are "
                              "measured, not structurally enforced")

    def col(name):
        return [e[name] for e in episodes if e[name] is not None]

    return {
        "unit_note": "rates are per-episode means; inspection/selection "
                     "ratios are vs the volume's NATIVE depth N",
        "n_episodes": n_ep,
        "n_stopped": len(stopped_eps),
        "stop_rate": len(stopped_eps) / n_ep,
        "truncation_rate": sum(e["truncated"] for e in episodes) / n_ep,
        "unique_visited": summarize(col("unique_visited")),
        "inspection_ratio": summarize(col("inspection_ratio")),
        "selected": summarize(col("selected")),
        "selection_ratio": summarize(col("selection_ratio")),
        "revisits_total": int(sum(e["revisits"] for e in episodes)),
        "revisits": summarize(col("revisits")),
        "revisit_rate": summarize(col("revisit_rate")),
        "episode_length": summarize(col("episode_length")),
        "stop_step_norm": summarize(col("stop_step_norm"))
        if stopped_eps else None,
        "stop_pos_norm": summarize(col("stop_pos_norm"))
        if stopped_eps else None,
        "invalid_stop_rate_per_step": float(
            invalid_stop_total / max(1, sum(e["episode_length"]
                                            for e in episodes))),
        "lesion_coverage": summarize(col("lesion_coverage")),
        "precision_at_k": summarize(col("precision_at_k")),
        "recall_at_k": summarize(col("recall_at_k")),
        "premature_stop_count": int(sum(e["premature_stop"]
                                        for e in episodes)),
        "premature_stop_share_of_stops": (
            sum(e["premature_stop"] for e in stopped_eps) / len(stopped_eps))
        if stopped_eps else None,
        "premature_stop_share_of_episodes":
            sum(e["premature_stop"] for e in episodes) / n_ep,
        "aba_cycle_episodes": int(sum(e["aba_cycles"] > 0 for e in episodes)),
        "aba_cycles_total": int(sum(e["aba_cycles"] for e in episodes)),
        "aba_detector": ("predeclared (protocol C3): moves-only stream, "
                         "x->y->x within <=3 consecutive movement actions, "
                         "consecutive duplicate positions collapsed; "
                         "SELECT/STOP ignored"),
        "mask_blocked_total": int(sum(e["mask_blocked"] for e in episodes)),
        "structural_zero_checks": structural,
    }


# ============================================================ coverage
def coverage_of(burden: np.ndarray, b_total: float, idx) -> float:
    """Frozen eval_baselines_v2.coverage_of (verbatim semantics): NaN when
    B_v == 0 (undefined — excluded from coverage, never fabricated), 0.0 for
    the empty selection."""
    if b_total <= 0:
        return float("nan")
    idx = list(idx)
    if not idx:
        return 0.0
    return min(1.0, float(burden[idx].sum()) / b_total)


def coverage_matched_random_k(traces: list[dict], embs: dict,
                              seed: int = BASELINE_SEED,
                              draws: int = N_BASELINE_DRAWS) -> dict:
    """Lesion coverage vs matched-K random (frozen
    eval_final_test_v2.coverage_matched_random_k stream discipline,
    verbatim): ONE np.random.default_rng(42) stream consumed in volume_idx ->
    restart -> draw order; per restart the A2 draw (K = actual n_selected) is
    followed by the A3 draw (M = n_unique_visited), consumed and discarded.
    Per-volume K therefore equals the DRL arm's unique selections of that
    restart. Paired per-volume differences + volume-level clustered
    bootstrap CI are added by the caller (paired_boot_diff_ci)."""
    rng = np.random.default_rng(seed)
    by_volume: dict[int, list[dict]] = {}
    for t in traces:
        by_volume.setdefault(int(t["volume_idx"]), []).append(t)
    volumes = []
    for volume_idx in sorted(by_volume):
        restarts = sorted(by_volume[volume_idx], key=lambda t: t["restart_id"])
        rk_restart_means, covs = [], []
        for t in restarts:
            n, k, m = (int(t["volume_depth"]), int(t["n_selected"]),
                       int(t["n_unique_visited"]))
            burden = embs[t["volume_id"]]["burden"]
            b_total = float(burden.sum())
            sel_draws = np.stack([rng.choice(n, size=k, replace=False)
                                  for _ in range(draws)])      # A2
            for _ in range(draws):
                rng.choice(n, size=m, replace=False)           # A3 (discard)
            if b_total > 0:
                cov_draws = np.minimum(
                    1.0, burden[sel_draws].sum(axis=1) / b_total)
                rk_restart_means.append(float(cov_draws.mean()))
            sel_idx = [int(i) for i in t["selected_indices"]]
            covs.append(min(1.0, float(burden[sel_idx].sum()) / b_total)
                        if sel_idx else 0.0)
        volumes.append({
            "volume_id": restarts[0]["volume_id"],
            "coverage_mean": float(np.mean(covs)),
            "random_k_coverage_mean": float(np.mean(rk_restart_means))
            if rk_restart_means else None,
            "paired_diff": (float(np.mean(covs) - np.mean(rk_restart_means))
                            if rk_restart_means else None),
        })
    defined = [v for v in volumes if v["random_k_coverage_mean"] is not None]
    keys = [v["volume_id"] for v in defined]
    diffs = [v["paired_diff"] for v in defined]
    return {
        "coverage_mean": float(np.mean([v["coverage_mean"]
                                        for v in volumes])),
        "random_k_coverage_bar": float(np.mean(
            [v["random_k_coverage_mean"] for v in defined]))
        if defined else None,
        "paired_vs_matched_k_random": {
            "mean_diff": float(np.mean(diffs)) if defined else None,
            "cluster_boot_ci95": clustered_boot_ci(diffs, keys)
            if defined else None,
            "n_volumes_defined": len(defined),
            "note": "paired per-volume (restart-meaned) coverage difference "
                    "DRL minus matched-K random; volume-level clustered "
                    "bootstrap, seed 44, 10000 draws (protocol G5)",
        },
        "n_volumes": len(volumes),
        "n_volumes_coverage_defined": len(defined),
        "per_volume": volumes,
        "baseline_seed": seed,
        "n_baseline_draws": draws,
        "stream_discipline": "frozen: one default_rng(42), volume_idx -> "
                             "restart -> draw; A2 (K=n_selected) then A3 "
                             "(M=n_unique_visited, consumed and discarded)",
    }


# ============================================================ baselines
def uniform_idx(n: int, k: int) -> list[int]:
    """Frozen convention: round(linspace(0, n-1, K+2)[1:-1])."""
    return np.round(np.linspace(0, n - 1, k + 2)[1:-1]).astype(int).tolist()


def central_idx(n: int, k: int) -> list[int]:
    """Frozen convention: contiguous block centered at N//2."""
    start = n // 2 - k // 2
    return list(range(start, start + k))


def pooled_probs(cls, emb: np.ndarray, idx) -> np.ndarray | None:
    """softmax(cls(mean-pool(emb[idx]))) -> [p_AMD, p_DME]; identical to the
    env terminal path. None on the empty set (never queried on empty)."""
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


def pooled_probs_batch(cls, pooled: np.ndarray) -> np.ndarray:
    """Row-wise pooled probe probabilities for a (n_draws, 512) matrix.

    VolumeClassifier: head applied row-wise (== forward on each row's pool;
    the frozen predict_slices row convention). Generic probes without
    ``head`` (e.g. test stubs) are applied row-by-row through forward.
    """
    z = torch.from_numpy(pooled.astype(np.float32))
    with torch.no_grad():
        if hasattr(cls, "head"):
            logits = cls.head(z)
        else:
            logits = torch.stack([cls(z[i].unsqueeze(0)) for i in
                                  range(z.shape[0])])
    return torch.softmax(logits, dim=-1).numpy()


def per_scan_evidence(cls, emb: np.ndarray, true_label: int) -> np.ndarray:
    """Per-scan probe evidence: logp(y_true | z_i) - log(0.5) — the SAME
    signed-evidence signal as the reward's clinical channel
    (env._logprob_true_scan minus LOGP_PRIOR). Uses the ground-truth label:
    non-deployable reference (information access documented at call sites).
    """
    ev = np.zeros(emb.shape[0], dtype=float)
    with torch.no_grad():
        for i in range(emb.shape[0]):
            out = cls(torch.from_numpy(emb[i]).float().unsqueeze(0))
            logp = torch.log_softmax(out, dim=-1)
            val = logp[true_label] if logp.dim() == 1 \
                else logp[0, true_label]
            ev[i] = float(val) - LOGP_PRIOR
    return ev


def _baseline_row(method, k, volume_id, fold, probs, label, coverage,
                  n_selected, n_visited, n_native, correct=None,
                  pred_override=None):
    pred = pred_override if pred_override is not None else (
        int(np.argmax(probs)) if probs is not None else None)
    return {"method": method, "K": k, "volume_id": volume_id, "fold": fold,
            "true_label": int(label),
            "score_p_amd": float(probs[0]) if probs is not None
            else EMPTY_POOL_SCORE,
            "pred": pred,
            "correct": (float(pred == label) if correct is None
                        else float(correct)),
            "coverage": coverage,
            "n_selected": float(n_selected),
            "n_visited": float(n_visited),
            "inspection_ratio": float(n_visited) / float(n_native)}


def eval_central1_and_uniform(cls, vols: list[dict],
                              fold: int) -> list[dict]:
    """Central-1 and Uniform-K (K in {1,2,4,8}, protocol §6). Uniform-1 ==
    Central-1 at even N; at N=350 they differ by one index under the frozen
    conventions (np.round half-to-even) — both preserved verbatim."""
    rows = []
    for v in vols:
        e = v["emb"]
        n, label = e["n"], e["label"]
        c1 = central_idx(n, 1)
        # Frozen conventions differ by one index at n=350 (np.round is
        # half-to-even: uniform-1 -> 174, central-1 -> 175); the frozen code
        # never asserted equality. One-index difference, scientifically
        # immaterial; both conventions preserved verbatim.
        probs = pooled_probs(cls, e["emb"], c1)
        rows.append(_baseline_row(
            "central_1", 1, v["volume_id"], fold, probs, label,
            coverage_of(e["burden"], e["b_total"], c1), 1, 1, n))
        for k in UNIFORM_KS:
            idx = uniform_idx(n, k)
            probs = pooled_probs(cls, e["emb"], idx)
            rows.append(_baseline_row(
                "uniform_k", k, v["volume_id"], fold, probs, label,
                coverage_of(e["burden"], e["b_total"], idx), k, k, n))
    return rows


def eval_random_k(cls, vols: list[dict], fold: int, ks=UNIFORM_KS,
                  seed: int = BASELINE_SEED,
                  draws: int = N_BASELINE_DRAWS) -> list[dict]:
    """Random-K (protocol §6): ONE default_rng(42) stream, volume -> K ->
    draw order (frozen eval_baselines_v2.eval_random_k discipline);
    per-volume values are draw expectations (correct = per-draw argmax
    correctness mean; score/pred from the draw-mean p_AMD)."""
    rng = np.random.default_rng(seed)
    rows = []
    for v in vols:
        e = v["emb"]
        n, label = e["n"], e["label"]
        for k in ks:
            sel = np.stack([rng.choice(n, size=k, replace=False)
                            for _ in range(draws)])
            pooled = e["emb"][sel].mean(axis=1)          # (draws, 512)
            probs = pooled_probs_batch(cls, pooled)      # (draws, 2)
            p_amd = probs[:, 0]
            correct_d = (probs.argmax(axis=1) == label).astype(float)
            if e["b_total"] > 0:
                cov = float(np.minimum(
                    1.0, e["burden"][sel].sum(axis=1) / e["b_total"]).mean())
            else:
                cov = float("nan")
            rows.append(_baseline_row(
                "random_k", k, v["volume_id"], fold,
                np.array([p_amd.mean(), 1.0 - p_amd.mean()]), label, cov,
                k, k, n, correct=float(correct_d.mean()),
                # frozen tie-break: pred = int(mean p_AMD < 0.5) -> DME at
                # exactly 0.5 (argmax would give AMD)
                pred_override=int(p_amd.mean() < 0.5)))
    return rows


def eval_dense_reference(cls, vols: list[dict], fold: int) -> list[dict]:
    """Dense reference (protocol C1: 'dense reference', NEVER 'ceiling' /
    'upper bound'): mean-pool ALL scans. Sees all scans — information access
    stated wherever reported."""
    rows = []
    for v in vols:
        e = v["emb"]
        probs = pooled_probs(cls, e["emb"], range(e["n"]))
        rows.append(_baseline_row(
            "dense_reference", e["n"], v["volume_id"], fold, probs,
            e["label"], coverage_of(e["burden"], e["b_total"], range(e["n"])),
            e["n"], e["n"], e["n"]))
    return rows


def eval_matched_k_random(cls, vols_by_id: dict, traces: list[dict],
                          fold: int, seed: int = BASELINE_SEED,
                          draws: int = N_BASELINE_DRAWS) -> list[dict]:
    """Matched-K random (protocol §6): K matched per volume to the DRL arm's
    unique selections — per restart (frozen matched-K discipline: ONE
    default_rng(42) stream, volume_idx -> restart -> draw order; the A3
    discard draw is NOT consumed here — this evaluator's stream is its own;
    the coverage evaluator keeps the A2+A3 discipline). Per-restart draw
    expectations are restart-meaned to one volume row."""
    rng = np.random.default_rng(seed)
    by_volume: dict[int, list[dict]] = {}
    for t in traces:
        by_volume.setdefault(int(t["volume_idx"]), []).append(t)
    rows = []
    for volume_idx in sorted(by_volume):
        restarts = sorted(by_volume[volume_idx], key=lambda t: t["restart_id"])
        vid = restarts[0]["volume_id"]
        e = vols_by_id[vid]
        n, label, burden, b_total = (e["n"], e["label"], e["burden"],
                                     e["b_total"])
        p_amd_rs, correct_rs, cov_rs, k_rs = [], [], [], []
        for t in restarts:
            k = int(t["n_selected"])
            sel = np.stack([rng.choice(n, size=k, replace=False)
                            for _ in range(draws)])
            if k == 0:  # empty selection: documented placeholder convention
                p_amd_rs.append(EMPTY_POOL_SCORE)
                correct_rs.append(0.0)
                cov_rs.append(0.0 if b_total > 0 else float("nan"))
                k_rs.append(0.0)
                continue
            pooled = e["emb"][sel].mean(axis=1)
            probs = pooled_probs_batch(cls, pooled)
            p_amd_rs.append(float(probs[:, 0].mean()))
            correct_rs.append(float((probs.argmax(axis=1) == label)
                                    .astype(float).mean()))
            if b_total > 0:
                cov_rs.append(float(np.minimum(
                    1.0, burden[sel].sum(axis=1) / b_total).mean()))
            else:
                cov_rs.append(float("nan"))
            k_rs.append(float(k))
        covs_def = [c for c in cov_rs if not np.isnan(c)]
        rows.append({"method": "matched_k_random", "K": float(np.mean(k_rs)),
                     "volume_id": vid, "fold": fold, "true_label": label,
                     "score_p_amd": float(np.mean(p_amd_rs)),
                     "pred": int(np.mean(p_amd_rs) < 0.5),
                     "correct": float(np.mean(correct_rs)),
                     "coverage": float(np.mean(covs_def))
                     if covs_def else float("nan"),
                     "n_selected": float(np.mean(k_rs)),
                     "n_visited": float(np.mean(k_rs)),
                     "inspection_ratio": float(np.mean(k_rs)) / n})
    return rows


def eval_greedy_evidence_k(cls, vols_by_id: dict, traces: list[dict],
                           fold: int) -> list[dict]:
    """Greedy-evidence-K (protocol §6): rank scans by per-scan probe evidence
    (logp(y_true | z_i) - log(0.5), stable descending), take the top-K; K
    matched per volume to the DRL arm's unique selections, per restart
    (restart-meaned to one volume row, same as matched-K random).

    INFORMATION ACCESS (protocol §6 honesty): (a) evidence scoring sees ALL
    scans of the volume — no navigation, no acquisition cost; (b) the
    evidence direction uses the GROUND-TRUTH label, because the reward's
    clinical channel is true-class signed evidence. Non-deployable
    reference.
    """
    by_volume: dict[int, list[dict]] = {}
    for t in traces:
        by_volume.setdefault(int(t["volume_idx"]), []).append(t)
    rows = []
    for volume_idx in sorted(by_volume):
        restarts = sorted(by_volume[volume_idx], key=lambda t: t["restart_id"])
        vid = restarts[0]["volume_id"]
        e = vols_by_id[vid]
        ev = per_scan_evidence(cls, e["emb"], e["label"])
        p_rs, cov_rs, k_rs = [], [], []
        for t in restarts:
            k = int(t["n_selected"])
            k_rs.append(float(k))
            if k == 0:
                p_rs.append(None)
                cov_rs.append(0.0 if e["b_total"] > 0 else float("nan"))
                continue
            idx = np.argsort(-ev, kind="stable")[:k].tolist()
            p_rs.append(pooled_probs(cls, e["emb"], idx))
            cov_rs.append(coverage_of(e["burden"], e["b_total"], idx))
        valid_p = [p for p in p_rs if p is not None]
        mean_p = float(np.mean([p[0] for p in valid_p])) \
            if valid_p else EMPTY_POOL_SCORE
        covs_def = [c for c in cov_rs if not np.isnan(c)]
        if valid_p:
            pred_k = int(mean_p < 0.5)  # frozen tie-break: DME at exactly 0.5
            correct_k = float(pred_k == e["label"])
        else:
            # documented placeholder (frozen empty-set convention): a volume
            # with no selection has no prediction and counts as WRONG
            pred_k = 1 - int(e["label"])
            correct_k = 0.0
        rows.append({"method": "greedy_evidence_k",
                     "K": float(np.mean(k_rs)), "volume_id": vid,
                     "fold": fold, "true_label": e["label"],
                     "score_p_amd": mean_p,
                     "pred": pred_k,
                     "correct": correct_k,
                     "coverage": float(np.mean(covs_def))
                     if covs_def else float("nan"),
                     "n_selected": float(np.mean(k_rs)),
                     "n_visited": float(np.mean(k_rs)),
                     "inspection_ratio": float(np.mean(k_rs)) / e["n"]})
    return rows


# ============================================================ orchestration
def _refuse_overwrite(out_dir: Path, overwrite: bool) -> None:
    manifest = out_dir / "eval_manifest.json"
    if manifest.exists() and not overwrite:
        raise SystemExit(
            f"REFUSED: {manifest} already exists. Evaluation outputs are "
            "written exactly once; pass --overwrite to recompute (the old "
            "outputs are replaced wholesale, never edited).")


def evaluate_run(cfg: dict, fold: int, seed: int, checkpoint,
                 out_dir: Path, root: Path = V21_ROOT,
                 overwrite: bool = False, synthetic: bool = False,
                 run_label: str | None = None,
                 val_seed: int = VAL_SEED, restarts: int = RESTARTS,
                 data_root: Path = RESEARCH_DATA) -> dict:
    """Full fold evaluation of ONE run (config x seed x fold):
    traces -> volume predictions -> diagnostics (volume + episode
    conventions) -> navigation -> coverage vs matched-K random -> protocol
    §6 baselines. Writes traces.jsonl + run_metrics.json + eval_manifest.json
    into out_dir. Refuses to overwrite without overwrite=True (resumable:
    a complete manifest means the run is done).

    v21_finalization: `root` is the code/git-provenance root
    (v21_finalization); fold data is read from `data_root` (v21_research,
    read-only)."""
    out_dir = Path(out_dir)
    _refuse_overwrite(out_dir, overwrite)
    t0 = time.perf_counter()
    out_dir.mkdir(parents=True, exist_ok=True)

    clf = load_fold_classifier(fold, data_root)
    env = build_fold_env(cfg, fold, clf, data_root, split="val")
    n_volumes = len(env.df)
    agent = MaskedDQNAgent(seed=seed, **cfg["agent"])
    ckpt_meta = agent.load(checkpoint) if checkpoint is not None else {}
    agent.q.eval()
    for p in agent.q.parameters():
        p.requires_grad_(False)

    meta = {"config": cfg["name"], "seed": int(seed), "fold": int(fold)}
    traces = run_fold_traces(env, agent, val_seed=val_seed,
                             restarts=restarts, meta=meta)
    assert len(traces) == n_volumes * restarts
    traces_path = out_dir / "traces.jsonl"
    with open(traces_path, "w", encoding="utf-8") as f:
        for t in traces:
            f.write(json.dumps(t, default=_jsonable) + "\n")

    embs = load_fold_embeddings(env)
    vols_list = [{"volume_id": vid, "emb": e} for vid, e in embs.items()]
    vols = volume_predictions(traces)
    keys = np.array([v["volume_id"] for v in vols])  # volume-level resampling
    y = np.array([v["true_label"] for v in vols])
    # a volume with no valid diagnostic restart counts as WRONG (documented
    # placeholder; cannot occur with a probe attached — forced classification
    # at truncation always yields terminal probs)
    pred = np.array([v["volume_pred"] if v["volume_pred"] is not None
                     else 1 - v["true_label"] for v in vols])
    p_amd = np.array([v["mean_terminal_probs"][0]
                      if v["mean_terminal_probs"] is not None else
                      EMPTY_POOL_SCORE for v in vols])

    diag = diagnostic_metrics(y, pred, p_amd, keys)
    diag["per_volume"] = vols
    ep = episode_metrics(traces)
    nav = navigation_block(traces, embs,
                           masked_config=bool(cfg["env"].get("full_mask")))
    cov = coverage_matched_random_k(traces, embs)

    baseline_rows: list[dict] = []
    baseline_rows += eval_central1_and_uniform(clf, vols_list, fold)
    baseline_rows += eval_random_k(clf, vols_list, fold)
    baseline_rows += eval_dense_reference(clf, vols_list, fold)
    baseline_rows += eval_matched_k_random(clf, embs, traces, fold)
    baseline_rows += eval_greedy_evidence_k(clf, embs, traces, fold)

    baseline_block: dict[str, dict] = {}
    for r in baseline_rows:
        mk = r["method"] if r["method"] in (
            "central_1", "dense_reference", "matched_k_random",
            "greedy_evidence_k") else f"{r['method']}_K{r['K']}"
        baseline_block.setdefault(mk, []).append(r)
    baselines = {}
    for mk, rows in baseline_block.items():
        bcov = np.array([r["coverage"] for r in rows], dtype=float)
        cov_def = ~np.isnan(bcov)
        bkeys = np.array([r["volume_id"] for r in rows])
        baselines[mk] = {
            **pooled_rows_metrics(rows),
            "coverage_mean": float(bcov[cov_def].mean())
            if cov_def.any() else None,
            "coverage_ci95": clustered_boot_ci(
                bcov[cov_def], bkeys[cov_def]) if cov_def.any() else None,
            "coverage_n_defined": int(cov_def.sum()),
            "mean_n_selected": float(np.mean([r["n_selected"]
                                              for r in rows])),
            "mean_inspection_ratio": float(np.mean(
                [r["inspection_ratio"] for r in rows])),
            "per_volume": rows,
        }

    result = {
        "run": {"config": cfg["name"], "seed": int(seed), "fold": int(fold),
                "run_label": run_label,
                "synthetic": bool(synthetic),
                "checkpoint": str(checkpoint) if checkpoint else None,
                "checkpoint_meta": ckpt_meta},
        "schedule": {"val_seed": val_seed, "restarts": restarts},
        "n_volumes": n_volumes,
        "diagnostics_volume_headline": diag,
        "diagnostics_episode_secondary": ep,
        "navigation": nav,
        "coverage_vs_matched_k_random": cov,
        "baselines": baselines,
        "provenance": {
            "module": "src/eval_v21.py",
            "protocol": "reports/V21_PHASE01_PROTOCOL.md + addendum A1 §4",
            "conventions": {
                "headline_accuracy": "per-volume argmax of restart-meaned "
                                     "terminal probs (C5); per-episode "
                                     "accuracy reported alongside",
                "unit_of_analysis": "volume (Wilson n == n_volumes; "
                                    "clustered bootstrap resamples volumes)",
                "dense_reference": "mean-pool ALL scans; labeled 'dense "
                                   "reference', never ceiling (C1); sees "
                                   "all scans",
                "greedy_evidence_k": "per-scan evidence = logp(y_true|z) - "
                                     "log(0.5) (the reward's signal); sees "
                                     "ALL scans AND uses the ground-truth "
                                     "label — non-deployable reference",
                "matched_k_random": "K = DRL arm's unique selections per "
                                    "restart; seed 42, 1000 draws",
            },
        },
    }
    with open(out_dir / "run_metrics.json", "w", encoding="utf-8") as f:
        json.dump(result, f, indent=1, default=_jsonable)

    manifest = {
        "status": "complete",
        "config": cfg["name"], "seed": int(seed), "fold": int(fold),
        "synthetic": bool(synthetic),
        "git_head": git_head(root),
        "wall_sec": float(time.perf_counter() - t0),
        "checkpoint_md5": md5_of(checkpoint) if checkpoint else None,
        "probe_md5": md5_of(data_root / "data" / "probes" / f"fold{fold}" /
                            "classifier.pt"),
        "n_traces": len(traces),
        "outputs": ["traces.jsonl", "run_metrics.json"],
    }
    with open(out_dir / "eval_manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=1, default=_jsonable)
    return result


# ============================================================ OOF aggregation
def _collect_run_metrics(eval_root: Path) -> tuple[list[dict], list[str]]:
    """All completed per-run metrics under an eval root (skips incomplete
    runs — resumable aggregation — and runs whose manifest is marked
    synthetic, e.g. random-init smoke checkpoints, which must never
    contaminate campaign aggregates). Returns (runs, skipped_synthetic)."""
    out, skipped = [], []
    for d in sorted(Path(eval_root).iterdir()):
        m = d / "eval_manifest.json"
        r = d / "run_metrics.json"
        if d.is_dir() and m.exists() and r.exists():
            with open(m) as f:
                man = json.load(f)
            if man.get("status") != "complete":
                continue
            if man.get("synthetic"):
                skipped.append(d.name)
                continue
            with open(r) as f:
                out.append(json.load(f))
    return out, skipped


def _pooled_diagnostics(rows: list[dict]) -> dict:
    """Volume-level diagnostics over pooled per-volume rows (DRL arm rows
    built from volume_predictions, or baseline rows) — frozen dual
    convention, see pooled_rows_metrics."""
    return pooled_rows_metrics(rows)


def aggregate_oof(eval_root: Path, out_dir: Path | None = None,
                  overwrite: bool = False) -> dict:
    """Pooled out-of-fold aggregation across folds (protocol §8, A1 §4):
    83 labeled volumes when all 5 folds are present. Per (config, seed) and
    3-seed mean+-SD; comparison table M0-M3 vs baselines."""
    eval_root = Path(eval_root)
    runs, skipped_synthetic = _collect_run_metrics(eval_root)
    if not runs:
        raise SystemExit(f"no completed run evaluations under {eval_root}")

    # ---- DRL arms: pool per-volume predictions across folds ----
    arms: dict[tuple[str, int], list[dict]] = {}
    navs: dict[tuple[str, int], list[dict]] = {}
    covs: dict[tuple[str, int], list[dict]] = {}
    for r in runs:
        key = (r["run"]["config"], int(r["run"]["seed"]))
        per_vol = r["diagnostics_volume_headline"]["per_volume"]
        arms.setdefault(key, []).extend(
            [{**v, "fold": r["run"]["fold"],
              "score_p_amd": v["mean_terminal_probs"][0],
              "pred": v["volume_pred"]} for v in per_vol])
        navs.setdefault(key, []).append(r["navigation"])
        covs.setdefault(key, []).append(r["coverage_vs_matched_k_random"])

    arm_summary: dict[str, dict] = {}
    for (config, seed), rows in sorted(arms.items()):
        folds_present = sorted({r["fold"] for r in rows})
        diag = _pooled_diagnostics(rows)
        cov_rows = [v for c in covs[(config, seed)]
                    for v in c["per_volume"]]
        cov_defined = [v for v in cov_rows
                       if v["random_k_coverage_mean"] is not None]
        cov_keys = [f"{i}" for i, v in enumerate(cov_defined)]
        nav_pooled = {
            "n_episodes": sum(n["n_episodes"] for n in navs[(config, seed)]),
            "stop_rate": float(np.mean([n["stop_rate"]
                                        for n in navs[(config, seed)]])),
            "truncation_rate": float(np.mean(
                [n["truncation_rate"] for n in navs[(config, seed)]])),
            "premature_stop_share_of_episodes": float(np.mean(
                [n["premature_stop_share_of_episodes"]
                 for n in navs[(config, seed)]])),
            "duplicate_select_total": int(sum(
                n["structural_zero_checks"]["duplicate_select_total"]
                for n in navs[(config, seed)])),
            "invalid_stop_total": int(sum(
                n["structural_zero_checks"]["invalid_stop_total"]
                for n in navs[(config, seed)])),
            "aba_cycles_total": int(sum(n["aba_cycles_total"]
                                        for n in navs[(config, seed)])),
            "inspection_ratio_mean": float(np.mean(
                [n["inspection_ratio"]["mean"]
                 for n in navs[(config, seed)]])),
            "selection_ratio_mean": float(np.mean(
                [n["selection_ratio"]["mean"]
                 for n in navs[(config, seed)]])),
        }
        arm_summary.setdefault(config, {})[f"seed{seed}"] = {
            "folds_present": folds_present,
            "oof_complete": len(rows) == EXPECTED_OOF_VOLUMES
            and len(folds_present) == 5,
            "diagnostics_pooled_oof": diag,
            "navigation_pooled": nav_pooled,
            "coverage_pooled": {
                "coverage_mean": float(np.mean(
                    [v["coverage_mean"] for v in cov_rows])),
                "matched_k_random_bar": float(np.mean(
                    [v["random_k_coverage_mean"] for v in cov_defined]))
                if cov_defined else None,
                "paired_diff_mean": float(np.mean(
                    [v["paired_diff"] for v in cov_defined]))
                if cov_defined else None,
                "paired_diff_cluster_boot_ci95": clustered_boot_ci(
                    [v["paired_diff"] for v in cov_defined], cov_keys)
                if cov_defined else None,
                "n_volumes_defined": len(cov_defined),
            },
        }

    # ---- 3-seed mean+-SD per config ----
    seed_keys = ("accuracy", "balanced_accuracy", "sensitivity_amd_recall",
                 "specificity_dme_recall", "f1_macro", "roc_auc_amd_positive",
                 "ece", "brier_full_vector")
    three_seed = {}
    for config, per_seed in arm_summary.items():
        agg = {}
        for k in seed_keys:
            vals = [s["diagnostics_pooled_oof"][k]
                    for s in per_seed.values()
                    if s["diagnostics_pooled_oof"][k] is not None]
            agg[k] = {"mean": float(np.mean(vals)),
                      "sd": float(np.std(vals, ddof=1)) if len(vals) > 1
                      else 0.0,
                      "n_seeds": len(vals)} if vals else None
        for k in ("truncation_rate", "premature_stop_share_of_episodes",
                  "inspection_ratio_mean", "selection_ratio_mean"):
            vals = [s["navigation_pooled"][k] for s in per_seed.values()]
            agg[k] = {"mean": float(np.mean(vals)),
                      "sd": float(np.std(vals, ddof=1)) if len(vals) > 1
                      else 0.0,
                      "n_seeds": len(vals)}
        vals = [s["coverage_pooled"]["coverage_mean"]
                for s in per_seed.values()]
        diffs = [s["coverage_pooled"]["paired_diff_mean"]
                 for s in per_seed.values()
                 if s["coverage_pooled"]["paired_diff_mean"] is not None]
        agg["coverage_mean"] = {"mean": float(np.mean(vals)),
                                "sd": float(np.std(vals, ddof=1))
                                if len(vals) > 1 else 0.0,
                                "n_seeds": len(vals)}
        agg["coverage_paired_diff_vs_matched_k_random"] = {
            "mean": float(np.mean(diffs)) if diffs else None,
            "sd": float(np.std(diffs, ddof=1)) if len(diffs) > 1 else 0.0,
            "n_seeds": len(diffs)}
        three_seed[config] = agg

    # ---- baselines pooled across folds (config-independent ones taken from
    # the first run that has each fold; matched/evidence-K are per arm) ----
    baseline_pool: dict[str, dict[tuple, list]] = {}
    for r in runs:
        fold = r["run"]["fold"]
        for mk, blk in r["baselines"].items():
            if mk in ("matched_k_random", "greedy_evidence_k"):
                continue  # arm-matched baselines handled per arm below
            baseline_pool.setdefault(mk, {}).setdefault(fold, blk["per_volume"])
    baseline_summary = {}
    for mk, by_fold in sorted(baseline_pool.items()):
        rows = [row for f in sorted(by_fold) for row in by_fold[f]]
        baseline_summary[mk] = {
            "folds_present": sorted(by_fold),
            "oof_complete": len(rows) == EXPECTED_OOF_VOLUMES,
            "diagnostics_pooled_oof": _pooled_diagnostics(rows),
            "coverage_mean": float(np.nanmean(
                [row["coverage"] for row in rows])),
            "mean_n_selected": float(np.mean([row["n_selected"]
                                              for row in rows])),
        }

    # ---- arm-matched baselines (per config x seed, pooled across folds) ----
    for r in runs:
        config, seed = r["run"]["config"], int(r["run"]["seed"])
        for mk in ("matched_k_random", "greedy_evidence_k"):
            rows = r["baselines"][mk]["per_volume"]
            key = f"{mk}__{config}"
            arm_summary.setdefault(key, {}).setdefault(
                f"seed{seed}", {"rows": []})["rows"].extend(
                    [{**row, "fold": r["run"]["fold"]} for row in rows])
    for key in [k for k in list(arm_summary)
                if k.startswith(("matched_k_random__", "greedy_evidence_k__"))]:
        per_seed = arm_summary[key]
        for sk, blk in list(per_seed.items()):
            rows = blk.pop("rows")
            folds_present = sorted({row["fold"] for row in rows})
            blk.update({
                "folds_present": folds_present,
                "oof_complete": len(rows) == EXPECTED_OOF_VOLUMES,
                "diagnostics_pooled_oof": _pooled_diagnostics(rows),
                "coverage_mean": float(np.nanmean([row["coverage"]
                                                   for row in rows])),
                "mean_n_selected": float(np.mean([row["n_selected"]
                                                  for row in rows])),
            })

    out = {
        "label": "V2.1 Phase-1 pooled OOF evaluation (unit = volume; "
                 "83 labeled volumes across 5 folds when complete)",
        "eval_root": str(eval_root),
        "n_runs_included": len(runs),
        "runs_skipped_synthetic": skipped_synthetic,
        "runs_included": sorted({
            f"{r['run']['config']}__seed{r['run']['seed']}__fold"
            f"{r['run']['fold']}" for r in runs}),
        "arms_per_seed": arm_summary,
        "arms_3seed_mean_sd": three_seed,
        "baselines_pooled": baseline_summary,
        "generated_by": "src/eval_v21.py aggregate_oof",
        "git_head": git_head(),
    }
    if out_dir is not None:
        out_dir = Path(out_dir)
        target = out_dir / "aggregate_oof.json"
        if target.exists() and not overwrite:
            raise SystemExit(f"REFUSED: {target} exists; pass --overwrite")
        out_dir.mkdir(parents=True, exist_ok=True)
        with open(target, "w", encoding="utf-8") as f:
            json.dump(out, f, indent=1, default=_jsonable)
    return out
