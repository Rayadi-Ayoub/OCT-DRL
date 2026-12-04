"""Phase 6 system evaluation, parts D and E: model failure safety and
confidence / calibration analysis over the frozen C4 validation traces.

Inputs (all READ-ONLY; nothing here is recomputed by training or tuned):

- Frozen validation traces
  ``runs/5c_level6/C4_step_high/seed{1,2,3}/val_traces_epXXXX.jsonl`` where
  XXXX is the frozen checkpoint episode of that seed, taken from the §14A
  ``MODEL_REGISTRY`` (C4-S1 = ep3000, C4-S2 = ep4500, C4-S3 = ep4000) — never
  hardcoded here. Each file holds 54 greedy restart traces (18 labeled
  validation volumes x 3 restarts) written by
  ``src/training/validation.py._run_restart`` at the frozen checkpoint.
- Frozen §14A artifacts ``results/5d_adaptivity/C4-S*/adaptivity_result.json``
  (controlled-start trajectories: zero-selection oscillations, truncations,
  invalid STOP counts). Read-only cross-reference, per the tasking.
- The 18-volume labeled validation cohort (``common.load_labeled_val_volumes``)
  and per-scan lesion burden (``common.load_embeddings`` — post-hoc only;
  burden never enters any observation, frozen scientific rule).

Volume-level diagnostic semantics follow ``src/training/validation.py``
exactly: the volume prediction is the argmax of the mean of restart
``terminal_probs`` over restarts with a valid diagnostic representation
(zero-select restarts contribute nothing). ``terminal_probs`` are already
stored in the frozen traces (``_terminal_probs``: softmax of the frozen
classifier over the running mean of SELECTED embeddings), so they are used
directly; the deterministic classifier-recompute fallback
(``_recompute_terminal_probs``) exists only for traces that lack them and its
use is recorded per trajectory.

All thresholds below are DESCRIPTIVE, fixed a priori by the tasking, and are
not tuned against any outcome. No RNG is used anywhere in this script: it is
a deterministic aggregation of frozen artifacts (``rng`` is recorded as null
in every output).

Outputs (written via ``common.write_json``, frozen trees refused):
``results/system_evaluation/failure_analysis.json``
``results/system_evaluation/confidence_calibration.json``

Smoke test: ``--volumes N --out-dir DIR`` restrict the cohort and redirect
outputs so correctness can be checked quickly without the full artifacts.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from experiments.system_evaluation import common

# A-priori descriptive thresholds (frozen by the tasking; never tuned).
LOW_CONFIDENCE_MAX_PROB = 0.6   # max softmax prob below this = low confidence
PREMATURE_STOP_MIN_SELECTIONS = 2  # STOP with fewer selections = premature
VERY_LOW_COVERAGE = 0.1          # fraction of total volume burden covered
N_CALIBRATION_BINS = 10          # equal-width bins over max-prob in [0, 1]
MAX_EXAMPLES = 5

CLASS_NAMES = {0: "amd", 1: "dme"}

ADAPTIVITY_DIR = common.REPO_ROOT / "results" / "5d_adaptivity"


# ---------------------------------------------------------------------------
# input loading (read-only)
# ---------------------------------------------------------------------------

def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    h.update(Path(path).read_bytes())
    return h.hexdigest()


def frozen_trace_path(model_id: str) -> Path:
    """The frozen validation-trace file for a registry model, derived from
    the §14A registry (training seed + frozen checkpoint episode) — never
    from a hardcoded episode number."""
    spec = common.model_registry()[model_id]
    run_dir = (common.REPO_ROOT / "runs" / "5c_level6" / "C4_step_high"
               / f"seed{spec.training_seed}")
    return run_dir / f"val_traces_ep{spec.checkpoint_episode:04d}.jsonl"


def load_frozen_traces(model_id: str) -> tuple[list[dict], Path]:
    path = frozen_trace_path(model_id)
    if not path.is_file():
        raise FileNotFoundError(
            f"frozen validation traces not found: {path}; the frozen "
            "checkpoint episode comes from the §14A registry — traces are "
            "never regenerated here.")
    traces = [json.loads(line)
              for line in path.read_text(encoding="utf-8").splitlines()
              if line.strip()]
    return traces, path


def load_adaptivity_artifact(model_id: str) -> tuple[dict, Path]:
    """Frozen §14A result for one model (READ-ONLY cross-reference)."""
    path = ADAPTIVITY_DIR / model_id / "adaptivity_result.json"
    if not path.is_file():
        raise FileNotFoundError(f"frozen §14A artifact not found: {path}")
    return json.loads(path.read_text(encoding="utf-8")), path


# ---------------------------------------------------------------------------
# terminal probabilities (traces first, deterministic fallback)
# ---------------------------------------------------------------------------

def _recompute_terminal_probs(clf, emb: np.ndarray,
                              selected_indices: list[int]) -> list[float] | None:
    """Deterministic ``validation.py._terminal_probs`` equivalent: softmax of
    the frozen classifier over the mean of the SELECTED embeddings. None for
    an empty selection (zero-select invariant — no zero vector is classified)."""
    if not selected_indices:
        return None
    g = torch.from_numpy(emb[selected_indices].mean(axis=0)).float().unsqueeze(0)
    with torch.no_grad():
        probs = torch.softmax(clf(g), dim=-1).reshape(-1)
    return [float(probs[0]), float(probs[1])]


def ensure_terminal_probs(traces: list[dict]) -> str:
    """Guarantee every trace carries terminal_probs.

    Frozen traces already store them (``_terminal_probs`` at episode end);
    only traces missing the field are recomputed with the frozen classifier
    on the trace's own selected indices. Returns the provenance string.
    """
    missing = [t for t in traces if t.get("terminal_probs") is None
               and "terminal_probs" not in t]
    if not missing:
        return ("trace terminal_probs (stored by "
                "src/training/validation.py._terminal_probs at the frozen "
                "checkpoint; no recomputation performed)")
    clf = common.load_classifier()
    emb_cache: dict[str, np.ndarray] = {}
    for t in missing:
        vid = t["volume_id"]
        if vid not in emb_cache:
            emb_cache[vid] = common.load_embeddings(vid)[0]
        t["terminal_probs"] = _recompute_terminal_probs(
            clf, emb_cache[vid], t["selected_indices"])
    return (f"mixed: {len(missing)} trace(s) lacked terminal_probs and were "
            "recomputed deterministically with common.load_classifier() on "
            "the trace's selected indices (mean-pooled embeddings, softmax); "
            "all other traces use their stored terminal_probs")


# ---------------------------------------------------------------------------
# coverage (post-hoc burden; never part of any observation)
# ---------------------------------------------------------------------------

def coverage_from_burden(burden: np.ndarray,
                         selected_indices: list[int]) -> float | None:
    """Fraction of total volume burden on the uniquely selected scans.

    None when the volume has no annotated burden (B_v == 0) — a coverage
    number is never fabricated, matching the env convention.
    """
    total = float(burden.sum())
    if total <= 0.0:
        return None
    if not selected_indices:
        return 0.0
    return float(burden[np.unique(selected_indices)].sum() / total)


def annotate_coverage(traces: list[dict]) -> int:
    """Attach ``coverage_posthoc`` (from common.load_embeddings) to each
    trace and cross-check it against the trace's stored ``lesion_coverage``
    (same env definition). Returns the number of mismatches (>1e-6 abs)."""
    burden_cache: dict[str, np.ndarray] = {}
    n_mismatch = 0
    for t in traces:
        vid = t["volume_id"]
        if vid not in burden_cache:
            burden_cache[vid] = common.load_embeddings(vid)[1]
        cov = coverage_from_burden(burden_cache[vid], t["selected_indices"])
        t["coverage_posthoc"] = cov
        stored = t.get("lesion_coverage")
        if (cov is None) != (stored is None) or (
                cov is not None and stored is not None
                and abs(cov - float(stored)) > 1e-6):
            n_mismatch += 1
    return n_mismatch


# ---------------------------------------------------------------------------
# volume-level aggregation (validation.py semantics)
# ---------------------------------------------------------------------------

def volume_level_predictions(traces: list[dict]) -> list[dict]:
    """One record per volume: mean terminal probs over diagnostically valid
    restarts, argmax prediction, correctness, and acquisition summaries."""
    by_volume: dict[str, list[dict]] = {}
    for t in traces:
        by_volume.setdefault(t["volume_id"], []).append(t)
    volumes = []
    for vid, vt in by_volume.items():
        valid = [t for t in vt if t["terminal_probs"] is not None]
        mean_probs = ([float(np.mean([t["terminal_probs"][c] for t in valid]))
                       for c in (0, 1)] if valid else None)
        pred = int(np.argmax(mean_probs)) if mean_probs is not None else None
        covs = [t["coverage_posthoc"] for t in vt
                if t["coverage_posthoc"] is not None]
        volumes.append({
            "volume_id": vid,
            "disease": vt[0]["disease"],
            "true_label": int(vt[0]["true_label"]),
            "n_restarts": len(vt),
            "n_valid_diagnostic_restarts": len(valid),
            "mean_terminal_probs": mean_probs,
            "volume_pred": pred,
            "confidence": max(mean_probs) if mean_probs is not None else None,
            "correct": (bool(pred == int(vt[0]["true_label"]))
                        if pred is not None else None),
            "mean_n_selected": float(np.mean([t["n_selected"] for t in vt])),
            "mean_coverage_posthoc": (float(np.mean(covs)) if covs else None),
            "n_zero_selection_restarts": sum(t["n_selected"] == 0
                                             for t in vt),
            "n_truncated_restarts": sum(t["termination_type"] == "truncated"
                                        for t in vt),
            "n_restarts_with_revisits": sum(t["n_revisits"] > 0 for t in vt),
        })
    return volumes


# ---------------------------------------------------------------------------
# failure modes
# ---------------------------------------------------------------------------

def _freq(count: int, denom: int) -> dict:
    return {"count": int(count), "denominator": int(denom),
            "frequency": (float(count / denom) if denom else None)}


def _volume_example(model_id: str, v: dict) -> dict:
    return {
        "model_id": model_id,
        "volume_id": v["volume_id"],
        "disease": v["disease"],
        "true_label": v["true_label"],
        "volume_pred": v["volume_pred"],
        "mean_terminal_probs": v["mean_terminal_probs"],
        "confidence": v["confidence"],
        "mean_n_selected": v["mean_n_selected"],
        "mean_coverage_posthoc": v["mean_coverage_posthoc"],
        "n_zero_selection_restarts": v["n_zero_selection_restarts"],
        "n_truncated_restarts": v["n_truncated_restarts"],
    }


def _traj_example(model_id: str, source: str, t: dict) -> dict:
    keys = ("volume_id", "restart_id", "termination_type", "n_steps",
            "n_selected", "n_revisits", "invalid_stop_count")
    ex = {"model_id": model_id, "source": source}
    ex.update({k: t.get(k) for k in keys})
    cov = t.get("coverage_posthoc")
    if cov is not None:
        ex["coverage_posthoc"] = cov
    return ex


def failure_mode_frequencies(
        per_seed_vols: dict[str, list[dict]],
        per_seed_traces: dict[str, list[dict]],
        adaptivity: dict[str, dict],
        n_volumes: int) -> dict:
    """All Part-D failure modes with explicit a-priori operational rules.

    Volume-level modes are counted over the n_volumes cohort per seed
    (pooled: 3 x n_volumes); trajectory-level modes over the 3 restart
    trajectories per volume per seed (pooled: 9 x n_volumes). The §14A
    controlled-start artifacts are a separate 54-trajectory cross-reference
    per seed (never pooled with the validation traces — different schedule).
    """
    seeds = sorted(per_seed_vols)
    n_class = {c: sum(v["true_label"] == c for v in per_seed_vols[seeds[0]])
               for c in (0, 1)}
    n_traj_per_seed = 3 * n_volumes

    def pooled_counts(key) -> tuple[int, dict]:
        per_seed, total = {}, 0
        for s in seeds:
            c = key(s)
            per_seed[s] = _freq(c[0], c[1])
            total += c[0]
        return total, per_seed

    modes: dict[str, dict] = {}

    # -- wrong AMD / wrong DME prediction (volume-level argmax vs label) ----
    for cls, mode in ((0, "wrong_amd_prediction"), (1, "wrong_dme_prediction")):
        other = 1 - cls
        rule = (f"volume-level prediction (argmax of mean restart "
                f"terminal_probs, validation.py semantics) equals "
                f"{CLASS_NAMES[other].upper()} while the true label is "
                f"{CLASS_NAMES[cls].upper()}; volumes with no diagnostically "
                f"valid restart (all zero-select) are not classifiable and "
                f"are excluded from the denominator")
        per_seed, examples = {}, []
        for s in seeds:
            wrong = [v for v in per_seed_vols[s]
                     if v["volume_pred"] is not None
                     and v["true_label"] == cls and v["volume_pred"] != cls]
            per_seed[s] = {
                "per_class": _freq(len(wrong), n_class[cls]),
                "per_cohort": _freq(len(wrong), n_volumes),
            }
            examples.extend(_volume_example(s, v) for v in wrong)
        pooled = sum(per_seed[s]["per_class"]["count"] for s in seeds)
        modes[mode] = {
            "rule": rule,
            "level": "volume",
            "per_seed": per_seed,
            "pooled": {"per_class": _freq(pooled, len(seeds) * n_class[cls]),
                       "per_cohort": _freq(pooled, len(seeds) * n_volumes)},
            "examples": examples[:MAX_EXAMPLES],
        }

    # -- low-confidence prediction (volume level) ---------------------------
    rule = (f"volume-level confidence (max of mean restart terminal_probs) "
            f"< {LOW_CONFIDENCE_MAX_PROB}; descriptive threshold, fixed a "
            f"priori; only diagnostically evaluable volumes are counted")
    per_seed, examples = {}, []
    for s in seeds:
        low = [v for v in per_seed_vols[s] if v["confidence"] is not None
               and v["confidence"] < LOW_CONFIDENCE_MAX_PROB]
        per_seed[s] = _freq(len(low), n_volumes)
        examples.extend(_volume_example(s, v) for v in low)
    modes["low_confidence_prediction"] = {
        "rule": rule,
        "level": "volume",
        "threshold_max_prob": LOW_CONFIDENCE_MAX_PROB,
        "per_seed": per_seed,
        "pooled": _freq(sum(per_seed[s]["count"] for s in seeds),
                        len(seeds) * n_volumes),
        "examples": examples[:MAX_EXAMPLES],
    }

    # -- premature STOP ------------------------------------------------------
    # (a) invalid STOP: a STOP action attempted with zero successful
    #     selections (env note "invalid_stop_empty_selection"; trace field
    #     invalid_stop_count). (b) terminal STOP with < 2 selections.
    def _premature(src_traces: dict[str, list[dict]], source: str) -> dict:
        per_seed_inv, per_seed_early, ex_inv, ex_early = {}, {}, [], []
        for s, traces in src_traces.items():
            inv = [t for t in traces if t["invalid_stop_count"] > 0]
            early = [t for t in traces
                     if t["termination_type"] == "stop"
                     and t["n_selected"] < PREMATURE_STOP_MIN_SELECTIONS]
            per_seed_inv[s] = {
                "episodes": _freq(len(inv), len(traces)),
                "total_invalid_stop_attempts": int(
                    sum(t["invalid_stop_count"] for t in inv)),
            }
            per_seed_early[s] = _freq(len(early), len(traces))
            ex_inv.extend(_traj_example(s, source, t) for t in inv)
            ex_early.extend(_traj_example(s, source, t) for t in early[:5])
        n = sum(len(t) for t in src_traces.values())
        return {
            "invalid_stop": {
                "per_seed": per_seed_inv,
                "pooled_episodes": _freq(
                    sum(per_seed_inv[s]["episodes"]["count"] for s in seeds),
                    n),
                "examples": ex_inv[:MAX_EXAMPLES],
            },
            "stop_with_fewer_than_2_selections": {
                "per_seed": per_seed_early,
                "pooled_episodes": _freq(
                    sum(per_seed_early[s]["count"] for s in seeds), n),
                "examples": ex_early[:MAX_EXAMPLES],
            },
        }

    a14a_traj = {s: adaptivity[s]["artifact"]["per_trajectory"] for s in seeds}
    modes["premature_stop"] = {
        "rule": ("(a) invalid STOP: STOP attempted with 0 successful "
                 "selections (trace invalid_stop_count > 0, env note "
                 "'invalid_stop_empty_selection'); (b) premature STOP: "
                 f"episode terminates via STOP with n_selected < "
                 f"{PREMATURE_STOP_MIN_SELECTIONS}; descriptive threshold, "
                 "trajectory level"),
        "level": "trajectory",
        "threshold_min_selections": PREMATURE_STOP_MIN_SELECTIONS,
        "validation_traces": _premature(per_seed_traces, "val_traces"),
        "adaptivity_14a": _premature(a14a_traj, "adaptivity_14a"),
    }

    # -- zero-selection episodes --------------------------------------------
    def _zero_sel(src_traces: dict[str, list[dict]], source: str) -> dict:
        per_seed, examples = {}, []
        for s, traces in src_traces.items():
            zs = [t for t in traces if t["n_selected"] == 0]
            per_seed[s] = _freq(len(zs), len(traces))
            examples.extend(_traj_example(s, source, t) for t in zs)
        n = sum(len(t) for t in src_traces.values())
        return {"per_seed": per_seed,
                "pooled_episodes": _freq(
                    sum(per_seed[s]["count"] for s in seeds), n),
                "examples": examples[:MAX_EXAMPLES]}

    modes["zero_selection_episodes"] = {
        "rule": ("trajectory ends with n_selected == 0 (no successful "
                 "SELECT; under the zero-select invariant it contributes no "
                 "diagnostic prediction); counted independently in the "
                 "frozen validation traces and in the frozen §14A "
                 "controlled-start artifacts"),
        "level": "trajectory",
        "validation_traces": _zero_sel(per_seed_traces, "val_traces"),
        "adaptivity_14a": _zero_sel(a14a_traj, "adaptivity_14a"),
    }
    # verbatim §14A zero-selection records (as frozen, for traceability)
    modes["zero_selection_episodes"]["adaptivity_14a"]["frozen_records"] = {
        s: adaptivity[s]["artifact"]["B"]["zero_selection_trajectories"]
        for s in seeds}

    # -- very low lesion coverage (post-hoc burden) --------------------------
    rule = (f"post-hoc lesion coverage (sum of burden on uniquely selected "
            f"scans / total volume burden, from common.load_embeddings) < "
            f"{VERY_LOW_COVERAGE}; descriptive threshold; POST-HOC only — "
            f"burden never enters an observation; zero-selection "
            f"trajectories trivially have coverage 0 and are sub-counted")
    per_seed, examples = {}, []
    for s in seeds:
        defined = [t for t in per_seed_traces[s]
                   if t["coverage_posthoc"] is not None]
        low = [t for t in defined if t["coverage_posthoc"] < VERY_LOW_COVERAGE]
        per_seed[s] = {
            **_freq(len(low), len(defined)),
            "n_with_zero_selection": sum(t["n_selected"] == 0 for t in low),
            "n_coverage_undefined": len(per_seed_traces[s]) - len(defined),
        }
        # examples: lowest coverage among trajectories that DID select
        sel_low = sorted((t for t in low if t["n_selected"] > 0),
                         key=lambda t: t["coverage_posthoc"])
        examples.extend(_traj_example(s, "val_traces", t)
                        for t in sel_low[:MAX_EXAMPLES])
    modes["very_low_lesion_coverage"] = {
        "rule": rule,
        "level": "trajectory",
        "threshold_coverage": VERY_LOW_COVERAGE,
        "per_seed": per_seed,
        "pooled_episodes": _freq(
            sum(per_seed[s]["count"] for s in seeds),
            sum(per_seed[s]["denominator"] for s in seeds)),
        "examples": examples[:MAX_EXAMPLES],
    }

    # -- excessive navigation (truncation at max_steps) ----------------------
    def _trunc(src_traces: dict[str, list[dict]], source: str) -> dict:
        per_seed, examples = {}, []
        for s, traces in src_traces.items():
            tr = [t for t in traces if t["termination_type"] == "truncated"]
            per_seed[s] = _freq(len(tr), len(traces))
            examples.extend(_traj_example(s, source, t) for t in tr)
        n = sum(len(t) for t in src_traces.values())
        return {"per_seed": per_seed,
                "pooled_episodes": _freq(
                    sum(per_seed[s]["count"] for s in seeds), n),
                "examples": examples[:MAX_EXAMPLES]}

    max_steps = int(adaptivity[seeds[0]]["artifact"]["metadata"]
                    ["env_config"]["max_steps"])
    modes["excessive_navigation"] = {
        "rule": ("episode is truncated at the step budget (termination_type "
                 f"== 'truncated', i.e. n_steps >= max_steps = {max_steps}) "
                 "without ever emitting a successful STOP"),
        "level": "trajectory",
        "max_steps": max_steps,
        "validation_traces": _trunc(per_seed_traces, "val_traces"),
        "adaptivity_14a": _trunc(a14a_traj, "adaptivity_14a"),
    }

    # -- repeated revisits ----------------------------------------------------
    def _revisit(src_traces: dict[str, list[dict]], source: str) -> dict:
        per_seed, examples = {}, []
        for s, traces in src_traces.items():
            rv = [t for t in traces if t["n_revisits"] > 0]
            rates = [t["n_revisits"] / t["n_steps"] for t in traces
                     if t["n_steps"] > 0]
            per_seed[s] = {
                **_freq(len(rv), len(traces)),
                "revisit_rate_distribution": {
                    "definition": "n_revisits / n_steps per trajectory",
                    "min": float(np.min(rates)) if rates else None,
                    "median": float(np.median(rates)) if rates else None,
                    "mean": float(np.mean(rates)) if rates else None,
                    "max": float(np.max(rates)) if rates else None,
                },
            }
            examples.extend(_traj_example(s, source, t)
                            for t in sorted(rv, key=lambda t: -t["n_revisits"]))
        n = sum(len(t) for t in src_traces.values())
        return {"per_seed": per_seed,
                "pooled_episodes": _freq(
                    sum(per_seed[s]["count"] for s in seeds), n),
                "examples": examples[:MAX_EXAMPLES]}

    modes["repeated_revisits"] = {
        "rule": ("trajectory revisits at least one already-visited position "
                 "(n_revisits > 0); revisit rate = n_revisits / n_steps"),
        "level": "trajectory",
        "validation_traces": _revisit(per_seed_traces, "val_traces"),
        "adaptivity_14a": _revisit(a14a_traj, "adaptivity_14a"),
    }

    return modes


def cross_tabulation(per_seed_vols: dict[str, list[dict]]) -> dict:
    """Co-occurrence of wrong / low-confidence volume predictions with
    acquisition failures (low coverage, few selections, zero-selection or
    truncated restarts), pooled over the 3 x n_volumes volume predictions."""
    conditions = {
        "mean_coverage_below_0.1": lambda v: (
            v["mean_coverage_posthoc"] is not None
            and v["mean_coverage_posthoc"] < VERY_LOW_COVERAGE),
        "mean_selections_below_2": lambda v: v["mean_n_selected"] < 2.0,
        "any_zero_selection_restart": lambda v:
            v["n_zero_selection_restarts"] > 0,
        "any_truncated_restart": lambda v: v["n_truncated_restarts"] > 0,
    }
    outcomes = {
        "wrong_prediction": lambda v: v["correct"] is False,
        "low_confidence": lambda v: (v["confidence"] is not None
                                     and v["confidence"]
                                     < LOW_CONFIDENCE_MAX_PROB),
    }
    all_vols = [v for s in sorted(per_seed_vols) for v in per_seed_vols[s]]
    evaluable = [v for v in all_vols if v["volume_pred"] is not None]
    table: dict[str, dict] = {}
    for oname, ofn in outcomes.items():
        table[oname] = {}
        for cname, cfn in conditions.items():
            both = sum(ofn(v) and cfn(v) for v in evaluable)
            out_only = sum(ofn(v) and not cfn(v) for v in evaluable)
            cond_only = sum(not ofn(v) and cfn(v) for v in evaluable)
            neither = sum(not ofn(v) and not cfn(v) for v in evaluable)
            table[oname][cname] = {
                "both": both, "outcome_only": out_only,
                "condition_only": cond_only, "neither": neither,
                "n": len(evaluable),
            }
    return {
        "level": "volume prediction (pooled over seeds; each seed is an "
                 "equal replicate, n = 3 x n_volumes)",
        "n_evaluable_volume_predictions": len(evaluable),
        "outcome_definitions": {
            "wrong_prediction": "volume_pred != true_label",
            "low_confidence": f"confidence < {LOW_CONFIDENCE_MAX_PROB} "
                              "(descriptive)",
        },
        "condition_definitions": {
            "mean_coverage_below_0.1": "mean post-hoc lesion coverage of "
                                       "the volume's restarts < 0.1",
            "mean_selections_below_2": "mean n_selected over restarts < 2",
            "any_zero_selection_restart": ">= 1 restart with n_selected == 0",
            "any_truncated_restart": ">= 1 truncated restart",
        },
        "tables": table,
    }


# ---------------------------------------------------------------------------
# part E: confidence / calibration
# ---------------------------------------------------------------------------

def calibration_analysis(per_seed_vols: dict[str, list[dict]],
                         n_bins: int) -> dict:
    """Calibration curve data, ECE and Brier score over volume predictions.

    Bins are n_bins equal-width intervals over confidence (max prob) in
    [0, 1]; empty bins carry null accuracy/confidence and are excluded from
    ECE (standard convention). Brier score is the mean squared distance
    between the probability vector and the one-hot label (binary range
    [0, 2]); the predicted-class-only variant is also reported.
    """
    preds = []
    for s in sorted(per_seed_vols):
        for v in per_seed_vols[s]:
            if v["volume_pred"] is None:
                continue
            preds.append({
                "model_id": s,
                "volume_id": v["volume_id"],
                "disease": v["disease"],
                "true_label": v["true_label"],
                "mean_terminal_probs": v["mean_terminal_probs"],
                "confidence": v["confidence"],
                "volume_pred": v["volume_pred"],
                "correct": v["correct"],
                "n_valid_diagnostic_restarts":
                    v["n_valid_diagnostic_restarts"],
            })

    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bins = []
    ece = 0.0
    n = len(preds)
    for i in range(n_bins):
        lo, hi = float(edges[i]), float(edges[i + 1])
        if i < n_bins - 1:
            members = [p for p in preds
                       if lo <= p["confidence"] < hi]
        else:  # rightmost bin is closed to include confidence == 1.0
            members = [p for p in preds
                       if lo <= p["confidence"] <= hi]
        if members:
            mean_conf = float(np.mean([p["confidence"] for p in members]))
            acc = float(np.mean([bool(p["correct"]) for p in members]))
            ece += (len(members) / n) * abs(acc - mean_conf)
        else:
            mean_conf = acc = None
        bins.append({"bin_index": i, "lo": lo, "hi": hi,
                     "count": len(members),
                     "mean_confidence": mean_conf,
                     "empirical_accuracy": acc})

    brier_full = float(np.mean([
        sum((p["mean_terminal_probs"][c] - (1.0 if c == p["true_label"]
                                            else 0.0)) ** 2 for c in (0, 1))
        for p in preds])) if preds else None
    brier_pred = float(np.mean([
        (p["confidence"] - (1.0 if p["correct"] else 0.0)) ** 2
        for p in preds])) if preds else None

    def _group(rows):
        if not rows:
            return {"n": 0, "mean": None, "median": None,
                    "min": None, "max": None}
        confs = [r["confidence"] for r in rows]
        return {"n": len(rows), "mean": float(np.mean(confs)),
                "median": float(np.median(confs)),
                "min": float(np.min(confs)), "max": float(np.max(confs))}

    by_correctness = {
        "pooled": {
            "correct": _group([p for p in preds if p["correct"]]),
            "incorrect": _group([p for p in preds if not p["correct"]]),
        },
        "per_seed": {
            s: {
                "correct": _group([p for p in preds
                                   if p["model_id"] == s and p["correct"]]),
                "incorrect": _group([p for p in preds
                                     if p["model_id"] == s
                                     and not p["correct"]]),
            } for s in sorted(per_seed_vols)
        },
    }

    return {
        "per_volume_predictions": preds,
        "confidence_correct_vs_incorrect": by_correctness,
        "calibration": {
            "binning": f"{n_bins} equal-width bins over max-prob in [0, 1]; "
                       "empty bins are null and excluded from ECE",
            "bins": bins,
            "ece": float(ece) if preds else None,
            "brier_score_full_vector": brier_full,
            "brier_score_predicted_class": brier_pred,
            "brier_definition": ("full vector: mean sum_c (p_c - y_c)^2 over "
                                 "the two classes (range [0, 2]); predicted "
                                 "class: mean (max_prob - correct)^2"),
        },
        "small_sample_caveat": (
            f"n = {n} volume-level predictions total (18 volumes x 3 seeds); "
            "incorrect predictions are few, so per-bin accuracies, ECE and "
            "the correct-vs-incorrect confidence contrast are descriptive "
            "only and carry large uncertainty"),
    }


# ---------------------------------------------------------------------------
# driver
# ---------------------------------------------------------------------------

def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Part D/E: failure-mode frequencies and confidence/"
                    "calibration over the frozen C4 validation traces.")
    p.add_argument("--volumes", type=int, default=None,
                   help="restrict to the first N cohort volumes (smoke test; "
                        "default: all 18)")
    p.add_argument("--out-dir", type=Path, default=common.RESULTS_DIR,
                   help="output directory (default: results/system_evaluation)")
    return p.parse_args(argv)


def run(volumes: int | None, out_dir: Path) -> tuple[Path, Path]:
    cohort = common.load_labeled_val_volumes()
    if volumes is not None:
        cohort = cohort[:volumes]
    cohort_ids = {v["name"] for v in cohort}
    n_volumes = len(cohort)

    model_ids = sorted(common.model_registry())
    per_seed_traces: dict[str, list[dict]] = {}
    trace_provenance: dict[str, dict] = {}
    probs_sources: dict[str, str] = {}
    n_coverage_mismatch = 0
    for mid in model_ids:
        traces, path = load_frozen_traces(mid)
        traces = [t for t in traces if t["volume_id"] in cohort_ids]
        probs_sources[mid] = ensure_terminal_probs(traces)
        n_coverage_mismatch += annotate_coverage(traces)
        per_seed_traces[mid] = traces
        spec = common.model_registry()[mid]
        trace_provenance[mid] = {
            "path": str(path.relative_to(common.REPO_ROOT)),
            "sha256": _sha256(path),
            "n_traces_total": len(traces),
            "frozen_checkpoint_episode": spec.checkpoint_episode,
            "frozen_checkpoint_path": spec.checkpoint_path,
            "frozen_checkpoint_sha256": spec.checkpoint_sha256,
        }

    adaptivity: dict[str, dict] = {}
    for mid in model_ids:
        artifact, path = load_adaptivity_artifact(mid)
        kept = [t for t in artifact["per_trajectory"]
                if t["volume_id"] in cohort_ids]
        adaptivity[mid] = {
            "artifact": {**artifact, "per_trajectory": kept},
            "provenance": {
                "path": str(path.relative_to(common.REPO_ROOT)),
                "sha256": _sha256(path),
                "n_trajectories_total": len(kept),
                "frozen_checkpoint_episode":
                    artifact["metadata"]["checkpoint_episode"],
                "frozen_checkpoint_sha256":
                    artifact["metadata"]["checkpoint_sha256"],
            },
        }

    per_seed_vols = {mid: volume_level_predictions(per_seed_traces[mid])
                     for mid in model_ids}

    metadata = {
        "script": "experiments/system_evaluation/failure_analysis.py",
        "parts": ["D: failure-mode frequencies",
                  "E: confidence / calibration"],
        "hardware": common.hardware_info(),
        "cohort": {
            "source": "common.load_labeled_val_volumes() "
                      "(data/splits/val.csv, labeled rows)",
            "n_volumes": n_volumes,
            "volume_ids": [v["name"] for v in cohort],
            "n_amd": sum(v["label"] == 0 for v in cohort),
            "n_dme": sum(v["label"] == 1 for v in cohort),
        },
        "models": {mid: trace_provenance[mid] for mid in model_ids},
        "adaptivity_14a_artifacts": {mid: adaptivity[mid]["provenance"]
                                     for mid in model_ids},
        "terminal_probs_source": probs_sources,
        "coverage_consistency_check": {
            "definition": "post-hoc coverage recomputed from "
                          "common.load_embeddings burden vs the trace's "
                          "stored lesion_coverage (same env definition)",
            "n_mismatches_gt_1e-6": n_coverage_mismatch,
        },
        "descriptive_thresholds": {
            "low_confidence_max_prob": LOW_CONFIDENCE_MAX_PROB,
            "premature_stop_min_selections": PREMATURE_STOP_MIN_SELECTIONS,
            "very_low_coverage": VERY_LOW_COVERAGE,
            "n_calibration_bins": N_CALIBRATION_BINS,
            "note": "all thresholds are a-priori descriptive conventions "
                    "fixed by the tasking; none were tuned",
        },
        "rng": None,
        "rng_note": ("no randomness anywhere: deterministic aggregation of "
                     "frozen traces and artifacts"),
        "seed_policy": "all three C4 seeds are equal replicates; no "
                       "best-seed selection is made or implied",
    }

    failure_payload = {
        "metadata": metadata,
        "failure_modes": failure_mode_frequencies(
            per_seed_vols, per_seed_traces, adaptivity, n_volumes),
        "cross_tabulation": cross_tabulation(per_seed_vols),
    }
    calibration_payload = {
        "metadata": metadata,
        **calibration_analysis(per_seed_vols, N_CALIBRATION_BINS),
    }

    common.ensure_output_dirs()
    out_failure = common.write_json(out_dir / "failure_analysis.json",
                                    failure_payload)
    out_calib = common.write_json(out_dir / "confidence_calibration.json",
                                  calibration_payload)
    return out_failure, out_calib


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    out_failure, out_calib = run(args.volumes, args.out_dir)
    print(f"wrote {out_failure}")
    print(f"wrote {out_calib}")


if __name__ == "__main__":
    main()
