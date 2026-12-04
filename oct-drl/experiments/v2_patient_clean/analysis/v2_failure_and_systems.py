"""V2 (patient-clean) failure + systems re-evaluation — VALIDATION-ONLY.

Phases M/N (partial, validation arms) for the FROZEN V2 system:

  * probe:   checkpoints/v2/classifier.pt (MD5-pinned, verified on load via
             train_rl_v2.load_frozen_classifier — a mismatch refuses to run);
  * agents:  runs/v2_patient_clean/R12_lesion5_ptrunc2_gamma099/seed{0,1,2}/
             checkpoints/agent_final.pt (Dueling Double DQN, Reward-V3 R12);
  * data:    data/embeddings_v2 + data/splits/v2/val.csv (18 labeled
             validation volumes). test.csv is NEVER read (refused by name).

Adapts the Phase-6 machinery (experiments/system_evaluation/) to V2:
``common.hardware_info`` / ``common.latency_stats`` / ``common.synchronize``
are imported directly; failure-mode thresholds, cross-tabulation and ECE /
Brier conventions mirror failure_analysis.py; the latency component split
(A embedding load / B env init+reset / C navigation / D classifier / E total)
mirrors latency_eval.py; the robustness protocol (encoder reproduction check
first, re-encoded-clean reference, controlled starts 0.25/0.50/0.75 with
reset seeds 4501/4502/4503, Jaccard / action-sequence / confidence-shift
comparisons) mirrors robustness_eval.py. All V2 outputs go to
results/v2_patient_clean/systems/ only.

Parts
-----
failure     Frozen val traces ep5000 (3 seeds x 54 restarts): wrong
            AMD/DME predictions, premature STOP, zero-selection, very low
            coverage, truncations, revisit-heavy episodes, oscillation
            detection (the V2 immediate-reversal mask is advisory +
            enforced by the masked greedy policy — did oscillation
            survive?), wrong-vs-low-coverage cross-tab, confidence of
            correct vs incorrect predictions, ECE (10 bins) + Brier on the
            54 volume predictions (3 seeds x 18 volumes).
latency     Per-volume end-to-end latency of the frozen R12 agents (greedy
            masked episode, reset seed 4502, start N//2, 10 warmup + 30
            measured runs per (method, volume) — fewer than Phase-6's 50,
            stated as a deviation) with the A-E component split, plus the
            full_volume and central_k references recomputed on V2
            embeddings (K cost-matched to the mean n_selected of the frozen
            R12 traces, pooled over the three equal seeds).
robustness  Robustness-lite: gaussian_noise sigma=5 only (the worst V1
            condition). FIRST verifies encoder reproduction: re-encode one
            unperturbed volume with the V2 checkpoint encoder
            (checkpoints/v2/classifier.pt['encoder']) and require
            max abs diff vs the stored embeddings_v2 < 1e-3 — no robustness
            numbers are produced on a mismatched pipeline. Then runs the
            three frozen seeds' controlled-start episodes on clean
            re-encoded / gaussian_noise:5 / stored embeddings and reports
            accuracy, Jaccard-vs-clean, trajectory divergence, stopping-
            position and confidence shifts.

Run as::

    PYTHONPATH=. ../../../tools/tools/python.exe \
        experiments/v2_patient_clean/analysis/v2_failure_and_systems.py \
        --part all

Smoke test (fast correctness check, NOT a measurement)::

    PYTHONPATH=. ../../../tools/tools/python.exe \
        experiments/v2_patient_clean/analysis/v2_failure_and_systems.py \
        --part all --volumes 2 --runs 2 --warmup 1 --out-dir /tmp/v2_sys_smoke
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from experiments.system_evaluation import common
from experiments.v2_patient_clean.train_rl_v2 import (
    DQN_HYPERPARAMS, EXPECTED_CLASSIFIER_MD5, MaskedDQNAgent,
    _episode_probs, _greedy_masked_action, load_frozen_classifier)
from src.env.oct_navigation_env_v2 import OCTNavigationEnvV2
from src.evaluation.adaptivity_analysis import build_controlled_schedule
from src.models.encoder import BScanEncoder, encode_volume

REPO = Path(__file__).resolve().parents[3]
V2_EMB_DIR = REPO / "data" / "embeddings_v2"
V2_PROCESSED_DIR = REPO / "data" / "processed"   # raw uint8 volumes (shared)
V2_VAL_CSV = REPO / "data" / "splits" / "v2" / "val.csv"
V2_CLASSIFIER_PATH = REPO / "checkpoints" / "v2" / "classifier.pt"
R12_RUN_DIR = (REPO / "runs" / "v2_patient_clean"
               / "R12_lesion5_ptrunc2_gamma099")
OUT_DIR = REPO / "results" / "v2_patient_clean" / "systems"

SEEDS = (0, 1, 2)
TRACE_EPISODE = 5000

# Frozen Reward-V3 R12 environment configuration (runs/.../run_config.json).
R12_ENV_KWARGS = {"w_clinical": 1.0, "w_lesion": 5.0, "beta": 0.05,
                  "step_cost": 0.01, "revisit_pen": 0.05, "w_term_q": 1.0,
                  "kappa": 0.03, "trunc_pen": 2.0, "invalid_pen": 0.05}
R12_MAX_STEPS = 64
R12_AGENT_GAMMA = 0.99          # env PBRS gamma == agent discount (frozen)

# A-priori descriptive thresholds (frozen by the tasking; never tuned) —
# identical values to the Phase-6 failure analysis.
LOW_CONFIDENCE_MAX_PROB = 0.6
PREMATURE_STOP_MIN_SELECTIONS = 2
VERY_LOW_COVERAGE = 0.1
N_CALIBRATION_BINS = 10
MAX_EXAMPLES = 5
OSCILLATION_MIN_CYCLES = 4      # sustained short-period positional cycles
OSCILLATION_PERIODS = (2, 3, 4, 5, 6, 7, 8)

# Latency protocol (deviation from Phase-6: 30 measured runs instead of 50).
LATENCY_WARMUP_RUNS = 10
LATENCY_MEASURED_RUNS = 30
LATENCY_DRL_RESET_SEED = 4502   # == controlled middle stratum (start N//2)

# Robustness protocol.
ROBUSTNESS_PERTURB_SEED = 2026  # same convention as the V1 evaluation
ROBUSTNESS_SIGMA = 5.0          # worst V1 condition (gaussian_noise:5)
ROBUSTNESS_BATCH_SIZE = 64
REPRODUCTION_THRESHOLD = 1e-3

CLASS_NAMES = {0: "amd", 1: "dme"}


# ---------------------------------------------------------------------------
# guards / small helpers
# ---------------------------------------------------------------------------

def _refuse_test(path_like) -> None:
    if "test" in Path(path_like).name.lower():
        raise SystemExit(f"REFUSED: TEST split is sealed ({path_like}).")


def _sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _out_path(path: Path) -> Path:
    """Outputs live only under results/v2_patient_clean/ (or an explicit
    smoke --out-dir outside the repo results tree)."""
    p = Path(path).resolve()
    allowed = (REPO / "results" / "v2_patient_clean").resolve()
    if p != allowed and allowed not in p.parents and \
            (REPO / "results").resolve() in p.parents:
        raise ValueError(f"refusing to write outside results/v2_patient_clean: {p}")
    return common.safe_output_path(p)


def _write_json(path: Path, payload: dict) -> Path:
    return common.write_json(_out_path(path), payload)


def _write_csv(path: Path, fieldnames: list[str], rows: list[dict]) -> Path:
    return common.write_csv(_out_path(path), fieldnames, rows)


def _freq(count: int, denom: int) -> dict:
    return {"count": int(count), "denominator": int(denom),
            "frequency": (float(count / denom) if denom else None)}


def _mean(vals) -> float | None:
    vals = [v for v in vals if v is not None]
    return float(np.mean(vals)) if vals else None


# ---------------------------------------------------------------------------
# V2 frozen-artifact loading
# ---------------------------------------------------------------------------

def load_v2_val_cohort() -> list[dict]:
    """The 18 labeled V2 validation volumes (env convention df[df.labeled]),
    in CSV order."""
    _refuse_test(V2_VAL_CSV)
    if V2_VAL_CSV.name != "val.csv":
        raise ValueError(f"validation-only: expected val.csv, got {V2_VAL_CSV}")
    df = pd.read_csv(V2_VAL_CSV)
    df = df[df["labeled"].astype(bool)].reset_index(drop=True)
    cols = ["name", "disease", "n_slices", "case_id", "eye_id", "label"]
    return df[cols].to_dict("records")


def load_v2_embeddings(volume_id: str):
    """(emb float32 (N,512), burden float32 (N,)) from data/embeddings_v2.
    Burden is POST-HOC evaluation information only."""
    d = torch.load(V2_EMB_DIR / f"{volume_id}.emb.pt", weights_only=True)
    return (d["emb"].numpy().astype(np.float32, copy=False),
            d["burden"].numpy().astype(np.float32, copy=False))


def load_v2_classifier():
    """MD5-pinned frozen V2 probe (raises on hash mismatch)."""
    clf, md5 = load_frozen_classifier(V2_CLASSIFIER_PATH, "cpu")
    assert md5 == EXPECTED_CLASSIFIER_MD5
    return clf, md5


def make_v2_env(emb_dir: Path, classifier) -> OCTNavigationEnvV2:
    """Frozen R12 environment on the validation split."""
    return OCTNavigationEnvV2(emb_dir, V2_VAL_CSV, classifier=classifier,
                              random_start=True, device="cpu",
                              max_steps=R12_MAX_STEPS, gamma=R12_AGENT_GAMMA,
                              **R12_ENV_KWARGS)


def load_r12_agents(state_dim: int) -> tuple[dict, dict]:
    """Load the three frozen R12 seeds (equal replicates; no best seed).

    Verifies each checkpoint's recorded provenance (config name, episode,
    pinned classifier MD5) before use. Returns (agents, provenance)."""
    agents, provenance = {}, {}
    for seed in SEEDS:
        ckpt_path = R12_RUN_DIR / f"seed{seed}" / "checkpoints" / "agent_final.pt"
        if not ckpt_path.is_file():
            raise FileNotFoundError(f"frozen R12 checkpoint not found: {ckpt_path}")
        agent = MaskedDQNAgent(state_dim, device="cpu", gamma=R12_AGENT_GAMMA,
                               double=True, dueling=True, seed=seed,
                               **DQN_HYPERPARAMS)
        meta = agent.load(ckpt_path)
        if meta.get("config_name") != "R12_lesion5_ptrunc2_gamma099":
            raise RuntimeError(f"{ckpt_path}: unexpected config {meta.get('config_name')}")
        if meta.get("classifier_md5") != EXPECTED_CLASSIFIER_MD5:
            raise RuntimeError(f"{ckpt_path}: classifier MD5 mismatch in meta")
        if int(meta.get("episodes", -1)) != TRACE_EPISODE:
            raise RuntimeError(f"{ckpt_path}: expected {TRACE_EPISODE} episodes")
        agent.q.eval()
        for p in agent.q.parameters():
            p.requires_grad_(False)
        agents[f"R12_seed{seed}"] = agent
        provenance[f"R12_seed{seed}"] = {
            "checkpoint_path": str(ckpt_path.relative_to(REPO)),
            "checkpoint_sha256": _sha256(ckpt_path),
            "training_seed": seed,
            "episodes": int(meta.get("episodes")),
            "classifier_md5": meta.get("classifier_md5"),
        }
    return agents, provenance


def load_frozen_traces(seed: int) -> tuple[list[dict], Path]:
    path = R12_RUN_DIR / f"seed{seed}" / f"val_traces_ep{TRACE_EPISODE:04d}.jsonl"
    if not path.is_file():
        raise FileNotFoundError(f"frozen validation traces not found: {path}")
    traces = [json.loads(line)
              for line in path.read_text(encoding="utf-8").splitlines()
              if line.strip()]
    return traces, path


# ---------------------------------------------------------------------------
# part 1: FAILURE ANALYSIS (deterministic aggregation; no RNG)
# ---------------------------------------------------------------------------

def coverage_from_burden(burden: np.ndarray, selected_indices) -> float | None:
    """Post-hoc lesion coverage; None when B_v == 0 (never fabricated)."""
    total = float(burden.sum())
    if total <= 0.0:
        return None
    if not selected_indices:
        return 0.0
    return float(burden[np.unique(selected_indices)].sum() / total)


def annotate_coverage(traces: list[dict]) -> int:
    """Attach coverage_posthoc from embeddings_v2 burden; cross-check the
    trace's stored lesion_coverage. Returns mismatch count (>1e-6)."""
    cache: dict[str, np.ndarray] = {}
    n_mismatch = 0
    for t in traces:
        vid = t["volume_id"]
        if vid not in cache:
            cache[vid] = load_v2_embeddings(vid)[1]
        cov = coverage_from_burden(cache[vid], t["selected_indices"])
        t["coverage_posthoc"] = cov
        stored = t.get("lesion_coverage")
        if (cov is None) != (stored is None) or (
                cov is not None and stored is not None
                and abs(cov - float(stored)) > 1e-6):
            n_mismatch += 1
    return n_mismatch


def volume_level_predictions(traces: list[dict]) -> list[dict]:
    """One record per volume: mean restart terminal_probs -> argmax
    (validation.py semantics; V2: truncated restarts contribute their FORCED
    classification, so the diagnostic denominator is inherently preserved —
    including zero-selection truncations, whose forced zero-pool prediction
    IS the episode's outcome)."""
    by_volume: dict[str, list[dict]] = {}
    for t in traces:
        by_volume.setdefault(t["volume_id"], []).append(t)
    volumes = []
    for vid, vt in sorted(by_volume.items()):
        valid = [t for t in vt if t.get("terminal_probs") is not None]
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
            "mean_coverage_posthoc": _mean(covs),
            "n_zero_selection_restarts": sum(t["n_selected"] == 0 for t in vt),
            "n_truncated_restarts": sum(t["termination_type"] == "truncated"
                                        for t in vt),
            "n_restarts_with_revisits": sum(t["n_revisits"] > 0 for t in vt),
        })
    return volumes


def _volume_example(model_id: str, v: dict) -> dict:
    return {k: v[k] for k in ("volume_id", "disease", "true_label",
                              "volume_pred", "mean_terminal_probs",
                              "confidence", "mean_n_selected",
                              "mean_coverage_posthoc",
                              "n_zero_selection_restarts",
                              "n_truncated_restarts")} | {"model_id": model_id}


def _traj_example(model_id: str, t: dict) -> dict:
    keys = ("volume_id", "restart_id", "termination_type", "n_steps",
            "n_selected", "n_revisits", "invalid_stop_count",
            "n_mask_blocked_steps")
    ex = {"model_id": model_id}
    ex.update({k: t.get(k) for k in keys})
    if t.get("coverage_posthoc") is not None:
        ex["coverage_posthoc"] = t["coverage_posthoc"]
    return ex


# ---- oscillation detection -------------------------------------------------

def detect_oscillation(positions: list[int], period: int) -> dict:
    """Longest run of a repeated period-``period`` positional cycle.

    A run starting at i is the maximal window positions[i:j] consistent with
    a single length-``period`` pattern containing >= 2 distinct positions
    (a constant pattern is standing still, not oscillation; boundary-clipped
    non-moves therefore never count). cycles = (run_len - 1) // period:
    the number of completed round trips through the pattern. For period 2
    (the immediate reversal the V2 mask targets) a masked greedy policy
    cannot produce even one cycle — any occurrence would be a masking bug.
    """
    pos = [int(p) for p in positions]
    n = len(pos)
    best = {"cycles": 0, "run_len": 0, "start": None, "pattern": None}
    for i in range(n):
        pat = pos[i:i + period]
        if len(pat) < period or len(set(pat)) < 2:
            continue
        j = i + period
        while j < n and pos[j] == pat[(j - i) % period]:
            j += 1
        run_len = j - i
        cycles = (run_len - 1) // period
        if cycles > best["cycles"]:
            best = {"cycles": cycles, "run_len": run_len, "start": i,
                    "pattern": pat}
    return best


def oscillation_analysis(per_seed_traces: dict[str, list[dict]]) -> dict:
    """Immediate-reversal (period-2) and short-period (3-8) oscillation over
    the visited-position sequences, plus mask-activity statistics."""
    per_seed, worst = {}, None
    for s in sorted(per_seed_traces):
        rows = []
        mask_blocked = []
        for t in per_seed_traces[s]:
            # V2 traces: visited_indices starts with the reset position.
            positions = [int(p) for p in t["visited_indices"]]
            per_period = {p: detect_oscillation(positions, p)
                          for p in OSCILLATION_PERIODS}
            flag = {p: d["cycles"] >= OSCILLATION_MIN_CYCLES
                    for p, d in per_period.items()}
            rows.append({"trace": t, "per_period": per_period, "flag": flag})
            mask_blocked.append(int(t.get("n_mask_blocked_steps", 0)))
            for p, d in per_period.items():
                if d["cycles"] >= OSCILLATION_MIN_CYCLES and (
                        worst is None or d["cycles"] > worst["cycles"]):
                    worst = {"model_id": s, "volume_id": t["volume_id"],
                             "restart_id": t["restart_id"],
                             "period": p, "cycles": d["cycles"],
                             "run_len": d["run_len"],
                             "pattern": d["pattern"],
                             "start_in_sequence": d["start"],
                             "n_steps": t["n_steps"],
                             "termination_type": t["termination_type"],
                             "visited_indices": t["visited_indices"]}
        per_seed[s] = {
            "episodes_with_immediate_reversal_cycles_ge_4": _freq(
                sum(r["flag"][2] for r in rows), len(rows)),
            "episodes_with_any_short_period_cycles_ge_4": _freq(
                sum(any(r["flag"][p] for p in OSCILLATION_PERIODS)
                    for r in rows), len(rows)),
            "per_period_episode_counts": {str(p): _freq(
                sum(r["flag"][p] for r in rows), len(rows))
                for p in OSCILLATION_PERIODS},
            "mask_blocked_steps": {
                "total": int(sum(mask_blocked)),
                "mean_per_episode": float(np.mean(mask_blocked)),
                "episodes_with_any_mask_block": _freq(
                    sum(m > 0 for m in mask_blocked), len(rows)),
            },
        }
    return {
        "rule": (f"maximal run of a repeated period-p positional cycle in "
                 f"visited_indices, p in {OSCILLATION_PERIODS}; an episode "
                 f"flags when cycles = (run_len - 1) // p >= "
                 f"{OSCILLATION_MIN_CYCLES}. Period 2 is the immediate "
                 f"reversal the V2 advisory action mask (amendment 7) "
                 f"targets; the frozen validation policy is greedy MASKED, "
                 f"so period-2 cycles are mechanically impossible unless the "
                 f"mask failed. n_mask_blocked_steps records how often the "
                 f"mask actually withheld a reversal action."),
        "level": "trajectory",
        "min_cycles": OSCILLATION_MIN_CYCLES,
        "per_seed": per_seed,
        "worst_example": worst,
        "verdict": None,  # filled by caller after inspection
    }


# ---- failure-mode frequencies ----------------------------------------------

def failure_modes(per_seed_vols: dict[str, list[dict]],
                  per_seed_traces: dict[str, list[dict]],
                  n_volumes: int) -> dict:
    seeds = sorted(per_seed_vols)
    n_class = {c: sum(v["true_label"] == c for v in per_seed_vols[seeds[0]])
               for c in (0, 1)}
    modes: dict[str, dict] = {}

    # -- wrong AMD / wrong DME prediction (volume level) ---------------------
    for cls, mode in ((0, "wrong_amd_prediction"), (1, "wrong_dme_prediction")):
        other = 1 - cls
        per_seed, examples = {}, []
        for s in seeds:
            wrong = [v for v in per_seed_vols[s]
                     if v["volume_pred"] is not None
                     and v["true_label"] == cls and v["volume_pred"] != cls]
            per_seed[s] = {"per_class": _freq(len(wrong), n_class[cls]),
                           "per_cohort": _freq(len(wrong), n_volumes),
                           "volume_ids": [v["volume_id"] for v in wrong]}
            examples.extend(_volume_example(s, v) for v in wrong)
        pooled = sum(per_seed[s]["per_class"]["count"] for s in seeds)
        modes[mode] = {
            "rule": (f"volume-level prediction (argmax of mean restart "
                     f"terminal_probs) equals {CLASS_NAMES[other].upper()} "
                     f"while the true label is {CLASS_NAMES[cls].upper()}"),
            "level": "volume",
            "per_seed": per_seed,
            "pooled": {"per_class": _freq(pooled, len(seeds) * n_class[cls]),
                       "per_cohort": _freq(pooled, len(seeds) * n_volumes)},
            "examples": examples[:MAX_EXAMPLES],
        }

    # -- low-confidence prediction (volume level) ----------------------------
    per_seed, examples = {}, []
    for s in seeds:
        low = [v for v in per_seed_vols[s] if v["confidence"] is not None
               and v["confidence"] < LOW_CONFIDENCE_MAX_PROB]
        per_seed[s] = {**_freq(len(low), n_volumes),
                       "volume_ids": [v["volume_id"] for v in low]}
        examples.extend(_volume_example(s, v) for v in low)
    modes["low_confidence_prediction"] = {
        "rule": (f"volume-level confidence (max of mean restart "
                 f"terminal_probs) < {LOW_CONFIDENCE_MAX_PROB}"),
        "level": "volume",
        "threshold_max_prob": LOW_CONFIDENCE_MAX_PROB,
        "per_seed": per_seed,
        "pooled": _freq(sum(per_seed[s]["count"] for s in seeds),
                        len(seeds) * n_volumes),
        "examples": examples[:MAX_EXAMPLES],
    }

    # -- premature STOP --------------------------------------------------------
    per_seed_inv, per_seed_early, ex_inv, ex_early = {}, {}, [], []
    for s in seeds:
        traces = per_seed_traces[s]
        inv = [t for t in traces if t["invalid_stop_count"] > 0]
        early = [t for t in traces
                 if t["termination_type"] == "stop"
                 and t["n_selected"] < PREMATURE_STOP_MIN_SELECTIONS]
        per_seed_inv[s] = {
            "episodes": _freq(len(inv), len(traces)),
            "total_invalid_stop_attempts": int(
                sum(t["invalid_stop_count"] for t in inv)),
        }
        per_seed_early[s] = {**_freq(len(early), len(traces)),
                             "volume_ids": sorted(
                                 {t["volume_id"] for t in early})}
        ex_inv.extend(_traj_example(s, t) for t in inv)
        ex_early.extend(_traj_example(s, t) for t in early[:5])
    n_traj = sum(len(per_seed_traces[s]) for s in seeds)
    modes["premature_stop"] = {
        "rule": ("(a) invalid STOP: STOP attempted with 0 selections "
                 "(invalid_stop_count > 0); (b) terminal STOP with "
                 f"n_selected < {PREMATURE_STOP_MIN_SELECTIONS}"),
        "level": "trajectory",
        "threshold_min_selections": PREMATURE_STOP_MIN_SELECTIONS,
        "invalid_stop": {
            "per_seed": per_seed_inv,
            "pooled_episodes": _freq(
                sum(per_seed_inv[s]["episodes"]["count"] for s in seeds),
                n_traj),
            "examples": ex_inv[:MAX_EXAMPLES],
        },
        "stop_with_fewer_than_2_selections": {
            "per_seed": per_seed_early,
            "pooled_episodes": _freq(
                sum(per_seed_early[s]["count"] for s in seeds), n_traj),
            "examples": ex_early[:MAX_EXAMPLES],
        },
    }

    # -- zero-selection episodes ----------------------------------------------
    per_seed, examples = {}, []
    for s in seeds:
        zs = [t for t in per_seed_traces[s] if t["n_selected"] == 0]
        per_seed[s] = {**_freq(len(zs), len(per_seed_traces[s])),
                       "volume_ids": sorted({t["volume_id"] for t in zs})}
        examples.extend(_traj_example(s, t) for t in zs)
    modes["zero_selection_episodes"] = {
        "rule": ("trajectory ends with n_selected == 0. NOTE the V2 "
                 "difference from V1: a zero-selection truncation still "
                 "produces a FORCED zero-pool classification (amendment 6) "
                 "that enters the diagnostic denominator — the episode "
                 "failed to gather evidence and that IS the outcome."),
        "level": "trajectory",
        "per_seed": per_seed,
        "pooled_episodes": _freq(sum(per_seed[s]["count"] for s in seeds),
                                 n_traj),
        "examples": examples[:MAX_EXAMPLES],
    }

    # -- very low lesion coverage ----------------------------------------------
    per_seed, examples = {}, []
    for s in seeds:
        defined = [t for t in per_seed_traces[s]
                   if t["coverage_posthoc"] is not None]
        low = [t for t in defined if t["coverage_posthoc"] < VERY_LOW_COVERAGE]
        per_seed[s] = {
            **_freq(len(low), len(defined)),
            "n_with_zero_selection": sum(t["n_selected"] == 0 for t in low),
            "n_coverage_undefined": len(per_seed_traces[s]) - len(defined),
            "volume_ids": sorted({t["volume_id"] for t in low}),
        }
        sel_low = sorted((t for t in low if t["n_selected"] > 0),
                         key=lambda t: t["coverage_posthoc"])
        examples.extend(_traj_example(s, t) for t in sel_low[:MAX_EXAMPLES])
    modes["very_low_lesion_coverage"] = {
        "rule": (f"post-hoc lesion coverage < {VERY_LOW_COVERAGE}; POST-HOC "
                 f"only — burden never enters an observation"),
        "level": "trajectory",
        "threshold_coverage": VERY_LOW_COVERAGE,
        "per_seed": per_seed,
        "pooled_episodes": _freq(
            sum(per_seed[s]["count"] for s in seeds),
            sum(per_seed[s]["denominator"] for s in seeds)),
        "examples": examples[:MAX_EXAMPLES],
    }

    # -- excessive navigation (truncation at max_steps) ------------------------
    per_seed, examples = {}, []
    for s in seeds:
        tr = [t for t in per_seed_traces[s]
              if t["termination_type"] == "truncated"]
        per_seed[s] = {**_freq(len(tr), len(per_seed_traces[s])),
                       "volume_ids": sorted({t["volume_id"] for t in tr})}
        examples.extend(_traj_example(s, t) for t in tr)
    modes["excessive_navigation"] = {
        "rule": ("episode truncated at the step budget (termination_type == "
                 f"'truncated', n_steps >= max_steps = {R12_MAX_STEPS}) "
                 "without a successful STOP"),
        "level": "trajectory",
        "max_steps": R12_MAX_STEPS,
        "per_seed": per_seed,
        "pooled_episodes": _freq(sum(per_seed[s]["count"] for s in seeds),
                                 n_traj),
        "examples": examples[:MAX_EXAMPLES],
    }

    # -- repeated revisits -------------------------------------------------------
    per_seed, examples = {}, []
    for s in seeds:
        traces = per_seed_traces[s]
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
        examples.extend(_traj_example(s, t)
                        for t in sorted(rv, key=lambda t: -t["n_revisits"]))
    modes["repeated_revisits"] = {
        "rule": ("trajectory revisits at least one already-visited position "
                 "(n_revisits > 0); revisit rate = n_revisits / n_steps. "
                 "'Revisit-heavy' is reported as the rate distribution — no "
                 "hard threshold is set beyond > 0."),
        "level": "trajectory",
        "per_seed": per_seed,
        "pooled_episodes": _freq(sum(per_seed[s]["count"] for s in seeds),
                                 n_traj),
        "examples": examples[:MAX_EXAMPLES],
    }

    return modes


def cross_tabulation(per_seed_vols: dict[str, list[dict]]) -> dict:
    """Co-occurrence of wrong / low-confidence volume predictions with
    acquisition failures, pooled over the 3 x 18 volume predictions."""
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
            table[oname][cname] = {
                "both": sum(ofn(v) and cfn(v) for v in evaluable),
                "outcome_only": sum(ofn(v) and not cfn(v) for v in evaluable),
                "condition_only": sum(not ofn(v) and cfn(v) for v in evaluable),
                "neither": sum(not ofn(v) and not cfn(v) for v in evaluable),
                "n": len(evaluable),
            }
    return {
        "level": "volume prediction (pooled over seeds; each seed is an "
                 "equal replicate, n = 3 x 18)",
        "n_evaluable_volume_predictions": len(evaluable),
        "outcome_definitions": {
            "wrong_prediction": "volume_pred != true_label",
            "low_confidence": f"confidence < {LOW_CONFIDENCE_MAX_PROB}",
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


def calibration_analysis(per_seed_vols: dict[str, list[dict]],
                         n_bins: int) -> dict:
    """Confidence of correct vs incorrect predictions, ECE (equal-width bins
    over max-prob) and Brier scores over the 3 x 18 volume predictions —
    Phase-6 conventions, small-n caveat attached."""
    preds = []
    for s in sorted(per_seed_vols):
        for v in per_seed_vols[s]:
            if v["volume_pred"] is None:
                continue
            preds.append({"model_id": s, **{k: v[k] for k in (
                "volume_id", "disease", "true_label", "mean_terminal_probs",
                "confidence", "volume_pred", "correct",
                "n_valid_diagnostic_restarts")}})

    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bins, ece, n = [], 0.0, len(preds)
    for i in range(n_bins):
        lo, hi = float(edges[i]), float(edges[i + 1])
        if i < n_bins - 1:
            members = [p for p in preds if lo <= p["confidence"] < hi]
        else:  # rightmost bin is closed to include confidence == 1.0
            members = [p for p in preds if lo <= p["confidence"] <= hi]
        if members:
            mean_conf = float(np.mean([p["confidence"] for p in members]))
            acc = float(np.mean([bool(p["correct"]) for p in members]))
            ece += (len(members) / n) * abs(acc - mean_conf)
        else:
            mean_conf = acc = None
        bins.append({"bin_index": i, "lo": lo, "hi": hi,
                     "count": len(members), "mean_confidence": mean_conf,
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

    return {
        "per_volume_predictions": preds,
        "confidence_correct_vs_incorrect": {
            "pooled": {
                "correct": _group([p for p in preds if p["correct"]]),
                "incorrect": _group([p for p in preds if not p["correct"]]),
            },
            "per_seed": {s: {
                "correct": _group([p for p in preds
                                   if p["model_id"] == s and p["correct"]]),
                "incorrect": _group([p for p in preds
                                     if p["model_id"] == s
                                     and not p["correct"]]),
            } for s in sorted(per_seed_vols)},
        },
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


def run_failure(out_dir: Path, n_volumes: int | None) -> dict:
    cohort = load_v2_val_cohort()
    if n_volumes is not None:
        cohort = cohort[:n_volumes]
    cohort_ids = {v["name"] for v in cohort}
    nv = len(cohort)

    per_seed_traces, trace_prov, n_cov_mismatch = {}, {}, 0
    for seed in SEEDS:
        traces, path = load_frozen_traces(seed)
        traces = [t for t in traces if t["volume_id"] in cohort_ids]
        n_cov_mismatch += annotate_coverage(traces)
        per_seed_traces[f"R12_seed{seed}"] = traces
        trace_prov[f"R12_seed{seed}"] = {
            "path": str(path.relative_to(REPO)),
            "sha256": _sha256(path),
            "n_traces": len(traces),
            "frozen_checkpoint_episode": TRACE_EPISODE,
        }

    per_seed_vols = {s: volume_level_predictions(t)
                     for s, t in per_seed_traces.items()}
    osc = oscillation_analysis(per_seed_traces)
    n_traces_total = sum(len(t) for t in per_seed_traces.values())
    p2_total = sum(osc["per_seed"][s][
        "episodes_with_immediate_reversal_cycles_ge_4"]["count"]
        for s in osc["per_seed"])
    any_total = sum(osc["per_seed"][s][
        "episodes_with_any_short_period_cycles_ge_4"]["count"]
        for s in osc["per_seed"])
    if p2_total == 0:
        p2_note = ("the advisory reversal mask, enforced by the masked "
                   "greedy policy, eliminated the V1 2-cycle pathology")
    else:
        p2_note = (f"{p2_total} episode(s) still show a period-2 cycle: the "
                   "mask is bypassed when a SELECT (including a duplicate "
                   "SELECT) is interleaved between the two moves — SELECT "
                   "does not move but resets prev_pos, so the return move is "
                   "no longer an 'immediate' reversal (mechanism verified on "
                   "the flagged trace: alternating -32/+32 moves with SELECTs "
                   "in between)")
    osc["verdict"] = (
        f"period-2 (immediate-reversal) episodes with >= "
        f"{OSCILLATION_MIN_CYCLES} cycles: {p2_total}/{n_traces_total} — "
        f"{p2_note}; short-period (3-8) cycles >= {OSCILLATION_MIN_CYCLES}: "
        f"{any_total}/{n_traces_total} (see worst_example; the worst is a "
        f"boundary-clip-assisted loop, e.g. positions [0, 32, 31] where "
        f"-32 from 31 clips to 0 — legal non-reversal moves, not maskable).")

    metadata = {
        "label": "VALIDATION-ONLY (V2 patient-clean; test split sealed and "
                 "never read)",
        "script": "experiments/v2_patient_clean/analysis/"
                  "v2_failure_and_systems.py",
        "part": "failure analysis on frozen val_traces_ep5000",
        "hardware": common.hardware_info(),
        "cohort": {
            "source": "data/splits/v2/val.csv labeled rows",
            "n_volumes": nv,
            "volume_ids": [v["name"] for v in cohort],
            "n_amd": sum(v["label"] == 0 for v in cohort),
            "n_dme": sum(v["label"] == 1 for v in cohort),
        },
        "traces": trace_prov,
        "frozen_system": {
            "config": "R12_lesion5_ptrunc2_gamma099 (Reward V3)",
            "env_kwargs": R12_ENV_KWARGS,
            "max_steps": R12_MAX_STEPS,
            "agent": "Dueling Double DQN, gamma 0.99, masked greedy eval",
            "classifier_md5": EXPECTED_CLASSIFIER_MD5,
        },
        "coverage_consistency_check": {
            "definition": "post-hoc coverage recomputed from "
                          "data/embeddings_v2 burden vs the trace's stored "
                          "lesion_coverage (same env definition)",
            "n_mismatches_gt_1e-6": n_cov_mismatch,
        },
        "descriptive_thresholds": {
            "low_confidence_max_prob": LOW_CONFIDENCE_MAX_PROB,
            "premature_stop_min_selections": PREMATURE_STOP_MIN_SELECTIONS,
            "very_low_coverage": VERY_LOW_COVERAGE,
            "n_calibration_bins": N_CALIBRATION_BINS,
            "oscillation_min_cycles": OSCILLATION_MIN_CYCLES,
            "note": "a-priori descriptive conventions; none were tuned",
        },
        "rng": None,
        "rng_note": "no randomness: deterministic aggregation of frozen traces",
        "seed_policy": "all three R12 seeds are equal replicates; no "
                       "best-seed selection is made or implied",
    }
    payload = {
        "metadata": metadata,
        "failure_modes": failure_modes(per_seed_vols, per_seed_traces, nv),
        "oscillation": osc,
        "cross_tabulation": cross_tabulation(per_seed_vols),
        **calibration_analysis(per_seed_vols, N_CALIBRATION_BINS),
        "deferred_to_post_unseal": ("full Phase-N treatment incl. the test "
                                    "cohort belongs to the final evaluation "
                                    "after unsealing"),
    }
    _write_json(out_dir / "failure_analysis_v2.json", payload)

    csv_rows = []
    for s, traces in per_seed_traces.items():
        for t in traces:
            csv_rows.append({
                "model_id": s, "volume_id": t["volume_id"],
                "disease": t["disease"], "true_label": t["true_label"],
                "restart_id": t["restart_id"],
                "termination_type": t["termination_type"],
                "n_steps": t["n_steps"], "n_selected": t["n_selected"],
                "n_unique_visited": t["n_unique_visited"],
                "n_revisits": t["n_revisits"],
                "invalid_stop_count": t["invalid_stop_count"],
                "n_mask_blocked_steps": t["n_mask_blocked_steps"],
                "coverage_posthoc": t["coverage_posthoc"],
                "terminal_pred": t.get("terminal_pred"),
                "terminal_prob_0": (t["terminal_probs"][0]
                                    if t.get("terminal_probs") else None),
                "terminal_prob_1": (t["terminal_probs"][1]
                                    if t.get("terminal_probs") else None),
                "restart_correct": (int(t["terminal_pred"] == t["true_label"])
                                    if t.get("terminal_pred") is not None
                                    else None),
            })
    _write_csv(out_dir / "failure_traces_v2.csv", list(csv_rows[0]), csv_rows)
    return payload


# ---------------------------------------------------------------------------
# part 2: LATENCY
# ---------------------------------------------------------------------------

def _ms(t0: float) -> float:
    common.synchronize()
    return (time.perf_counter() - t0) * 1e3


def _tic() -> float:
    common.synchronize()
    return time.perf_counter()


def latency_k_per_volume() -> dict[str, int]:
    """Cost-matching K per volume: ceil(mean n_selected over ALL frozen R12
    ep5000 restart traces of that volume, pooled over the three equal seeds
    — never a single-seed choice); fallback K=1."""
    per_volume: dict[str, list[int]] = {}
    for seed in SEEDS:
        traces, _ = load_frozen_traces(seed)
        for t in traces:
            per_volume.setdefault(t["volume_id"], []).append(
                int(t["n_selected"]))
    return {v: max(1, int(math.ceil(float(np.mean(ks)))))
            for v, ks in per_volume.items()}


@torch.no_grad()
def _classify_pooled(clf, emb: np.ndarray, idxs) -> list[float]:
    z = torch.from_numpy(np.asarray(emb[list(idxs)], dtype=np.float32))
    probs = torch.softmax(clf(z), dim=-1).reshape(-1)
    return [float(probs[0]), float(probs[1])]


def _central_k_indices(n: int, k: int) -> np.ndarray:
    k = max(1, min(int(k), int(n)))
    start = min(max(0, n // 2 - k // 2), n - k)
    return np.arange(start, start + k)


def _run_embedding_method(method: str, clf, volume_id: str, n: int,
                          k: int) -> dict:
    t_total = _tic()
    t0 = _tic()
    emb, _ = load_v2_embeddings(volume_id)          # A: embedding load
    emb_ms = _ms(t0)
    idxs = np.arange(n) if method == "full_volume" \
        else _central_k_indices(n, k)
    t0 = _tic()
    _classify_pooled(clf, emb, idxs)                # D: pool + classify
    cls_ms = _ms(t0)
    return {"visited_scans": int(len(idxs)), "selected_scans": int(len(idxs)),
            "total_latency_ms": _ms(t_total), "navigation_latency_ms": None,
            "classifier_latency_ms": cls_ms, "embedding_latency_ms": emb_ms,
            "n_decisions": None, "_termination": None}


@torch.no_grad()
def _run_drl_episode(agent, clf, volume_id: str, volume_idx: int, n: int
                     ) -> dict:
    """One measured frozen greedy MASKED episode (components A-E)."""
    t_total = _tic()
    t0 = _tic()                                     # A: embedding load
    torch.load(V2_EMB_DIR / f"{volume_id}.emb.pt", weights_only=True)
    emb_ms = _ms(t0)

    t0 = _tic()                                     # B: env init + reset
    env = make_v2_env(V2_EMB_DIR, clf)
    state, _ = env.reset(seed=LATENCY_DRL_RESET_SEED,
                         options={"volume_idx": int(volume_idx),
                                  "start_pos": int(n) // 2})
    reset_ms = _ms(t0)

    t0 = _tic()                                     # C: navigation
    while True:
        action = _greedy_masked_action(agent, state, env.action_mask())
        state, _, terminated, truncated, _ = env.step(action)
        if terminated or truncated:
            break
    nav_ms = _ms(t0)

    if len(env.selected) > 0:                       # D: terminal probs
        t0 = _tic()
        _classify_pooled(clf, env.z, env.selected)
        cls_ms = _ms(t0)
    else:
        # zero-select truncation: the forced classification of the zero pool
        # already happened inside the final env.step (part of C); a fresh
        # pooled forward on the empty selection is undefined (None, never 0)
        cls_ms = None
    return {"visited_scans": int(len(env.unique_visited)),
            "selected_scans": int(len(env.selected)),
            "total_latency_ms": _ms(t_total),
            "navigation_latency_ms": nav_ms,
            "classifier_latency_ms": cls_ms,
            "embedding_latency_ms": emb_ms + reset_ms,
            "_emb_pure_ms": emb_ms, "_reset_ms": reset_ms,
            "n_decisions": int(env.t), "_termination": env.termination_type}


def _floats(records: list[dict], key: str) -> list[float]:
    return [float(r[key]) for r in records if r.get(key) is not None]


def summarize_latency(records: list[dict]) -> dict:
    per_volume_means = []
    for volume_id in sorted({r["volume_id"] for r in records}):
        vol = [r for r in records if r["volume_id"] == volume_id]
        per_volume_means.append(float(np.mean(_floats(vol, "total_latency_ms"))))
    latency_per_volume = (float(np.mean(per_volume_means))
                          if per_volume_means else None)
    per_decision = [r["navigation_latency_ms"] / r["n_decisions"]
                    for r in records
                    if r.get("navigation_latency_ms") is not None
                    and r.get("n_decisions")]
    per_visited = [r["total_latency_ms"] / r["visited_scans"]
                   for r in records if r["visited_scans"]]
    def st(xs):
        return common.latency_stats(xs) if xs else None
    return {
        "per_volume_mean_total_latency": st(per_volume_means),
        "all_runs_total_latency": st(_floats(records, "total_latency_ms")),
        "all_runs_navigation_latency": st(_floats(records,
                                                  "navigation_latency_ms")),
        "all_runs_classifier_latency": st(_floats(records,
                                                  "classifier_latency_ms")),
        "all_runs_embedding_latency": st(_floats(records,
                                                 "embedding_latency_ms")),
        "derived": {
            "LatencyPerVolume_ms": latency_per_volume,
            "LatencyPerDecision_ms": _mean(per_decision),
            "LatencyPerVisitedScan_ms": _mean(per_visited),
            "ThroughputVolumesPerSecond": (1000.0 / latency_per_volume
                                           if latency_per_volume else None),
        },
    }


def run_latency(out_dir: Path, n_volumes: int | None, warmup: int,
                runs: int) -> dict:
    cohort = load_v2_val_cohort()
    if n_volumes is not None:
        cohort = cohort[:n_volumes]
    clf, clf_md5 = load_v2_classifier()
    probe_env = make_v2_env(V2_EMB_DIR, clf)
    state_dim = int(probe_env.observation_space.shape[0])
    agents, agent_prov = load_r12_agents(state_dim)
    k_per_volume = latency_k_per_volume()

    methods = ["full_volume", "central_k",
               *[f"drl_R12_seed{s}" for s in SEEDS]]
    csv_rows, records = [], []
    for method in methods:
        agent = agents.get(method.removeprefix("drl_"))
        for volume_idx, vol in enumerate(cohort):
            volume_id, n = str(vol["name"]), int(vol["n_slices"])
            k = k_per_volume.get(volume_id, 1)

            def one_run():
                if agent is None:
                    return _run_embedding_method(method, clf, volume_id, n, k)
                return _run_drl_episode(agent, clf, volume_id, volume_idx, n)

            for _ in range(warmup):
                one_run()
            for run_index in range(runs):
                rec = one_run()
                rec.update(method=method, volume_id=volume_id,
                           run_index=run_index)
                records.append(rec)
                csv_rows.append({
                    "method": method, "volume_id": volume_id,
                    "run_index": run_index,
                    "visited_scans": rec["visited_scans"],
                    "selected_scans": rec["selected_scans"],
                    "total_latency_ms": rec["total_latency_ms"],
                    "navigation_latency_ms": rec["navigation_latency_ms"]
                    if rec["navigation_latency_ms"] is not None else "",
                    "classifier_latency_ms": rec["classifier_latency_ms"]
                    if rec["classifier_latency_ms"] is not None else "",
                    "embedding_latency_ms": rec["embedding_latency_ms"],
                    "termination": rec["_termination"] or "",
                })

    _write_csv(out_dir / "latency_v2.csv", list(csv_rows[0]), csv_rows)
    n_zero_select = sum(1 for r in records
                        if r["method"].startswith("drl_")
                        and r["classifier_latency_ms"] is None)
    payload = {
        "label": "VALIDATION-ONLY (V2 patient-clean; test split sealed and "
                 "never read)",
        "section": "v2_patient_clean/systems/latency",
        "hardware_info": common.hardware_info(),
        "protocol": {
            "warmup_runs": int(warmup), "measured_runs": int(runs),
            "n_volumes": len(cohort),
            "cohort": [str(v["name"]) for v in cohort],
            "device": "cpu",
            "deviation_from_phase6": (
                f"{runs} measured runs per (method, volume) instead of "
                f"Phase-6's {common.MEASURED_RUNS} (tasking permits; "
                "stated here)"),
        },
        "seeds": {
            "drl_reset_seed": LATENCY_DRL_RESET_SEED,
            "drl_start_pos": "N // 2 (== controlled middle stratum R2, "
                             "start_fraction 0.50, seed 4502); the greedy "
                             "masked trajectory is deterministic under this "
                             "fixed (seed, start_pos)",
            "k_matching": ("K per volume = ceil(mean n_selected over the "
                           "frozen R12 ep5000 restart traces of that "
                           "volume, POOLED over the three equal seeds); "
                           "fallback K=1"),
        },
        "frozen_artifacts": {
            "classifier_path": "checkpoints/v2/classifier.pt",
            "classifier_md5": clf_md5,
            "agents": agent_prov,
            "env_kwargs": {"max_steps": R12_MAX_STEPS,
                           "gamma": R12_AGENT_GAMMA, **R12_ENV_KWARGS},
        },
        "k_per_volume": k_per_volume,
        "methods": {m: summarize_latency(
            [r for r in records if r["method"] == m]) for m in methods},
        "notes": [
            "Components: A embedding load (pure torch.load); B env "
            "init+reset (includes the env-internal embedding reload); C "
            "navigation (agent forwards + env.step, incl. the frozen probe "
            "evaluations the env performs on SELECT/STOP/truncation — the "
            "deployed inference path); D terminal classifier on the pooled "
            "selected embeddings; E = A+B+C+D outer timer. The CSV "
            "embedding_latency_ms carries A+B combined for DRL runs.",
            "CSV component columns are '' where not applicable — never 0.",
            "A DRL episode truncating with zero selections contributes no "
            "fresh D-component timing (the forced zero-pool classification "
            f"is part of C); affected runs: {n_zero_select}.",
            "full_volume and central_k are recomputed on data/embeddings_v2 "
            "with the V2 probe — not reused from Phase-6.",
        ],
        "deferred_to_post_unseal": ("test-cohort latency belongs to the "
                                    "post-unseal final evaluation"),
    }
    _write_json(out_dir / "latency_v2.json", payload)
    return payload


# ---------------------------------------------------------------------------
# part 3: ROBUSTNESS-LITE (gaussian_noise sigma=5)
# ---------------------------------------------------------------------------

def _preprocess(imgs_u8: np.ndarray) -> torch.Tensor:
    """The exact stored-embedding preprocessing: uint8 (N,224,224) ->
    float32 / 255.0 -> (N,1,224,224). No normalization."""
    return torch.from_numpy(imgs_u8).float().div(255.0).unsqueeze(1)


def apply_gaussian_noise(imgs_u8: np.ndarray, sigma: float,
                         rng: np.random.Generator) -> np.ndarray:
    x = imgs_u8.astype(np.float64) + rng.normal(0.0, sigma, size=imgs_u8.shape)
    return np.clip(np.rint(x), 0, 255).astype(np.uint8)


def check_v2_encoder_reproduction(volume_id: str, imgs_u8: np.ndarray,
                                  stored_emb: torch.Tensor,
                                  batch_size: int):
    """Re-encode ONE unperturbed volume with the V2 checkpoint encoder and
    compare to the stored embeddings_v2. Returns (diagnostics, encoder);
    encoder is None when reproduction fails — no robustness numbers may be
    produced on a mismatched pipeline."""
    x = _preprocess(imgs_u8)
    diag = {
        "volume_id": volume_id,
        "threshold_max_abs_diff": REPRODUCTION_THRESHOLD,
        "preprocessing": ("uint8 -> float32 / 255.0 -> (N,1,224,224); no "
                          "ImageNet normalization"),
        "encoding": f"encode_volume, batch_size={batch_size}, eval mode, CPU",
        "encoder_candidate": "checkpoints/v2/classifier.pt['encoder'] "
                             "(fine-tuned V2 probe encoder)",
        "stored_emb_shape": list(stored_emb.shape),
        "raw_imgs_shape": list(imgs_u8.shape),
    }
    encoder = BScanEncoder(pretrained=False).eval()
    encoder.load_state_dict(
        torch.load(V2_CLASSIFIER_PATH, weights_only=True)["encoder"])
    emb = encode_volume(encoder, x, batch_size, "cpu")
    diag["reencoded_emb_shape"] = list(emb.shape)
    if emb.shape != stored_emb.shape:
        diag["status"] = "ENCODER_REPRODUCTION_FAILED"
        diag["failure_reason"] = (f"shape mismatch: re-encoded "
                                  f"{tuple(emb.shape)} vs stored "
                                  f"{tuple(stored_emb.shape)}")
        return diag, None
    max_abs_diff = float((emb - stored_emb).abs().max())
    diag["max_abs_diff"] = max_abs_diff
    diag["reproduces"] = bool(max_abs_diff < REPRODUCTION_THRESHOLD)
    if not diag["reproduces"]:
        diag["status"] = "ENCODER_REPRODUCTION_FAILED"
        return diag, None
    diag["status"] = "OK"
    return diag, encoder


@torch.no_grad()
def run_robustness_condition(condition_id: str, emb_dir: Path,
                             cohort: list[dict], agents: dict, classifier,
                             schedule: list[dict]) -> list[dict]:
    """The frozen controlled-start schedule (fractions 0.25/0.50/0.75, reset
    seeds 4501/4502/4503) for every R12 seed on one embedding directory."""
    env = make_v2_env(emb_dir, classifier)
    rows = []
    for model_id, agent in agents.items():
        for entry in schedule:
            state, _ = env.reset(seed=entry["reset_seed"],
                                 options={"volume_idx": entry["volume_idx"],
                                          "start_pos": entry["start_pos"]})
            n_mask_blocked = 0
            while True:
                mask = env.action_mask()
                if not bool(mask.all()):
                    n_mask_blocked += 1
                action = _greedy_masked_action(agent, state, mask)
                state, _, terminated, truncated, _ = env.step(action)
                if terminated or truncated:
                    break
            probs, diag_source = _episode_probs(env)
            vol = cohort[int(entry["volume_idx"])]
            rows.append({
                "condition": condition_id,
                "volume_idx": int(entry["volume_idx"]),
                "volume_id": vol["name"],
                "model_id": model_id,
                "restart_id": int(entry["restart_id"]),
                "start_fraction": float(entry["start_fraction"]),
                "start_pos": int(entry["start_pos"]),
                "reset_seed": int(entry["reset_seed"]),
                "true_label": int(vol["label"]),
                "disease": vol["disease"],
                "termination_type": env.termination_type,
                "truncated": int(env.termination_type == "truncated"),
                "n_steps": int(env.t),
                "n_unique_visited": int(len(env.unique_visited)),
                "n_selected": int(len(env.selected)),
                "stop_pos": env.stop_pos,
                "selected_indices": list(env.selected),
                "n_mask_blocked_steps": int(n_mask_blocked),
                "diagnostic_source": diag_source,
                "terminal_prob_0": probs[0] if probs is not None else None,
                "terminal_prob_1": probs[1] if probs is not None else None,
                "terminal_pred": (int(np.argmax(probs))
                                  if probs is not None else None),
                "action_sequence": list(env.action_history),
            })
    return rows


def _jaccard(a, b) -> float:
    sa, sb = set(a), set(b)
    if not sa and not sb:
        return 1.0
    union = sa | sb
    return len(sa & sb) / len(union) if union else 1.0


def add_clean_comparisons(rows: list[dict], clean_rows: list[dict]) -> None:
    clean_by_key = {(r["volume_idx"], r["model_id"], r["restart_id"]): r
                    for r in clean_rows}
    for r in rows:
        if r["condition"] == "clean":
            r["jaccard_vs_clean"] = None
            r["action_seq_equal_vs_clean"] = None
            r["stop_pos_shift_vs_clean"] = None
            r["conf_shift_vs_clean"] = None
            continue
        c = clean_by_key[(r["volume_idx"], r["model_id"], r["restart_id"])]
        r["jaccard_vs_clean"] = _jaccard(r["selected_indices"],
                                         c["selected_indices"])
        r["action_seq_equal_vs_clean"] = int(
            r["action_sequence"] == c["action_sequence"])
        if r["stop_pos"] is not None and c["stop_pos"] is not None:
            r["stop_pos_shift_vs_clean"] = int(r["stop_pos"] - c["stop_pos"])
        else:
            r["stop_pos_shift_vs_clean"] = None
        conf = (max(r["terminal_prob_0"], r["terminal_prob_1"])
                if r["terminal_prob_0"] is not None else None)
        c_conf = (max(c["terminal_prob_0"], c["terminal_prob_1"])
                  if c["terminal_prob_0"] is not None else None)
        r["conf_shift_vs_clean"] = (conf - c_conf
                                    if conf is not None
                                    and c_conf is not None else None)


def aggregate_robustness_condition(condition_id: str, rows: list[dict],
                                   model_ids: list[str],
                                   cohort: list[dict]) -> dict:
    per_model = {}
    for m in model_ids:
        mrows = [r for r in rows if r["model_id"] == m]
        labels, preds = [], []
        for vi, vol in enumerate(cohort):
            valid = [r for r in mrows
                     if r["volume_idx"] == vi
                     and r["terminal_prob_1"] is not None]
            if not valid:
                continue
            p1 = float(np.mean([r["terminal_prob_1"] for r in valid]))
            p0 = float(np.mean([r["terminal_prob_0"] for r in valid]))
            labels.append(int(vol["label"]))
            preds.append(int(p1 >= p0))
        n_eval = len(labels)
        acc = (float(np.mean([p == y for p, y in zip(preds, labels)]))
               if n_eval else None)
        per_model[m] = {"accuracy": acc, "n_correct": (
            int(sum(p == y for p, y in zip(preds, labels))) if n_eval else 0),
            "n_evaluable_volumes": n_eval}
    accs = [v["accuracy"] for v in per_model.values()
            if v["accuracy"] is not None]
    agg = {
        "n_trajectories": len(rows),
        "per_model": per_model,
        "accuracy_mean_over_models": _mean(accs),
        "mean_n_unique_visited": _mean([r["n_unique_visited"] for r in rows]),
        "mean_n_selected": _mean([r["n_selected"] for r in rows]),
        "truncation_rate": (float(np.mean([r["truncated"] for r in rows]))
                            if rows else None),
    }
    if condition_id == "clean":
        agg.update({
            "trajectory_divergence_vs_clean": None,
            "mean_jaccard_vs_clean": None,
            "mean_action_seq_equal_vs_clean": None,
            "mean_stop_pos_shift_vs_clean": None,
            "mean_abs_conf_shift_vs_clean": None,
            "vs_clean_note": "reference condition; comparisons undefined",
        })
    else:
        shifts = [r["conf_shift_vs_clean"] for r in rows]
        agg.update({
            "trajectory_divergence_vs_clean": (
                float(np.mean([1 - r["action_seq_equal_vs_clean"]
                               for r in rows])) if rows else None),
            "mean_jaccard_vs_clean": _mean(
                [r["jaccard_vs_clean"] for r in rows]),
            "mean_action_seq_equal_vs_clean": _mean(
                [r["action_seq_equal_vs_clean"] for r in rows]),
            "mean_stop_pos_shift_vs_clean": _mean(
                [r["stop_pos_shift_vs_clean"] for r in rows]),
            "mean_abs_conf_shift_vs_clean": _mean(
                [abs(s) if s is not None else None for s in shifts]),
        })
    return agg


def run_robustness(out_dir: Path, n_volumes: int | None) -> dict:
    t_start = time.time()
    clf, clf_md5 = load_v2_classifier()     # MD5 verified here (raises)
    cohort = load_v2_val_cohort()
    if n_volumes is not None:
        cohort = cohort[:n_volumes]
    volume_ids = [str(v["name"]) for v in cohort]

    imgs_by_id, stored_emb_by_id = {}, {}
    for v in cohort:
        d = np.load(V2_PROCESSED_DIR / f"{v['name']}.npz")
        imgs_by_id[v["name"]] = d["imgs"]
        emb, _burden = load_v2_embeddings(v["name"])
        stored_emb_by_id[v["name"]] = torch.from_numpy(emb)

    # ---- mandatory encoder reproduction check (first cohort volume) ----
    repro_vid = volume_ids[0]
    repro_diag, encoder = check_v2_encoder_reproduction(
        repro_vid, imgs_by_id[repro_vid], stored_emb_by_id[repro_vid],
        ROBUSTNESS_BATCH_SIZE)
    print(f"[robustness] encoder reproduction: {repro_diag['status']} "
          f"(max abs diff: {repro_diag.get('max_abs_diff')})")
    if encoder is None:
        payload = {
            "label": "VALIDATION-ONLY",
            "status": "ENCODER_REPRODUCTION_FAILED",
            "encoder_reproduction": repro_diag,
            "hardware_info": common.hardware_info(),
            "note": ("no robustness numbers produced: the stored V2 "
                     "embeddings could not be reproduced within "
                     f"{REPRODUCTION_THRESHOLD} by the V2 checkpoint "
                     "encoder"),
        }
        _write_json(out_dir / "robustness_v2.json", payload)
        return payload

    probe_env = make_v2_env(V2_EMB_DIR, clf)
    state_dim = int(probe_env.observation_space.shape[0])
    agents, agent_prov = load_r12_agents(state_dim)
    depths = [int(stored_emb_by_id[v].shape[0]) for v in volume_ids]
    schedule = build_controlled_schedule(depths)

    conditions = ["clean", "gaussian_noise:5", "stored"]
    all_rows: list[dict] = []
    for cond in conditions:
        t0 = time.time()
        if cond == "stored":
            rows = run_robustness_condition(cond, V2_EMB_DIR, cohort, agents,
                                            clf, schedule)
        else:
            with tempfile.TemporaryDirectory(
                    prefix="v2_robustness_emb_") as tmp:
                tmp_dir = Path(tmp)
                if cond == "clean":
                    perturbed = {v: imgs_by_id[v] for v in volume_ids}
                else:
                    rng = np.random.default_rng(ROBUSTNESS_PERTURB_SEED)
                    perturbed = {v: apply_gaussian_noise(
                        imgs_by_id[v], ROBUSTNESS_SIGMA, rng)
                        for v in volume_ids}
                label_by_id = {v["name"]: int(v["label"]) for v in cohort}
                for v in volume_ids:
                    emb = encode_volume(encoder, _preprocess(perturbed[v]),
                                        ROBUSTNESS_BATCH_SIZE, "cpu")
                    _emb, burden = load_v2_embeddings(v)
                    torch.save({"emb": emb,
                                "burden": torch.from_numpy(burden),
                                "label": label_by_id[v], "name": v},
                               tmp_dir / f"{v}.emb.pt")
                rows = run_robustness_condition(cond, tmp_dir, cohort, agents,
                                                clf, schedule)
        all_rows.extend(rows)
        print(f"[robustness] condition {cond}: {len(rows)} trajectories "
              f"in {time.time() - t0:.1f}s")

    clean_rows = [r for r in all_rows if r["condition"] == "clean"]
    add_clean_comparisons(all_rows, clean_rows)

    csv_fields = ["condition", "volume_idx", "volume_id", "model_id",
                  "restart_id", "start_fraction", "start_pos", "reset_seed",
                  "true_label", "disease", "termination_type", "truncated",
                  "n_steps", "n_unique_visited", "n_selected", "stop_pos",
                  "n_mask_blocked_steps", "diagnostic_source",
                  "terminal_pred", "terminal_prob_0", "terminal_prob_1",
                  "jaccard_vs_clean", "action_seq_equal_vs_clean",
                  "stop_pos_shift_vs_clean", "conf_shift_vs_clean",
                  "action_sequence"]
    csv_rows = []
    for r in all_rows:
        row = {k: r.get(k) for k in csv_fields}
        row["action_sequence"] = "|".join(str(a) for a in r["action_sequence"])
        csv_rows.append(row)
    _write_csv(out_dir / "robustness_v2.csv", csv_fields, csv_rows)

    model_ids = list(agents)
    per_condition = {cond: aggregate_robustness_condition(
        cond, [r for r in all_rows if r["condition"] == cond],
        model_ids, cohort) for cond in conditions}
    payload = {
        "label": "VALIDATION-ONLY (V2 patient-clean; test split sealed and "
                 "never read)",
        "status": "OK",
        "section": "v2_patient_clean/systems/robustness-lite",
        "encoder_reproduction": repro_diag,
        "perturbation": {
            "condition": "gaussian_noise:5",
            "kind": "gaussian_noise",
            "sigma": ROBUSTNESS_SIGMA,
            "domain": "uint8, clipped to [0,255], rounded",
            "rationale": "sigma=5 was the worst V1 condition; robustness-"
                         "lite runs only it (tasking)",
            "rng": {"seed": ROBUSTNESS_PERTURB_SEED,
                    "scheme": "one fresh np.random.default_rng(2026) stream; "
                              "volumes consumed in fixed cohort order"},
        },
        "comparison_reference": ("all vs-clean comparisons use the "
                                 "re-encoded clean condition so encoding "
                                 "noise is separated from perturbation "
                                 "effects; 'stored' is the stored-embedding "
                                 "clean reference row set"),
        "conditions_run": conditions,
        "models": model_ids,
        "agent_provenance": agent_prov,
        "classifier_md5": clf_md5,
        "env_kwargs": {"max_steps": R12_MAX_STEPS, "gamma": R12_AGENT_GAMMA,
                       **R12_ENV_KWARGS},
        "schedule": {"start_fractions": [0.25, 0.50, 0.75],
                     "controlled_reset_seeds": [4501, 4502, 4503],
                     "start_pos": "min(N-1, floor(f*N)) "
                                  "(adaptivity_analysis.compute_start_pos)"},
        "n_volumes": len(cohort),
        "volume_ids": volume_ids,
        "hardware_info": common.hardware_info(),
        "runtime_seconds": time.time() - t_start,
        "per_condition": per_condition,
        "deferred_to_post_unseal": ("full Phase-N robustness grid (all "
                                    "conditions + test cohort) belongs to "
                                    "the post-unseal final evaluation"),
    }
    _write_json(out_dir / "robustness_v2.json", payload)
    return payload


# ---------------------------------------------------------------------------
# driver
# ---------------------------------------------------------------------------

def parse_args(argv=None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--part", choices=("failure", "latency", "robustness",
                                       "all"), default="all")
    ap.add_argument("--volumes", type=int, default=None,
                    help="restrict to the first N cohort volumes (smoke)")
    ap.add_argument("--runs", type=int, default=LATENCY_MEASURED_RUNS,
                    help="latency: measured runs per (method, volume)")
    ap.add_argument("--warmup", type=int, default=LATENCY_WARMUP_RUNS,
                    help="latency: discarded warm-up runs")
    ap.add_argument("--out-dir", type=Path, default=OUT_DIR)
    return ap.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    _refuse_test(V2_VAL_CSV)          # validation-only, before any read
    out_dir = _out_path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.part in ("failure", "all"):
        print("[v2-systems] failure analysis ...")
        run_failure(out_dir, args.volumes)
        print(f"[v2-systems] wrote {out_dir / 'failure_analysis_v2.json'}")
    if args.part in ("latency", "all"):
        print("[v2-systems] latency ...")
        run_latency(out_dir, args.volumes, args.warmup, args.runs)
        print(f"[v2-systems] wrote {out_dir / 'latency_v2.json'}")
    if args.part in ("robustness", "all"):
        print("[v2-systems] robustness-lite ...")
        run_robustness(out_dir, args.volumes)
        print(f"[v2-systems] wrote {out_dir / 'robustness_v2.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
