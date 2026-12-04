"""V2 FINAL TEST evaluation — SYSTEMS arm (failure taxonomy + latency).

ONE-TIME, TERMINAL measurement on the unsealed V2 TEST cohort under
reports/v2_final_test_protocol.md, authorized by
data/splits/v2/TEST_ACCESS_LOG.md entry 1 (2026-10-25T14:31:21Z,
owner-approved unseal). NOTHING computed here may feed back into any model,
parameter, or threshold choice.

  * probe:   checkpoints/v2/classifier.pt (MD5-pinned, verified on load via
             train_rl_v2.load_frozen_classifier — a mismatch refuses to run);
  * agents:  runs/v2_patient_clean/R12_lesion5_ptrunc2_gamma099/seed{0,1,2}/
             checkpoints/agent_final.pt — path + size + SHA-256 verified
             against the protocol §3 table BEFORE loading; any mismatch STOPS
             the evaluation;
  * data:    data/embeddings_v2 + data/splits/v2/test.csv (21 labeled TEST
             volumes). data/splits/test.csv (V1) is NEVER read (refused by
             resolved-path identity).

Adapted from experiments/v2_patient_clean/analysis/v2_failure_and_systems.py
(validation arms) to the TEST cohort. Failure-mode thresholds, cross-
tabulation, ECE/Brier conventions and the latency component split
(A embedding load / B env init+reset / C navigation / D classifier /
E total) are unchanged. All outputs go to results/v2_final/ only.

Parts
-----
traces    FALLBACK ONLY: if results/v2_final/test_traces/seed{0,1,2}_
          test_traces.jsonl (produced by the core evaluator) are absent,
          run the three frozen R12 agents on the TEST cohort with the same
          deterministic schedule as validation (build_val_schedule,
          val_seed=0, 3 restarts/volume, greedy masked, frozen R12 env) and
          write those files with EXCLUSIVE creation — an existing core-
          evaluator file is never overwritten.
failure   Failure taxonomy on the TEST traces (3 seeds x 63 restarts):
          wrong AMD/DME predictions, low confidence, premature STOP,
          zero-selection, very low coverage, truncations, revisit-heavy
          episodes, oscillation detection (period 2..8), wrong-vs-low-
          coverage cross-tab, confidence of correct vs incorrect
          predictions, ECE (10 bins) + Brier on the 63 volume predictions
          (3 seeds x 21 volumes, small-n caveat).
latency   TEST-cohort latency of the frozen R12 agents (greedy masked
          episode, reset seed 4502, start N//2, 10 warmup + 30 measured
          runs per (method, volume) — the Phase-6 deviation to 30 runs is
          carried and re-stated at TEST time per protocol §5.7) with the
          A-E component split, plus the full_volume and central_k
          references recomputed on TEST embeddings (K cost-matched to the
          mean n_selected of the TEST traces, pooled over the three equal
          seeds).

Run as::

    PYTHONPATH=. ../../../tools/tools/python.exe \
        experiments/v2_patient_clean/analysis/v2_final_test_systems.py \
        --part all

Smoke test (fast correctness check, NOT a measurement)::

    PYTHONPATH=. ../../../tools/tools/python.exe \
        experiments/v2_patient_clean/analysis/v2_final_test_systems.py \
        --part all --volumes 2 --runs 2 --warmup 1 --out-dir /tmp/v2_final_smoke
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from experiments.system_evaluation import common
from experiments.v2_patient_clean.train_rl_v2 import (
    DQN_HYPERPARAMS, EXPECTED_CLASSIFIER_MD5, MaskedDQNAgent,
    _greedy_masked_action, _run_restart_v2, build_val_schedule,
    load_frozen_classifier)
from src.env.oct_navigation_env_v2 import OCTNavigationEnvV2

REPO = Path(__file__).resolve().parents[3]
V2_EMB_DIR = REPO / "data" / "embeddings_v2"
V2_TEST_CSV = (REPO / "data" / "splits" / "v2" / "test.csv").resolve()
V1_TEST_CSV = (REPO / "data" / "splits" / "test.csv").resolve()
V2_CLASSIFIER_PATH = REPO / "checkpoints" / "v2" / "classifier.pt"
R12_RUN_DIR = (REPO / "runs" / "v2_patient_clean"
               / "R12_lesion5_ptrunc2_gamma099")
OUT_DIR = REPO / "results" / "v2_final"
TRACE_DIR = OUT_DIR / "test_traces"
TRACE_FILES = {s: TRACE_DIR / f"seed{s}_test_traces.jsonl" for s in (0, 1, 2)}

SEEDS = (0, 1, 2)
TEST_VAL_SEED = 0            # schedule seed (frozen validation protocol)
TEST_RESTARTS = 3            # restarts per volume (frozen)

# Protocol §3 frozen identity table — verified BEFORE any checkpoint load;
# a mismatch is a STOP condition (no TEST evaluation may proceed).
EXPECTED_CHECKPOINTS = {
    0: {"size_bytes": 5376675, "sha256":
        "38af8d8affa390d5883dd8a9d70ee2fc2f7dbd4078320219f65d2447f1d7d10d"},
    1: {"size_bytes": 5376675, "sha256":
        "c6253eb3a7c6f51115c241ccfb7789107bbfdb3eef6ded095c66a2608328d85e"},
    2: {"size_bytes": 5376675, "sha256":
        "e49c187b5c4aa60113f45ab212e3079559c10872aa8c368723263483c53b1a56"},
}

# Frozen Reward-V3 R12 environment configuration (runs/.../run_config.json).
R12_ENV_KWARGS = {"w_clinical": 1.0, "w_lesion": 5.0, "beta": 0.05,
                  "step_cost": 0.01, "revisit_pen": 0.05, "w_term_q": 1.0,
                  "kappa": 0.03, "trunc_pen": 2.0, "invalid_pen": 0.05}
R12_MAX_STEPS = 64
R12_AGENT_GAMMA = 0.99          # env PBRS gamma == agent discount (frozen)

# A-priori descriptive thresholds (frozen; identical to the validation arm).
LOW_CONFIDENCE_MAX_PROB = 0.6
PREMATURE_STOP_MIN_SELECTIONS = 2
VERY_LOW_COVERAGE = 0.1
N_CALIBRATION_BINS = 10
MAX_EXAMPLES = 5
OSCILLATION_MIN_CYCLES = 4
OSCILLATION_PERIODS = (2, 3, 4, 5, 6, 7, 8)

# Latency protocol (the Phase-6 deviation to 30 runs is carried to TEST).
LATENCY_WARMUP_RUNS = 10
LATENCY_MEASURED_RUNS = 30
LATENCY_DRL_RESET_SEED = 4502   # == controlled middle stratum (start N//2)

CLASS_NAMES = {0: "amd", 1: "dme"}

FINAL_TEST_LABEL = ("FINAL-TEST (one-time, frozen; V2 test cohort unsealed "
                    "under reports/v2_final_test_protocol.md, access logged "
                    "in data/splits/v2/TEST_ACCESS_LOG.md entry 1, "
                    "2026-10-25T14:31:21Z; terminal measurement only — no "
                    "value here may feed back into any model, parameter or "
                    "threshold choice)")


# ---------------------------------------------------------------------------
# guards / small helpers
# ---------------------------------------------------------------------------

def _check_authorized_test_path(path_like) -> Path:
    """The ONLY readable TEST split is data/splits/v2/test.csv (unsealed,
    access logged). The V1 data/splits/test.csv stays sealed forever."""
    p = Path(path_like).resolve()
    if p == V1_TEST_CSV:
        raise SystemExit(f"REFUSED: V1 TEST split is sealed forever ({p}).")
    if p != V2_TEST_CSV:
        raise SystemExit(
            f"REFUSED: expected the authorized V2 test split {V2_TEST_CSV}, "
            f"got {p}.")
    return p


def _sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _rel(path: Path) -> str:
    """Repo-relative path for provenance; absolute when outside (smoke)."""
    p = Path(path)
    try:
        return str(p.relative_to(REPO))
    except ValueError:
        return str(p)


def _out_path(path: Path) -> Path:
    """Outputs live only under results/v2_final/ (or an explicit smoke
    --out-dir outside the repo results tree)."""
    p = Path(path).resolve()
    allowed = (REPO / "results" / "v2_final").resolve()
    if p != allowed and allowed not in p.parents and \
            (REPO / "results").resolve() in p.parents:
        raise ValueError(f"refusing to write outside results/v2_final: {p}")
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
# V2 frozen-artifact loading (TEST cohort)
# ---------------------------------------------------------------------------

def load_v2_test_cohort() -> list[dict]:
    """ALL labeled V2 TEST volumes (env convention df[df.labeled]), in CSV
    order — no result-based exclusions, no subsampling (protocol §4)."""
    _check_authorized_test_path(V2_TEST_CSV)
    df = pd.read_csv(V2_TEST_CSV)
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


def make_v2_test_env(emb_dir: Path, classifier) -> OCTNavigationEnvV2:
    """Frozen R12 environment on the TEST split (authorized, one-time)."""
    return OCTNavigationEnvV2(emb_dir, V2_TEST_CSV, classifier=classifier,
                              random_start=True, device="cpu",
                              max_steps=R12_MAX_STEPS, gamma=R12_AGENT_GAMMA,
                              **R12_ENV_KWARGS)


def load_r12_agents(state_dim: int) -> tuple[dict, dict]:
    """Load the three frozen R12 seeds (equal replicates; no best seed).

    Verifies expected path, size and SHA-256 against the protocol §3 table
    BEFORE loading each checkpoint; any mismatch is a STOP condition.
    Also verifies the checkpoint's recorded provenance (config name,
    episode, pinned classifier MD5). Returns (agents, provenance)."""
    agents, provenance = {}, {}
    for seed in SEEDS:
        ckpt_path = R12_RUN_DIR / f"seed{seed}" / "checkpoints" / "agent_final.pt"
        if not ckpt_path.is_file():
            raise SystemExit(f"STOP: frozen R12 checkpoint not found: "
                             f"{ckpt_path}")
        spec = EXPECTED_CHECKPOINTS[seed]
        size = ckpt_path.stat().st_size
        sha = _sha256(ckpt_path)
        if size != spec["size_bytes"] or sha != spec["sha256"]:
            raise SystemExit(
                f"STOP BEFORE TEST EVALUATION: {ckpt_path} identity mismatch "
                f"(size {size} vs {spec['size_bytes']}, sha256 {sha} vs "
                f"{spec['sha256']}) — protocol §3 forbids proceeding.")
        agent = MaskedDQNAgent(state_dim, device="cpu", gamma=R12_AGENT_GAMMA,
                               double=True, dueling=True, seed=seed,
                               **DQN_HYPERPARAMS)
        meta = agent.load(ckpt_path)
        if meta.get("config_name") != "R12_lesion5_ptrunc2_gamma099":
            raise SystemExit(f"STOP: {ckpt_path}: unexpected config "
                             f"{meta.get('config_name')}")
        if meta.get("classifier_md5") != EXPECTED_CLASSIFIER_MD5:
            raise SystemExit(f"STOP: {ckpt_path}: classifier MD5 mismatch "
                             f"in meta")
        agent.q.eval()
        for p in agent.q.parameters():
            p.requires_grad_(False)
        agents[f"R12_seed{seed}"] = agent
        provenance[f"R12_seed{seed}"] = {
            "checkpoint_path": _rel(ckpt_path),
            "checkpoint_sha256": sha,
            "checkpoint_size_bytes": size,
            "protocol_sha256_verified": True,
            "training_seed": seed,
            "episodes": int(meta.get("episodes", -1)),
            "classifier_md5": meta.get("classifier_md5"),
        }
    return agents, provenance


def load_test_traces(seed: int) -> tuple[list[dict], Path]:
    path = TRACE_FILES[seed]
    if not path.is_file():
        raise FileNotFoundError(f"TEST traces not found: {path}")
    traces = [json.loads(line)
              for line in path.read_text(encoding="utf-8").splitlines()
              if line.strip()]
    return traces, path


# ---------------------------------------------------------------------------
# part 0: FALLBACK TEST-TRACE GENERATION (only when core files are absent)
# ---------------------------------------------------------------------------

@torch.no_grad()
def run_fallback_traces() -> dict:
    """Run the three frozen R12 agents on the TEST cohort with the frozen
    deterministic validation schedule (val_seed=0, 3 restarts/volume,
    greedy masked) and write results/v2_final/test_traces/seed{0,1,2}_
    test_traces.jsonl with EXCLUSIVE creation — a file already produced by
    the core evaluator is NEVER overwritten."""
    cohort = load_v2_test_cohort()
    clf, clf_md5 = load_v2_classifier()
    env = make_v2_test_env(V2_EMB_DIR, clf)
    n_volumes = len(env.df)  # labeled TEST volumes only (env filters)
    if n_volumes != len(cohort):
        raise RuntimeError("env/cohort volume-count mismatch: "
                           f"{n_volumes} vs {len(cohort)}")
    meta = [env._load(i) for i in range(n_volumes)]
    depths = [int(m[0].shape[0]) for m in meta]
    schedule = build_val_schedule(depths, val_seed=TEST_VAL_SEED,
                                  restarts=TEST_RESTARTS)
    state_dim = int(env.observation_space.shape[0])
    agents, agent_prov = load_r12_agents(state_dim)

    report = {"schedule": {"val_seed": TEST_VAL_SEED,
                           "restarts_per_volume": TEST_RESTARTS,
                           "builder": "train_rl_v2.build_val_schedule"},
              "classifier_md5": clf_md5, "agents": agent_prov,
              "n_volumes": n_volumes, "n_episodes_per_seed": len(schedule),
              "seeds": {}}
    TRACE_DIR.mkdir(parents=True, exist_ok=True)
    for seed in SEEDS:
        path = TRACE_FILES[seed]
        if path.exists():
            print(f"[traces] seed{seed}: core-evaluator file already present "
                  f"— NOT overwritten ({path})")
            report["seeds"][seed] = {"status": "skipped_existing", "path":
                                     _rel(path)}
            continue
        t0 = time.time()
        agent = agents[f"R12_seed{seed}"]
        lines = [json.dumps(_run_restart_v2(env, agent, entry))
                 for entry in schedule]
        try:
            with open(_out_path(path), "x", encoding="utf-8") as f:
                f.write("\n".join(lines) + "\n")
        except FileExistsError:
            # The core evaluator won the race between the existence check
            # and the exclusive create: their file stands.
            print(f"[traces] seed{seed}: appeared during fallback run — "
                  f"core-evaluator file kept ({path})")
            report["seeds"][seed] = {"status": "skipped_race", "path":
                                     _rel(path)}
            continue
        print(f"[traces] seed{seed}: fallback wrote {len(lines)} traces in "
              f"{time.time() - t0:.1f}s -> {path}")
        report["seeds"][seed] = {"status": "fallback_written",
                                 "path": _rel(path),
                                 "n_traces": len(lines),
                                 "sha256": _sha256(path)}
    return report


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
                 f"targets; the frozen TEST policy is greedy MASKED, "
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


def cross_tabulation(per_seed_vols: dict[str, list[dict]],
                     n_volumes: int) -> dict:
    """Co-occurrence of wrong / low-confidence volume predictions with
    acquisition failures, pooled over the 3 x 21 volume predictions."""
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
        "level": (f"volume prediction (pooled over seeds; each seed is an "
                  f"equal replicate, n = 3 x {n_volumes})"),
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


def calibration_analysis(per_seed_vols: dict[str, list[dict]], n_bins: int,
                         n_volumes: int) -> dict:
    """Confidence of correct vs incorrect predictions, ECE (equal-width bins
    over max-prob) and Brier scores over the 3 x 21 volume predictions —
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
            f"n = {n} volume-level predictions total ({n_volumes} volumes x "
            f"3 seeds); incorrect predictions are few, so per-bin accuracies, "
            "ECE and the correct-vs-incorrect confidence contrast are "
            "descriptive only and carry large uncertainty"),
    }


def run_failure(out_dir: Path, n_volumes: int | None) -> dict:
    cohort = load_v2_test_cohort()
    if n_volumes is not None:
        cohort = cohort[:n_volumes]
    cohort_ids = {v["name"] for v in cohort}
    nv = len(cohort)

    per_seed_traces, trace_prov, n_cov_mismatch = {}, {}, 0
    for seed in SEEDS:
        traces, path = load_test_traces(seed)
        traces = [t for t in traces if t["volume_id"] in cohort_ids]
        n_cov_mismatch += annotate_coverage(traces)
        per_seed_traces[f"R12_seed{seed}"] = traces
        trace_prov[f"R12_seed{seed}"] = {
            "path": _rel(path),
            "sha256": _sha256(path),
            "n_traces": len(traces),
            "schedule": (f"build_val_schedule(depths, val_seed="
                         f"{TEST_VAL_SEED}, restarts={TEST_RESTARTS}) on the "
                         f"labeled TEST cohort; greedy masked episodes"),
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
                   "greedy policy, produced no period-2 pathology on TEST")
    else:
        p2_note = (f"{p2_total} episode(s) show a period-2 cycle: the mask "
                   "is bypassed when a SELECT (including a duplicate SELECT) "
                   "is interleaved between the two moves — SELECT does not "
                   "move but resets prev_pos, so the return move is no "
                   "longer an 'immediate' reversal")
    osc["verdict"] = (
        f"period-2 (immediate-reversal) episodes with >= "
        f"{OSCILLATION_MIN_CYCLES} cycles: {p2_total}/{n_traces_total} — "
        f"{p2_note}; short-period (3-8) cycles >= {OSCILLATION_MIN_CYCLES}: "
        f"{any_total}/{n_traces_total} (see worst_example).")

    metadata = {
        "label": FINAL_TEST_LABEL,
        "script": "experiments/v2_patient_clean/analysis/"
                  "v2_final_test_systems.py",
        "part": "failure analysis on the one-time TEST traces",
        "hardware": common.hardware_info(),
        "cohort": {
            "source": "data/splits/v2/test.csv labeled rows",
            "n_volumes": nv,
            "volume_ids": [v["name"] for v in cohort],
            "n_amd": sum(v["label"] == 0 for v in cohort),
            "n_dme": sum(v["label"] == 1 for v in cohort),
            "protocol_expectation": "21 labeled volumes (13 AMD / 8 DME)",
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
        "power_note": ("n = 21 labeled TEST volumes; Wilson 95% CI "
                       "half-widths ~ +/-15-20pp (protocol §7) — no "
                       "point-estimate claims; descriptive only"),
    }
    payload = {
        "metadata": metadata,
        "failure_modes": failure_modes(per_seed_vols, per_seed_traces, nv),
        "oscillation": osc,
        "cross_tabulation": cross_tabulation(per_seed_vols, nv),
        **calibration_analysis(per_seed_vols, N_CALIBRATION_BINS, nv),
    }
    _write_json(out_dir / "failure_analysis_test.json", payload)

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
    _write_csv(out_dir / "failure_traces_test.csv", list(csv_rows[0]), csv_rows)
    return payload


# ---------------------------------------------------------------------------
# part 2: LATENCY (TEST cohort)
# ---------------------------------------------------------------------------

def _ms(t0: float) -> float:
    common.synchronize()
    return (time.perf_counter() - t0) * 1e3


def _tic() -> float:
    common.synchronize()
    return time.perf_counter()


def latency_k_per_volume() -> dict[str, int]:
    """Cost-matching K per volume: ceil(mean n_selected over ALL TEST restart
    traces of that volume, pooled over the three equal seeds — never a
    single-seed choice); fallback K=1."""
    per_volume: dict[str, list[int]] = {}
    for seed in SEEDS:
        traces, _ = load_test_traces(seed)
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
    env = make_v2_test_env(V2_EMB_DIR, clf)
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
    cohort = load_v2_test_cohort()
    if n_volumes is not None:
        cohort = cohort[:n_volumes]
    clf, clf_md5 = load_v2_classifier()
    probe_env = make_v2_test_env(V2_EMB_DIR, clf)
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
        print(f"[latency] {method}: done "
              f"({len(cohort)} volumes x {warmup + runs} runs)")

    _write_csv(out_dir / "latency_test.csv", list(csv_rows[0]), csv_rows)
    n_zero_select = sum(1 for r in records
                        if r["method"].startswith("drl_")
                        and r["classifier_latency_ms"] is None)
    payload = {
        "label": FINAL_TEST_LABEL,
        "section": "v2_final/latency",
        "hardware_info": common.hardware_info(),
        "protocol": {
            "warmup_runs": int(warmup), "measured_runs": int(runs),
            "n_volumes": len(cohort),
            "cohort": [str(v["name"]) for v in cohort],
            "device": "cpu",
            "deviation_from_phase6": (
                f"{runs} measured runs per (method, volume) instead of "
                f"Phase-6's {common.MEASURED_RUNS} (protocol §5.7 carries "
                "and re-states this deviation at TEST time)"),
        },
        "seeds": {
            "drl_reset_seed": LATENCY_DRL_RESET_SEED,
            "drl_start_pos": "N // 2 (== controlled middle stratum R2, "
                             "start_fraction 0.50, seed 4502); the greedy "
                             "masked trajectory is deterministic under this "
                             "fixed (seed, start_pos)",
            "k_matching": ("K per volume = ceil(mean n_selected over the "
                           "TEST restart traces of that volume, POOLED over "
                           "the three equal seeds); fallback K=1"),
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
            "TEST volumes with the V2 probe — not reused from validation.",
        ],
    }
    _write_json(out_dir / "latency_test.json", payload)
    return payload


# ---------------------------------------------------------------------------
# driver
# ---------------------------------------------------------------------------

def parse_args(argv=None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--part", choices=("traces", "failure", "latency", "all"),
                    default="all")
    ap.add_argument("--volumes", type=int, default=None,
                    help="restrict to the first N cohort volumes (smoke)")
    ap.add_argument("--runs", type=int, default=LATENCY_MEASURED_RUNS,
                    help="latency: measured runs per (method, volume)")
    ap.add_argument("--warmup", type=int, default=LATENCY_WARMUP_RUNS,
                    help="latency: discarded warm-up runs")
    ap.add_argument("--out-dir", type=Path, default=OUT_DIR)
    ap.add_argument("--allow-fallback-traces", action="store_true",
                    help="permit part 'traces' to generate missing TEST "
                         "trace files (fallback when the core evaluator's "
                         "files are absent; existing files are never "
                         "overwritten)")
    return ap.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    _check_authorized_test_path(V2_TEST_CSV)   # identity guard before any read
    out_dir = _out_path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.part in ("traces", "all"):
        if args.allow_fallback_traces:
            print("[v2-final-systems] fallback TEST-trace generation ...")
            run_fallback_traces()
        else:
            missing = [str(p) for p in TRACE_FILES.values()
                       if not p.is_file()]
            if missing:
                raise SystemExit(
                    "STOP: TEST traces missing and fallback not authorized "
                    f"for this invocation: {missing}")
            print("[v2-final-systems] core TEST traces present; fallback "
                  "not needed")
    if args.part in ("failure", "all"):
        print("[v2-final-systems] failure analysis ...")
        run_failure(out_dir, args.volumes)
        print(f"[v2-final-systems] wrote {out_dir / 'failure_analysis_test.json'}")
    if args.part in ("latency", "all"):
        print("[v2-final-systems] latency ...")
        run_latency(out_dir, args.volumes, args.warmup, args.runs)
        print(f"[v2-final-systems] wrote {out_dir / 'latency_test.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
