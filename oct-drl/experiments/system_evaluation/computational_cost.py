"""Phase 6 system evaluation — computational cost measurement.

Measures the computational cost of every system-evaluation method on the
labeled validation cohort (``common.load_labeled_val_volumes()``) and writes
``computational_cost.csv`` / ``computational_cost.json`` under
``results/system_evaluation/`` (or a CLI ``--out-dir``).

Methods (identical label set as the sibling ``latency_eval.py``; this
module is deliberately self-contained and never imports it, but the
index-baseline definitions and the DRL episode protocol are the SAME):

- ``full_volume`` : all N B-scans inspected; classifier evidence = mean
  pool over all N embeddings.
- ``random_k`` / ``uniform_k`` / ``central_k`` : index baselines over a
  cost-matched evidence budget K_v = max(1, ceil(mean unique-selected
  count over restarts)) taken from C4-S1's FROZEN validation trace
  ``runs/5c_level6/C4_step_high/seed1/val_traces_ep3000.jsonl`` (fallback
  K=1 for a volume absent from the trace) — exactly the latency_eval.py
  definition. ``random_k`` draws K_v distinct indices uniformly without
  replacement from a fresh ``np.random.default_rng(RANDOM_K_SEED +
  volume_idx)`` per pass (identical set on every repeat); ``uniform_k``
  takes K_v evenly spaced indices (np.linspace, rint, unique);
  ``central_k`` takes K_v consecutive indices centered on N//2. For index
  baselines the inspected set IS the evidence set (visited == selected).
- ``drl_C4-S1`` / ``drl_C4-S2`` / ``drl_C4-S3`` : one frozen greedy
  episode per measured run in OCTNavigationEnv (Reward V2,
  ``common.c4_env_kwargs()``) with the identity-verified frozen actor
  (``common.load_frozen_actor``). Reset seed 4502 and start_pos = N//2 for
  EVERY run of EVERY volume — identical to the §14A controlled middle
  stratum (start_fraction 0.50, seed 4502), exactly as latency_eval.py, so
  cost variance is never confounded by trajectory variance. The terminal
  probe probabilities follow ``validation._terminal_probs`` semantics: a
  zero-select truncation contributes no classifier call.

Per (method, volume): ``--warmup`` unmeasured passes, then ``--runs``
measured passes (default 5; MEDIAN total inference time reported). The
first measured pass is the representative run: scan counts, the
PeakRssMonitor peak, and the segment timings (embedding load / navigation /
decision-network forward / terminal classifier) come from it. Trajectories
are deterministic under the fixed (seed, start_pos), so repeats only
stabilize timing.

Total inference time = embedding-file load (inside env.reset for DRL) +
navigation + terminal classifier, as applicable. Unlike latency_eval.py
(process-level attribution), the one-time env CONSTRUCTION (val.csv read)
happens once outside all passes and is not part of any per-volume cost;
the env-internal embedding reload at reset IS part of the DRL pass.

CSV ``peak_rss_mb`` is the per-process DELTA peak (monitor peak minus the
RSS immediately before the representative run); the JSON per-run records
carry both delta and absolute. ``peak_gpu_mb`` is null: the measurement
host has no CUDA device (see hardware block).

Model-level cost (method-independent, measured once): parameter counts and
on-disk sizes for the frozen probe classifier, each frozen C4 checkpoint,
and the ResNet18 B-scan encoder (parameter count only — its weights are
the standard torchvision IMAGENET1K_V1 artifact, never a project
checkpoint), plus the QNet-vs-DuelingQNet parameter comparison at the
environment's state dimension.

No monetary cost is estimated: no reproducible price source exists for
this measurement host, so any currency figure would be fabricated.

Governance: validation split only (``common.check_val_split`` before any
read); no training, no tuning, no checkpoint substitution; every RNG is
seeded and recorded; outputs never enter the frozen result trees
(enforced by ``common.safe_output_path``).

Run from the repo root::

    PYTHONPATH=. ../../../tools/tools/python.exe \
        experiments/system_evaluation/computational_cost.py

Smoke test (tiny settings)::

    PYTHONPATH=. ../../../tools/tools/python.exe \
        experiments/system_evaluation/computational_cost.py \
        --volumes 2 --runs 2 --warmup 1 --out-dir /tmp/cc_smoke
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import psutil
import torch

import common
from src.env.oct_navigation_env import OCTNavigationEnv
from src.models.dqn import DuelingQNet, QNet
from src.training.validation import _greedy_action, _terminal_probs

# Frozen protocol constants (fixed before any measurement; never tuned).
# These definitions are identical to latency_eval.py (same parent spec).
RANDOM_K_SEED = 20261        # base seed; per-volume stream = seed + volume_idx
DRL_RESET_SEED = 4502        # == §14A controlled restart R2 (fraction 0.50)
DEFAULT_RUNS = 5             # measured repeats per (method, volume)
DEFAULT_WARMUP = 1           # unmeasured warmup passes

INDEX_METHODS = ("full_volume", "random_k", "uniform_k", "central_k")
DRL_METHODS = ("drl_C4-S1", "drl_C4-S2", "drl_C4-S3")
METHODS = INDEX_METHODS + DRL_METHODS

# Cost-matching K source: C4-S1's frozen validation trace (read-only).
K_TRACE_PATH = (common.REPO_ROOT / "runs" / "5c_level6" / "C4_step_high"
                / "seed1" / "val_traces_ep3000.jsonl")
VAL_CSV = common.SPLITS_DIR / "val.csv"

CSV_FIELDS = [
    "method", "volume_id", "total_scans", "visited_scans", "selected_scans",
    "inspection_ratio", "selection_ratio", "scan_reduction_percent",
    "total_inference_ms", "peak_rss_mb", "peak_gpu_mb",
]


# ---------------------------------------------------------------------------
# index-baseline definitions (identical to latency_eval.py)
# ---------------------------------------------------------------------------

def load_k_per_volume(trace_path: Path = K_TRACE_PATH) -> dict[str, int]:
    """Cost-matching K per volume from C4-S1's frozen validation trace.

    K_v = ceil(mean over restarts of unique selected count); volumes absent
    from the trace fall back to K=1. Read-only access to the frozen run
    artifact; identical to latency_eval.load_k_per_volume.
    """
    per_volume: dict[str, list[int]] = {}
    if trace_path.is_file():
        with open(trace_path, encoding="utf-8") as f:
            for line in f:
                rec = json.loads(line)
                sel = list(dict.fromkeys(int(i) for i in rec["selected_indices"]))
                per_volume.setdefault(str(rec["volume_id"]), []).append(len(sel))
    return {v: max(1, int(math.ceil(float(np.mean(ks)))))
            for v, ks in per_volume.items()}


def _baseline_indices(method: str, n: int, k: int,
                      volume_idx: int) -> np.ndarray:
    """The inspected/evidence index set of an index baseline (sorted, unique).

    The random_k stream is a FRESH np.random.default_rng(RANDOM_K_SEED +
    volume_idx) per call, so every repeat draws the identical index set.
    """
    if method == "full_volume":
        return np.arange(n)
    k = max(1, min(int(k), n))
    if method == "random_k":
        rng = np.random.default_rng(RANDOM_K_SEED + int(volume_idx))
        return np.sort(rng.choice(n, size=k, replace=False))
    if method == "uniform_k":
        return np.unique(np.rint(np.linspace(0, n - 1, k)).astype(int))
    if method == "central_k":
        start = min(max(0, n // 2 - k // 2), n - k)
        return np.arange(start, start + k)
    raise ValueError(f"unknown index baseline {method!r}")


def _index_volume_pass(volume_id: str, method: str, k: int, volume_idx: int,
                       clf) -> dict:
    """One index-baseline pass: embedding load -> index set -> classifier."""
    seg = {"load_ms": 0.0, "nav_ms": 0.0, "q_forward_ms": 0.0, "clf_ms": 0.0}
    t0 = time.perf_counter()
    emb, _burden = common.load_embeddings(volume_id)
    seg["load_ms"] = (time.perf_counter() - t0) * 1000.0
    n = int(emb.shape[0])

    t0 = time.perf_counter()
    idx = _baseline_indices(method, n, k, volume_idx)
    seg["nav_ms"] = (time.perf_counter() - t0) * 1000.0

    t0 = time.perf_counter()
    g = torch.from_numpy(emb[idx].mean(axis=0)).float().unsqueeze(0)
    torch.softmax(clf(g), dim=-1)
    seg["clf_ms"] = (time.perf_counter() - t0) * 1000.0

    visited = int(idx.shape[0])
    return {"total_scans": n, "visited_scans": visited,
            "selected_scans": visited, "segments": seg}


# ---------------------------------------------------------------------------
# DRL passes (single deterministic frozen episode per run, timed)
# ---------------------------------------------------------------------------

def _drl_volume_pass(env: OCTNavigationEnv, actor, volume_idx: int,
                     n: int) -> dict:
    """One DRL volume pass: one frozen greedy episode, timed.

    Reset seed DRL_RESET_SEED (4502) and start_pos = N//2 for every run of
    every volume — the §14A controlled middle stratum, identical to
    latency_eval.py. Segment meanings: load = env.reset (the env-internal
    embedding file load); nav = episode step-loop wall time (env dynamics +
    the frozen probe evaluations on SELECT/STOP); q_forward = decision-
    network forward time inside nav (the policy overhead); clf = terminal
    probe probabilities (validation._terminal_probs semantics; a zero-select
    truncation contributes no classifier call and clf_ms stays 0.0).
    """
    seg = {"load_ms": 0.0, "nav_ms": 0.0, "q_forward_ms": 0.0, "clf_ms": 0.0}

    t0 = time.perf_counter()
    state, _ = env.reset(seed=DRL_RESET_SEED,
                         options={"volume_idx": int(volume_idx),
                                  "start_pos": int(n) // 2})
    seg["load_ms"] = (time.perf_counter() - t0) * 1000.0

    t0 = time.perf_counter()
    while True:
        tq = time.perf_counter()
        action = _greedy_action(actor, state)
        seg["q_forward_ms"] += (time.perf_counter() - tq) * 1000.0
        state, _, terminated, truncated, _ = env.step(action)
        if terminated or truncated:
            break
    seg["nav_ms"] = (time.perf_counter() - t0) * 1000.0

    if len(env.selected) > 0:
        t0 = time.perf_counter()
        _terminal_probs(env)
        seg["clf_ms"] = (time.perf_counter() - t0) * 1000.0

    return {"total_scans": int(env.n),
            "visited_scans": len(env.unique_visited),
            "selected_scans": len(env.selected),
            "segments": seg,
            "termination_type": env.termination_type,
            "n_decisions": int(env.t)}


# ---------------------------------------------------------------------------
# measured-run wrapper (warmup + repeats + RSS/GPU monitors)
# ---------------------------------------------------------------------------

def _measure(pass_fn, runs: int, warmup: int) -> dict:
    """Warmup passes, then `runs` measured passes; representative = first."""
    for _ in range(warmup):
        pass_fn()
    proc = psutil.Process()
    totals_ms: list[float] = []
    representative = None
    rss_baseline_mb = peak_abs_mb = None
    gpu_mb = None
    for rep in range(runs):
        if rep == 0:
            rss_baseline_mb = proc.memory_info().rss / (1024 ** 2)
            with common.PeakRssMonitor() as mon:
                common.synchronize()
                t0 = time.perf_counter()
                representative = pass_fn()
                common.synchronize()
                totals_ms.append((time.perf_counter() - t0) * 1000.0)
            peak_abs_mb = mon.peak_mb
            gpu_mb = common.peak_gpu_mb()
        else:
            common.synchronize()
            t0 = time.perf_counter()
            pass_fn()
            common.synchronize()
            totals_ms.append((time.perf_counter() - t0) * 1000.0)
    out = dict(representative)
    out["total_inference_ms"] = float(statistics.median(totals_ms))
    out["all_runs_ms"] = [float(t) for t in totals_ms]
    out["rss_baseline_mb"] = rss_baseline_mb
    out["peak_rss_absolute_mb"] = peak_abs_mb
    out["peak_rss_delta_mb"] = (None if peak_abs_mb is None
                                else peak_abs_mb - rss_baseline_mb)
    out["peak_gpu_mb"] = gpu_mb
    return out


def _csv_row(method: str, volume_id: str, measured: dict) -> dict:
    n = measured["total_scans"]
    visited = measured["visited_scans"]
    selected = measured["selected_scans"]
    return {
        "method": method,
        "volume_id": volume_id,
        "total_scans": n,
        "visited_scans": visited,
        "selected_scans": selected,
        "inspection_ratio": visited / n,
        "selection_ratio": selected / n,
        "scan_reduction_percent": (1.0 - visited / n) * 100.0,
        "total_inference_ms": measured["total_inference_ms"],
        "peak_rss_mb": measured["peak_rss_delta_mb"],
        "peak_gpu_mb": measured["peak_gpu_mb"],
    }


# ---------------------------------------------------------------------------
# model-level cost table (method-independent, measured once)
# ---------------------------------------------------------------------------

def _param_count(state_dict) -> int:
    return int(sum(int(v.numel()) for v in state_dict.values()))


def _model_size_table(state_dim: int) -> dict:
    """Parameter counts and on-disk sizes of every frozen model artifact."""
    table: dict = {}

    clf_payload = torch.load(common.CLASSIFIER_PATH, weights_only=True)
    table["classifier"] = {
        "path": "checkpoints/classifier.pt",
        "file_bytes": common.CLASSIFIER_PATH.stat().st_size,
        "md5": common.classifier_md5(),
        "parameters": _param_count(clf_payload["classifier"]),
    }

    registry = common.model_registry()
    c4 = {}
    for model_id, spec in registry.items():
        ckpt_path = common.REPO_ROOT / spec.checkpoint_path
        payload = torch.load(ckpt_path, weights_only=True)
        c4[model_id] = {
            "path": spec.checkpoint_path,
            "file_bytes": ckpt_path.stat().st_size,
            "sha256": spec.checkpoint_sha256,
            "checkpoint_episode": spec.checkpoint_episode,
            "checkpoint_keys": sorted(payload.keys()),
            "q_parameters": _param_count(payload["q"]),
            "q_architecture": ("DuelingQNet" if any(
                k.split(".", 1)[0] in ("body", "value", "advantage")
                for k in payload["q"]) else "QNet"),
        }
    table["c4_agents"] = c4

    from src.models.encoder import BScanEncoder

    encoder = BScanEncoder(pretrained=True)
    table["resnet18_encoder"] = {
        "parameters": int(sum(p.numel() for p in encoder.parameters())),
        "file_bytes": None,
        "note": ("weights are the standard torchvision ResNet18 "
                 "IMAGENET1K_V1 artifact (conv1 averaged to one OCT "
                 "channel); no project checkpoint exists, so only the "
                 "parameter count is reported"),
    }

    qnet = QNet(state_dim)
    dueling = DuelingQNet(state_dim)
    table["qnet_vs_dueling"] = {
        "state_dim": int(state_dim),
        "qnet_parameters": int(sum(p.numel() for p in qnet.parameters())),
        "dueling_qnet_parameters": int(sum(p.numel()
                                           for p in dueling.parameters())),
    }
    table["qnet_vs_dueling"]["dueling_extra_parameters"] = (
        table["qnet_vs_dueling"]["dueling_qnet_parameters"]
        - table["qnet_vs_dueling"]["qnet_parameters"])
    return table


# ---------------------------------------------------------------------------
# CPU utilization (descriptive only)
# ---------------------------------------------------------------------------

def _cpu_utilization_sample(full_pass_fn, drl_pass_fn) -> dict:
    """psutil.cpu_percent around one full-volume and one DRL volume pass.

    interval=None semantics: each sample is the system-wide utilization
    since the previous call, i.e. approximately over the pass just run.
    Descriptive only — not a controlled benchmark.
    """
    psutil.cpu_percent(interval=None, percpu=False)  # prime the counter
    full_pass_fn()
    full_cpu = psutil.cpu_percent(interval=None, percpu=False)
    drl_pass_fn()
    drl_cpu = psutil.cpu_percent(interval=None, percpu=False)
    return {
        "full_volume_cpu_percent": float(full_cpu),
        "drl_cpu_percent": float(drl_cpu),
        "note": ("system-wide psutil.cpu_percent(interval=None) sampled "
                 "immediately after one representative pass each; "
                 "descriptive only, no inferential claim"),
    }


# ---------------------------------------------------------------------------
# aggregation
# ---------------------------------------------------------------------------

def _per_method_aggregates(rows: list[dict]) -> dict:
    agg = {}
    for method in METHODS:
        mr = [r for r in rows if r["method"] == method]
        if not mr:
            continue
        deltas = [r["peak_rss_delta_mb"] for r in mr
                  if r["peak_rss_delta_mb"] is not None]
        absolutes = [r["peak_rss_absolute_mb"] for r in mr
                     if r["peak_rss_absolute_mb"] is not None]
        agg[method] = {
            "n_volumes": len(mr),
            "mean_visited_scans": float(np.mean(
                [r["visited_scans"] for r in mr])),
            "mean_selected_scans": float(np.mean(
                [r["selected_scans"] for r in mr])),
            "mean_inspection_ratio": float(np.mean(
                [r["inspection_ratio"] for r in mr])),
            "mean_scan_reduction_percent": float(np.mean(
                [r["scan_reduction_percent"] for r in mr])),
            "mean_total_inference_ms": float(np.mean(
                [r["total_inference_ms"] for r in mr])),
            "median_total_inference_ms": float(statistics.median(
                [r["total_inference_ms"] for r in mr])),
            "peak_rss_delta_mb_mean": (float(np.mean(deltas))
                                       if deltas else None),
            "peak_rss_delta_mb_max": (float(max(deltas))
                                      if deltas else None),
            "peak_rss_absolute_mb_max": (float(max(absolutes))
                                         if absolutes else None),
            "peak_gpu_mb": None,
        }
    return agg


def _full_vs_drl(rows: list[dict]) -> dict:
    """Measured full_volume vs DRL comparison (purely descriptive)."""
    full = [r for r in rows if r["method"] == "full_volume"]
    drl = [r for r in rows if r["method"].startswith("drl_")]
    mean_n = float(np.mean([r["total_scans"] for r in full]))
    drl_visited = float(np.mean([r["visited_scans"] for r in drl]))
    drl_selected = float(np.mean([r["selected_scans"] for r in drl]))
    full_ms = float(np.mean([r["total_inference_ms"] for r in full]))
    drl_ms = float(np.mean([r["total_inference_ms"] for r in drl]))
    overhead_ms = float(np.mean([r["segments"]["q_forward_ms"]
                                 for r in drl]))
    fewer_scans = mean_n - drl_visited
    gross_saving_ms = full_ms - (drl_ms - overhead_ms)
    net_ms = full_ms - drl_ms
    if net_ms > 0:
        direction = "drl_faster_than_full_volume"
    elif net_ms < 0:
        direction = "drl_slower_than_full_volume"
    else:
        direction = "similar"
    return {
        "full_volume_mean_scans_inspected": mean_n,
        "drl_mean_scans_inspected": drl_visited,
        "drl_mean_scans_selected": drl_selected,
        "fewer_scans_inspected_per_volume": fewer_scans,
        "scan_reduction_vs_full_volume_percent":
            (fewer_scans / mean_n) * 100.0 if mean_n else None,
        "embedding_load_ms": {
            "full_volume": float(np.mean(
                [r["segments"]["load_ms"] for r in full])),
            "drl": float(np.mean([r["segments"]["load_ms"] for r in drl])),
            "note": ("embeddings are frozen precomputed artifacts; each "
                     "pass loads the volume's whole embedding file once "
                     "(for DRL, inside env.reset). The scan-level saving "
                     "(fewer scans inspected) would additionally remove "
                     "one ResNet18 forward per skipped scan in a "
                     "deployment without precomputed embeddings; that "
                     "encoder cost is not re-measured here (frozen "
                     "embeddings) — see model_sizes.resnet18_encoder."),
        },
        "classifier_ms": {
            "full_volume": float(np.mean(
                [r["segments"]["clf_ms"] for r in full])),
            "drl_terminal": float(np.mean(
                [r["segments"]["clf_ms"] for r in drl])),
            "note": ("one forward per volume for full_volume; one terminal "
                     "forward per episode for DRL, skipped entirely on "
                     "zero-select truncations (plus per-SELECT probe "
                     "forwards, counted inside DRL navigation time)."),
        },
        "drl_decision_network_overhead_ms_per_volume": overhead_ms,
        "gross_saving_ms": gross_saving_ms,
        "net_latency_effect_ms": net_ms,
        "direction": direction,
        "note": ("net = full_volume mean total inference time minus DRL "
                 "mean total inference time = gross saving minus measured "
                 "decision-network overhead; purely descriptive — faster, "
                 "similar, and slower are all scientifically valid "
                 "outcomes."),
    }


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Phase 6 system evaluation — computational cost.")
    p.add_argument("--volumes", type=int, default=0,
                   help="limit the cohort to the first N labeled validation "
                        "volumes (0 = all 18; smoke-test override)")
    p.add_argument("--runs", type=int, default=DEFAULT_RUNS,
                   help="measured repeats per (method, volume); median "
                        f"reported (default {DEFAULT_RUNS})")
    p.add_argument("--warmup", type=int, default=DEFAULT_WARMUP,
                   help=f"unmeasured warmup passes (default {DEFAULT_WARMUP})")
    p.add_argument("--out-dir", type=str, default=None,
                   help="output directory (default results/system_evaluation)")
    return p.parse_args(argv)


@torch.no_grad()
def main(argv=None) -> dict:
    args = parse_args(argv)
    common.ensure_output_dirs()
    out_dir = (Path(args.out_dir) if args.out_dir is not None
               else common.RESULTS_DIR)

    common.check_val_split(VAL_CSV)        # validation-only, before any read
    cohort = common.load_labeled_val_volumes()
    if args.volumes:
        cohort = cohort[: args.volumes]
    k_per_volume = load_k_per_volume()

    clf = common.load_classifier()
    env = OCTNavigationEnv(common.EMB_DIR, VAL_CSV, classifier=clf,
                           random_start=True, device=common.DEVICE,
                           **common.c4_env_kwargs())
    state_dim = int(env.observation_space.shape[0])

    actors = {}
    for method in DRL_METHODS:
        model_id = method.split("_", 1)[1]
        actor, _ckpt = common.load_frozen_actor(model_id, state_dim)
        actors[method] = actor

    rows: list[dict] = []
    for method in METHODS:
        for v_idx, rec in enumerate(cohort):
            name = str(rec["name"])
            n = int(rec["n_slices"])
            if method in DRL_METHODS:
                pass_fn = lambda: _drl_volume_pass(env, actors[method],
                                                   v_idx, n)
            else:
                k = k_per_volume.get(name, 1)
                pass_fn = lambda: _index_volume_pass(name, method, k,
                                                     v_idx, clf)
            measured = _measure(pass_fn, args.runs, args.warmup)
            row = _csv_row(method, name, measured)
            row["segments"] = measured["segments"]
            row["all_runs_ms"] = measured["all_runs_ms"]
            row["rss_baseline_mb"] = measured["rss_baseline_mb"]
            row["peak_rss_absolute_mb"] = measured["peak_rss_absolute_mb"]
            row["peak_rss_delta_mb"] = measured["peak_rss_delta_mb"]
            if method in DRL_METHODS:
                row["termination_type"] = measured["termination_type"]
                row["n_decisions"] = measured["n_decisions"]
            rows.append(row)

    # CPU utilization around one full-volume and one DRL pass (descriptive)
    first = str(cohort[0]["name"])
    cpu_block = _cpu_utilization_sample(
        lambda: _index_volume_pass(first, "full_volume", 0, 0, clf),
        lambda: _drl_volume_pass(env, actors["drl_C4-S1"], 0,
                                 int(cohort[0]["n_slices"])))

    csv_rows = [{k: r[k] for k in CSV_FIELDS} for r in rows]
    result = {
        "script": "experiments/system_evaluation/computational_cost.py",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "hardware": common.hardware_info(),
        "protocol": {
            "cohort": "labeled validation volumes (val.csv), fixed CSV order",
            "n_volumes": len(cohort),
            "volume_ids": [str(r["name"]) for r in cohort],
            "methods": list(METHODS),
            "runs_per_method_volume": args.runs,
            "warmup_passes": args.warmup,
            "reported_time": "median total inference ms over measured runs",
            "representative_run": ("first measured run: scan counts, peak "
                                   "RSS, segment timings"),
            "random_k_base_seed": RANDOM_K_SEED,
            "random_k_per_volume_seed": "RANDOM_K_SEED + volume_idx",
            "drl_reset_seed": DRL_RESET_SEED,
            "drl_start_pos": ("N // 2 (== §14A controlled stratum R2, "
                              "start_fraction 0.50, seed 4502); identical "
                              "to latency_eval.py"),
            "matched_k_definition": ("K_v = max(1, ceil(mean unique selected "
                                     "count over restarts)) from C4-S1's "
                                     "frozen validation trace; fallback "
                                     "K=1; identical to latency_eval.py"),
            "k_trace_path": str(K_TRACE_PATH),
            "k_per_volume": {str(r["name"]): k_per_volume.get(str(r["name"]), 1)
                             for r in cohort},
            "csv_peak_rss_mb": ("per-process DELTA peak (PeakRssMonitor "
                                "peak minus RSS immediately before the "
                                "representative run); JSON per-run records "
                                "also carry the absolute peak"),
            "classifier_md5": common.classifier_md5(),
            "env_config": common.c4_env_kwargs(),
        },
        "monetary_cost": None,
        "monetary_cost_note": ("no reproducible price source exists for "
                               "this measurement host; a monetary estimate "
                               "is deliberately omitted rather than "
                               "fabricated"),
        "peak_gpu_mb": None,
        "peak_gpu_note": ("host has no CUDA device "
                          "(hardware.cuda_available = false)"),
        "model_sizes": _model_size_table(state_dim),
        "cpu_utilization": cpu_block,
        "per_method": _per_method_aggregates(rows),
        "full_vs_drl": _full_vs_drl(rows),
        "per_run": rows,
        "notes": [
            "visited_scans: unique visited B-scans (=N for full_volume, =K "
            "for the index baselines); selected_scans: unique SELECTed "
            "B-scans. For index baselines the inspected set IS the evidence "
            "set, so visited == selected.",
            "DRL episodes are deterministic: fixed reset seed 4502 and "
            "start_pos = N//2 for every run of every volume (the §14A "
            "controlled middle stratum), so repeats only stabilize timing.",
            "A DRL episode truncating with zero selections contributes no "
            "classifier cost (the empty pooled vector is never classified); "
            "affected representative runs: "
            f"{sum(1 for r in rows if r['method'].startswith('drl_') and r['selected_scans'] == 0)}.",
            "All DRL runs share one long-lived environment instance; the "
            "one-time env construction (val.csv read) is process-level "
            "cost and excluded from every per-volume pass (latency_eval.py "
            "attributes it per run instead — the totals differ by that "
            "constant).",
        ],
    }

    common.write_csv(out_dir / "computational_cost.csv", CSV_FIELDS, csv_rows)
    common.write_json(out_dir / "computational_cost.json", result)
    return result


if __name__ == "__main__":
    main()
