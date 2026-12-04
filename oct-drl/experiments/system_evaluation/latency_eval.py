"""Phase 6 system evaluation — latency / response-time measurement.

Measures end-to-end and per-component inference latency of the frozen
pipeline on the 18-volume labeled validation cohort (validation-only;
``data/splits/test.csv`` is never read and the frozen result trees are
never written — enforced by ``common``).

Methods (labels are binding):

- ``full_volume``   — classifier over the mean of ALL N embeddings; the
  no-navigation ceiling-cost reference.
- ``random_k``      — K distinct uniform-random indices (numpy
  ``default_rng``, seed recorded), mean-pool, classify. K per volume is
  cost-matched to the agent: the ceil of the mean unique-selected count
  of C4-S1's frozen validation trace
  (``runs/5c_level6/C4_step_high/seed1/val_traces_ep3000.jsonl``),
  fallback K=1 for volumes absent from the trace.
- ``uniform_k``     — K evenly spaced indices (np.linspace, round, unique).
- ``central_k``     — K consecutive indices centered on N//2.
- ``drl_C4-S1/S2/S3`` — full frozen greedy episode in OCTNavigationEnv
  (Reward V2, ``common.c4_env_kwargs()``), frozen actor via
  ``common.load_frozen_actor`` (path/size/SHA-256 verified by the §14A
  registry). Reset seed 4502 and start_pos = N//2 for EVERY run of EVERY
  volume — identical to the §14A controlled middle stratum
  (start_fraction 0.50, seed 4502), so latency variance is never
  confounded by trajectory variance. The greedy trajectory is fully
  deterministic under this fixed (seed, start_pos).

DRL component timing (per run):

- A embedding loading  — pure ``torch.load`` of the ``.emb.pt`` file.
- B environment init+reset — env construction + ``env.reset``. Note the
  env reloads the embeddings internally at reset (``env._load``); that
  internal load is part of B, while A isolates the pure deserialization
  cost. Both loads are inside the outer timer, so E = A+B+C+D holds.
- C navigation — all agent forward passes + ``env.step`` calls until
  termination/truncation. This includes the frozen probe evaluations the
  env performs on SELECT/STOP for Reward V2 — the deployed inference
  path, not an artifact.
- D classifier inference — ``_terminal_probs`` on the selected evidence.
- E end-to-end — independent outer timer around A..D.

Protocol: ``common.WARMUP_RUNS`` warm-up runs (discarded) then
``common.MEASURED_RUNS`` measured runs per (method, volume);
``common.synchronize()`` brackets every timed region (no-op on CPU, kept
for discipline). CSV rows use "" for components not applicable to a
method — never 0.

Run as::

    PYTHONPATH=. ../../../tools/tools/python.exe \
        experiments/system_evaluation/latency_eval.py

Smoke test (fast correctness check, NOT a measurement)::

    PYTHONPATH=. ../../../tools/tools/python.exe \
        experiments/system_evaluation/latency_eval.py \
        --volumes 2 --runs 2 --warmup 1 --micro-runs 20 --micro-warmup 5 \
        --out-dir /tmp/latency_smoke
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from experiments.system_evaluation import common
from src.env.oct_navigation_env import OCTNavigationEnv
from src.models.dqn import DuelingQNet, QNet
from src.models.encoder import BScanEncoder
from src.training.validation import _greedy_action, _terminal_probs

METHODS = ("full_volume", "random_k", "uniform_k", "central_k",
           "drl_C4-S1", "drl_C4-S2", "drl_C4-S3")
DRL_MODEL_IDS = ("C4-S1", "C4-S2", "C4-S3")

# Frozen protocol constants (fixed before any run; never tuned).
RANDOM_K_SEED = 20261   # base seed; per-volume stream = seed + volume_idx
DRL_RESET_SEED = 4502   # == §14A controlled restart R2 (start fraction 0.50)
MICRO_TORCH_SEED = 7    # microbenchmark input generation
MICRO_WARMUP = 50
MICRO_RUNS = 1000

K_TRACE_PATH = (common.REPO_ROOT / "runs" / "5c_level6" / "C4_step_high"
                / "seed1" / "val_traces_ep3000.jsonl")
VAL_CSV = common.SPLITS_DIR / "val.csv"

CSV_FIELDS = ("method", "volume_id", "run_index", "visited_scans",
              "selected_scans", "total_latency_ms", "navigation_latency_ms",
              "classifier_latency_ms", "embedding_latency_ms")

ARCH_MICROBENCH_NOTES = [
    "Double DQN differs from DQN only in the TRAINING target; inference "
    "forward passes are identical, so no separate Double-DQN inference "
    "latency exists.",
    "Trained checkpoints exist only for the frozen dueling-double C4 "
    "configuration, so end-to-end policy latency for other variants is "
    "unavailable without retraining (out of scope); this microbenchmark "
    "quantifies the pure per-decision network cost instead.",
    "QNet/DuelingQNet are randomly initialized here: forward-pass latency "
    "depends on architecture, not weights. Batch=1, CPU, "
    f"{MICRO_WARMUP} warm-up + {MICRO_RUNS} measured forwards "
    "(frozen defaults).",
]


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def _ms(t0: float) -> float:
    common.synchronize()
    return (time.perf_counter() - t0) * 1e3


def _tic() -> float:
    common.synchronize()
    return time.perf_counter()


def load_k_per_volume(trace_path: Path = K_TRACE_PATH) -> dict[str, int]:
    """Cost-matching K per volume from C4-S1's frozen validation trace.

    K_v = ceil(mean over restarts of unique selected count); volumes absent
    from the trace fall back to K=1. Read-only access to results/ runs.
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


def baseline_indices(kind: str, n: int, k: int, volume_idx: int) -> np.ndarray:
    """Deterministic index set for the K-matched baselines."""
    k = max(1, min(int(k), int(n)))
    if kind == "random_k":
        rng = np.random.default_rng(RANDOM_K_SEED + int(volume_idx))
        return np.sort(rng.choice(n, size=k, replace=False))
    if kind == "uniform_k":
        return np.unique(np.rint(np.linspace(0, n - 1, k)).astype(int))
    if kind == "central_k":
        start = min(max(0, n // 2 - k // 2), n - k)
        return np.arange(start, start + k)
    raise ValueError(f"unknown baseline kind {kind!r}")


@torch.no_grad()
def _classify_pooled(clf, emb: np.ndarray, idxs: np.ndarray) -> list[float]:
    """Mean-pool the chosen embeddings and classify (repo convention)."""
    z = torch.from_numpy(np.asarray(emb[idxs], dtype=np.float32))
    probs = torch.softmax(clf(z), dim=-1).reshape(-1)
    return [float(probs[0]), float(probs[1])]


# ---------------------------------------------------------------------------
# per-run measurements
# ---------------------------------------------------------------------------

def _run_embedding_method(method: str, clf, volume_id: str, n: int, k: int,
                          volume_idx: int) -> dict:
    """One measured run of full_volume / random_k / uniform_k / central_k."""
    t_total = _tic()
    t0 = _tic()
    emb, _burden = common.load_embeddings(volume_id)   # A: embedding load
    emb_ms = _ms(t0)
    idxs = (np.arange(n) if method == "full_volume"
            else baseline_indices(method, n, k, volume_idx))
    t0 = _tic()
    _classify_pooled(clf, emb, idxs)                   # D: pool + classify
    cls_ms = _ms(t0)
    total_ms = _ms(t_total)
    return {"visited_scans": int(len(idxs)), "selected_scans": int(len(idxs)),
            "total_latency_ms": total_ms, "navigation_latency_ms": None,
            "classifier_latency_ms": cls_ms, "embedding_latency_ms": emb_ms,
            "n_decisions": None}


@torch.no_grad()
def _run_drl_episode(actor, clf, volume_id: str, volume_idx: int, n: int
                     ) -> dict:
    """One measured frozen greedy episode (components A-E, see docstring)."""
    t_total = _tic()
    t0 = _tic()                                        # A: embedding load
    torch.load(common.EMB_DIR / f"{volume_id}.emb.pt", weights_only=True)
    emb_ms = _ms(t0)

    t0 = _tic()                                        # B: env init + reset
    env = OCTNavigationEnv(common.EMB_DIR, VAL_CSV, classifier=clf,
                           random_start=True, device=common.DEVICE,
                           **common.c4_env_kwargs())
    state, _ = env.reset(seed=DRL_RESET_SEED,
                         options={"volume_idx": int(volume_idx),
                                  "start_pos": int(n) // 2})
    reset_ms = _ms(t0)

    t0 = _tic()                                        # C: navigation
    while True:
        action = _greedy_action(actor, state)
        state, _, terminated, truncated, _ = env.step(action)
        if terminated or truncated:
            break
    nav_ms = _ms(t0)

    if len(env.selected) > 0:                          # D: terminal probs
        t0 = _tic()
        _terminal_probs(env)
        cls_ms = _ms(t0)
    else:
        # zero-select truncation: no diagnostic representation exists; the
        # empty pooled vector is never classified (never fabricate a value)
        cls_ms = None
    total_ms = _ms(t_total)                            # E: outer timer
    return {"visited_scans": int(len(env.unique_visited)),
            "selected_scans": int(len(env.selected)),
            "total_latency_ms": total_ms, "navigation_latency_ms": nav_ms,
            "classifier_latency_ms": cls_ms,
            "embedding_latency_ms": emb_ms + reset_ms,
            "_emb_pure_ms": emb_ms, "_reset_ms": reset_ms,
            "n_decisions": int(env.t),
            "_termination": env.termination_type}


# ---------------------------------------------------------------------------
# measurement driver
# ---------------------------------------------------------------------------

def measure_all(cohort: list[dict], clf, actors: dict, warmup: int, runs: int
                ) -> tuple[list[dict], list[dict]]:
    """Warm up then measure every (method, volume). Returns (csv_rows,
    internal_records) — internal records additionally carry component splits
    and decision counts used by the summary and figures."""
    k_per_volume = load_k_per_volume()
    csv_rows: list[dict] = []
    records: list[dict] = []
    for method in METHODS:
        actor = actors.get(method.removeprefix("drl_"))
        for volume_idx, vol in enumerate(cohort):
            volume_id, n = str(vol["name"]), int(vol["n_slices"])
            k = k_per_volume.get(volume_id, 1)

            def one_run():
                if actor is None:
                    return _run_embedding_method(method, clf, volume_id, n,
                                                 k, volume_idx)
                return _run_drl_episode(actor, clf, volume_id, volume_idx, n)

            for _ in range(warmup):                    # discarded
                one_run()
            for run_index in range(runs):
                rec = one_run()
                rec.update(method=method, volume_id=volume_id,
                           run_index=run_index)
                records.append(rec)
                csv_rows.append({f: ("" if rec.get(f) is None else rec.get(f))
                                 for f in CSV_FIELDS})
    return csv_rows, records


# ---------------------------------------------------------------------------
# summary
# ---------------------------------------------------------------------------

def _floats(records: list[dict], key: str) -> list[float]:
    return [float(r[key]) for r in records if r.get(key) is not None]


def _stats_or_none(samples: list[float]) -> dict | None:
    return common.latency_stats(samples) if samples else None


def summarize_method(records: list[dict]) -> dict:
    """Per-method summary: latency_stats over per-volume mean total
    latencies AND over all runs, plus the derived metrics."""
    per_volume_means = []
    for volume_id in sorted({r["volume_id"] for r in records}):
        vol = [r for r in records if r["volume_id"] == volume_id]
        per_volume_means.append(float(np.mean(_floats(vol, "total_latency_ms"))))
    all_totals = _floats(records, "total_latency_ms")
    latency_per_volume = (float(np.mean(per_volume_means))
                          if per_volume_means else None)
    per_decision = [r["navigation_latency_ms"] / r["n_decisions"]
                    for r in records
                    if r.get("navigation_latency_ms") is not None
                    and r.get("n_decisions")]
    per_visited = [r["total_latency_ms"] / r["visited_scans"]
                   for r in records if r["visited_scans"]]
    return {
        "per_volume_mean_total_latency": _stats_or_none(per_volume_means),
        "all_runs_total_latency": _stats_or_none(all_totals),
        "all_runs_navigation_latency": _stats_or_none(
            _floats(records, "navigation_latency_ms")),
        "all_runs_classifier_latency": _stats_or_none(
            _floats(records, "classifier_latency_ms")),
        "all_runs_embedding_latency": _stats_or_none(
            _floats(records, "embedding_latency_ms")),
        "derived": {
            "LatencyPerVolume_ms": latency_per_volume,
            "LatencyPerDecision_ms": (float(np.mean(per_decision))
                                      if per_decision else None),
            "LatencyPerVisitedScan_ms": (float(np.mean(per_visited))
                                         if per_visited else None),
            "ThroughputVolumesPerSecond": (1000.0 / latency_per_volume
                                           if latency_per_volume else None),
        },
    }


# ---------------------------------------------------------------------------
# architecture microbenchmark
# ---------------------------------------------------------------------------

@torch.no_grad()
def _bench_forward(module, x: torch.Tensor, warmup: int, runs: int) -> dict:
    """Pure forward-pass latency of one module, batch=1, CPU."""
    module.eval()
    for _ in range(warmup):
        module(x)
    samples = []
    for _ in range(runs):
        t0 = _tic()
        module(x)
        samples.append(_ms(t0))
    stats = common.latency_stats(samples)
    stats["n_parameters"] = int(sum(p.numel() for p in module.parameters()))
    stats["input_shape"] = list(x.shape)
    return stats


def run_microbenchmark(state_dim: int, clf, warmup: int, runs: int) -> dict:
    """QNet vs DuelingQNet per-decision cost; VolumeClassifier and ResNet18
    BScanEncoder single-input cost. Clearly separated from the end-to-end
    measurements (see ARCH_MICROBENCH_NOTES)."""
    g = torch.Generator().manual_seed(MICRO_TORCH_SEED)
    state = torch.randn(1, state_dim, generator=g)
    pooled = torch.randn(1, 512, generator=g)
    scan = torch.randn(1, 1, 224, 224, generator=g)
    encoder = BScanEncoder(pretrained=True, freeze=True)
    encoder.eval()
    return {
        "QNet": _bench_forward(QNet(state_dim), state, warmup, runs),
        "DuelingQNet": _bench_forward(DuelingQNet(state_dim), state,
                                      warmup, runs),
        "VolumeClassifier": _bench_forward(clf, pooled, warmup, runs),
        "BScanEncoder_ResNet18": _bench_forward(encoder, scan, warmup, runs),
        "config": {"batch": 1, "device": common.DEVICE, "warmup": warmup,
                   "measured_forwards": runs, "state_dim": int(state_dim),
                   "torch_seed": MICRO_TORCH_SEED},
        "notes": ARCH_MICROBENCH_NOTES,
    }


# ---------------------------------------------------------------------------
# figures
# ---------------------------------------------------------------------------

def _plot_latency_per_volume(summaries: dict, out_path: Path) -> None:
    """Bar chart of per-method mean total latency with p95 error markers."""
    methods = [m for m in METHODS if summaries[m]["per_volume_mean_total_latency"]]
    means = [summaries[m]["per_volume_mean_total_latency"]["mean_ms"]
             for m in methods]
    p95s = [summaries[m]["per_volume_mean_total_latency"]["p95_ms"]
            for m in methods]
    plt.style.use("dark_background")
    fig, ax = plt.subplots(figsize=(9, 5), dpi=150)
    x = np.arange(len(methods))
    ax.bar(x, means, color="#4c9aff", edgecolor="#1c2b3a", linewidth=0.6,
           zorder=3)
    ax.errorbar(x, means, yerr=[[0.0] * len(methods),
                                [p - m for p, m in zip(p95s, means)]],
                fmt="none", ecolor="#ffab70", elinewidth=1.4, capsize=4,
                label="p95", zorder=4)
    ax.set_xticks(x, methods, rotation=20, ha="right")
    ax.set_ylabel("total latency per volume (ms)")
    ax.set_title("End-to-end latency per volume by method "
                 "(mean over per-volume means, p95 marker)")
    ax.grid(axis="y", alpha=0.25, zorder=0)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def _plot_drl_components(records: list[dict], out_path: Path) -> None:
    """Stacked A-D component bars per C4 seed (means over all runs)."""
    components = [("A embedding load", "_emb_pure_ms", "#4c9aff"),
                  ("B env init+reset", "_reset_ms", "#8ddb8c"),
                  ("C navigation", "navigation_latency_ms", "#ffab70"),
                  ("D classifier", "classifier_latency_ms", "#ff7b72")]
    methods = [f"drl_{m}" for m in DRL_MODEL_IDS]
    plt.style.use("dark_background")
    fig, ax = plt.subplots(figsize=(7, 5), dpi=150)
    x = np.arange(len(methods))
    bottom = np.zeros(len(methods))
    for label, key, color in components:
        vals = np.array([float(np.mean(_floats(
            [r for r in records if r["method"] == m], key)))
            for m in methods])
        ax.bar(x, vals, bottom=bottom, color=color, edgecolor="#1c2b3a",
               linewidth=0.6, label=label, zorder=3)
        bottom += vals
    ax.set_xticks(x, methods)
    ax.set_ylabel("latency (ms)")
    ax.set_title("DRL per-volume latency components (mean over runs)")
    ax.grid(axis="y", alpha=0.25, zorder=0)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--volumes", type=int, default=None,
                        help="limit cohort to the first N volumes (smoke)")
    parser.add_argument("--runs", type=int, default=common.MEASURED_RUNS,
                        help="measured runs per (method, volume)")
    parser.add_argument("--warmup", type=int, default=common.WARMUP_RUNS,
                        help="discarded warm-up runs per (method, volume)")
    parser.add_argument("--micro-runs", type=int, default=MICRO_RUNS)
    parser.add_argument("--micro-warmup", type=int, default=MICRO_WARMUP)
    parser.add_argument("--out-dir", type=Path, default=common.RESULTS_DIR)
    args = parser.parse_args()

    common.check_val_split(VAL_CSV)          # validation-only, before any read
    cohort = common.load_labeled_val_volumes()
    if args.volumes is not None:
        cohort = cohort[: int(args.volumes)]
    out_dir = common.safe_output_path(args.out_dir)
    fig_dir = common.safe_output_path(out_dir / "figures")
    fig_dir.mkdir(parents=True, exist_ok=True)

    clf = common.load_classifier()
    probe_env = OCTNavigationEnv(common.EMB_DIR, VAL_CSV, classifier=clf,
                                 random_start=True, device=common.DEVICE,
                                 **common.c4_env_kwargs())
    state_dim = int(probe_env.observation_space.shape[0])
    actors = {mid: common.load_frozen_actor(mid, state_dim)[0]
              for mid in DRL_MODEL_IDS}

    csv_rows, records = measure_all(cohort, clf, actors, args.warmup,
                                    args.runs)
    csv_path = common.write_csv(out_dir / "latency_results.csv",
                                list(CSV_FIELDS), csv_rows)

    n_zero_select = sum(1 for r in records
                        if r["method"].startswith("drl_")
                        and r["classifier_latency_ms"] is None)
    summaries = {m: summarize_method(
        [r for r in records if r["method"] == m]) for m in METHODS}
    microbench = run_microbenchmark(state_dim, clf, args.micro_warmup,
                                    args.micro_runs)

    registry = common.model_registry()
    payload = {
        "section": "system_evaluation/latency",
        "hardware_info": common.hardware_info(),
        "protocol": {
            "warmup_runs": int(args.warmup),
            "measured_runs": int(args.runs),
            "n_volumes": len(cohort),
            "cohort": [str(v["name"]) for v in cohort],
            "device": common.DEVICE,
            "frozen_defaults": {"warmup_runs": common.WARMUP_RUNS,
                                "measured_runs": common.MEASURED_RUNS},
        },
        "seeds": {
            "random_k_base_seed": RANDOM_K_SEED,
            "random_k_per_volume_seed": "RANDOM_K_SEED + volume_idx",
            "drl_reset_seed": DRL_RESET_SEED,
            "drl_start_pos": "N // 2 (== §14A controlled stratum R2, "
                             "start_fraction 0.50, seed 4502)",
            "microbench_torch_seed": MICRO_TORCH_SEED,
        },
        "frozen_artifacts": {
            "classifier_path": str(common.CLASSIFIER_PATH),
            "classifier_md5": common.classifier_md5(),
            "k_matching_trace": str(K_TRACE_PATH),
            "models": {mid: {"checkpoint_path": s.checkpoint_path,
                             "checkpoint_episode": s.checkpoint_episode,
                             "checkpoint_sha256": s.checkpoint_sha256}
                       for mid, s in registry.items()},
        },
        "run_counts": {m: {"warmup": int(args.warmup),
                           "measured": int(args.runs),
                           "measured_rows": sum(
                               1 for r in records if r["method"] == m)}
                       for m in METHODS},
        "methods": summaries,
        "architecture_microbenchmark": microbench,
        "notes": [
            "visited_scans: unique visited B-scans (=N for full_volume, =K "
            "for the index baselines); selected_scans: unique SELECTed "
            "B-scans. CSV component columns are '' where not applicable to "
            "a method — never 0. The CSV run_index column identifies the "
            "measured repetition (warm-up runs are discarded).",
            "DRL component B (env init+reset) includes the env-internal "
            "embedding reload (env._load at reset); component A isolates "
            "the pure torch.load deserialization cost. Both loads are "
            "inside the outer timer, so E = A+B+C+D holds. In the CSV, the "
            "DRL embedding_latency_ms column carries A+B combined (no "
            "separate column exists for B); the pure A/B split is kept in "
            "the summary figure drl_latency_components.png.",
            "DRL component C includes the frozen probe evaluations the env "
            "performs on SELECT/STOP for Reward V2 — the deployed "
            "inference path, not a measurement artifact.",
            "DRL episodes are deterministic: fixed reset seed "
            f"{DRL_RESET_SEED} and start_pos=N//2 for every measured run "
            "of a volume, so latency variance is not confounded by "
            "trajectory variance.",
            "Derived metrics: LatencyPerVolume = mean of per-volume mean "
            "total latencies; LatencyPerDecision = mean over runs of "
            "navigation_latency / n agent decisions (env steps), DRL only; "
            "LatencyPerVisitedScan = mean over runs of total_latency / "
            "visited_scans; ThroughputVolumesPerSecond = 1000 / "
            "LatencyPerVolume.",
            "A DRL episode truncating with zero selections contributes no "
            "classifier latency (the empty pooled vector is never "
            f"classified); affected runs: {n_zero_select}.",
        ],
    }
    json_path = common.write_json(out_dir / "latency_summary.json", payload)

    _plot_latency_per_volume(summaries,
                             fig_dir / "latency_per_volume_by_method.png")
    _plot_drl_components(records, fig_dir / "drl_latency_components.png")

    print(f"wrote {csv_path}")
    print(f"wrote {json_path}")
    print(f"wrote figures under {fig_dir}")


if __name__ == "__main__":
    main()
