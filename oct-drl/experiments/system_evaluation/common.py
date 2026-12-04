"""Shared conventions for the Phase 6 system-evaluation section.

This module is the single source of truth for:

- hardware / environment identification (recorded in every artifact);
- latency statistics (mean / median / std / min / max / p95, milliseconds);
- peak-RSS memory monitoring (psutil sampler thread);
- cohort and frozen-artifact loading (embeddings, classifier, C4 agents);
- output-path safety (this section may NEVER write into the frozen
  ``results/final_test/`` or ``results/5d_adaptivity/`` trees, and may
  never read ``data/splits/test.csv`` — the sole exception is
  ``security_safety_audit.check_split_leakage``, which is explicitly
  authorized by the Phase 6 tasking to read ID columns only).

All scripts in this section import these helpers instead of
re-implementing them, so measurements stay comparable.
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
import platform
import statistics
import threading
import time
from pathlib import Path

import numpy as np
import psutil
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
SECTION_DIR = Path(__file__).resolve().parent
RESULTS_DIR = REPO_ROOT / "results" / "system_evaluation"
REPORTS_DIR = REPO_ROOT / "reports" / "system_evaluation"

DATA_DIR = REPO_ROOT / "data"
EMB_DIR = DATA_DIR / "embeddings"
PROCESSED_DIR = DATA_DIR / "processed"
SPLITS_DIR = DATA_DIR / "splits"

CLASSIFIER_PATH = REPO_ROOT / "checkpoints" / "classifier.pt"
CLASSIFIER_MD5 = "76b468f6c7690f2669bb39de64f77fcd"

# Frozen measurement protocol constants (fixed before any run; never tuned).
WARMUP_RUNS = 10
MEASURED_RUNS = 50
DEVICE = "cpu"  # no CUDA device on the measurement host (see hardware_info)

# Frozen path deny-list: this section must never write here.
_FROZEN_WRITE_DENY = (
    (REPO_ROOT / "results" / "final_test").resolve(),
    (REPO_ROOT / "results" / "5d_adaptivity").resolve(),
)


# ---------------------------------------------------------------------------
# hardware / environment
# ---------------------------------------------------------------------------

def hardware_info() -> dict:
    """Identify the exact measurement host. Latency numbers from different
    hosts are not directly comparable; every artifact embeds this dict."""
    vm = psutil.virtual_memory()
    info = {
        "cpu_model": platform.processor() or _cpu_name_from_platform(),
        "cpu_cores_physical": psutil.cpu_count(logical=False),
        "cpu_cores_logical": psutil.cpu_count(logical=True),
        "ram_total_gb": round(vm.total / (1024 ** 3), 2),
        "gpu_model": None,
        "gpu_vram_gb": None,
        "cuda_available": bool(torch.cuda.is_available()),
        "os": f"{platform.system()} {platform.release()} ({platform.version()})",
        "python_version": platform.python_version(),
        "torch_version": torch.__version__,
        "torch_threads": torch.get_num_threads(),
        "measurement_device": DEVICE,
    }
    if torch.cuda.is_available():  # pragma: no cover - host has no GPU
        info["gpu_model"] = torch.cuda.get_device_name(0)
        props = torch.cuda.get_device_properties(0)
        info["gpu_vram_gb"] = round(props.total_memory / (1024 ** 3), 2)
    return info


def _cpu_name_from_platform() -> str:
    # platform.processor() is unreliable on Windows; read the registry-free
    # env var first, fall back to uname.
    return os.environ.get("PROCESSOR_IDENTIFIER", platform.uname().processor or "unknown")


# ---------------------------------------------------------------------------
# timing / statistics
# ---------------------------------------------------------------------------

def synchronize() -> None:
    """Sync point before/after timed regions (no-op on CPU, CUDA sync on GPU)."""
    if torch.cuda.is_available():  # pragma: no cover
        torch.cuda.synchronize()


def latency_stats(samples_ms: list[float]) -> dict:
    """Frozen latency summary: mean/median/std/min/max/p95 in milliseconds.

    std is the sample standard deviation (n-1); for a single sample it is 0.
    p95 uses linear interpolation (numpy default), matching the convention
    used elsewhere in the project.
    """
    xs = [float(s) for s in samples_ms]
    if not xs:
        raise ValueError("latency_stats requires at least one sample")
    return {
        "n": len(xs),
        "mean_ms": statistics.fmean(xs),
        "median_ms": statistics.median(xs),
        "std_ms": statistics.stdev(xs) if len(xs) > 1 else 0.0,
        "min_ms": min(xs),
        "max_ms": max(xs),
        "p95_ms": float(np.percentile(xs, 95, method="linear")),
    }


class PeakRssMonitor:
    """Sample the current process RSS in a background thread; report peak.

    Usage::

        with PeakRssMonitor() as mon:
            work()
        peak_mb = mon.peak_mb
    """

    def __init__(self, interval_s: float = 0.005):
        self._interval = interval_s
        self._proc = psutil.Process(os.getpid())
        self._peak = 0
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def _poll(self):
        while not self._stop.is_set():
            try:
                rss = self._proc.memory_info().rss
                if rss > self._peak:
                    self._peak = rss
            except psutil.Error:
                break
            self._stop.wait(self._interval)

    def __enter__(self) -> "PeakRssMonitor":
        self._peak = self._proc.memory_info().rss
        self._thread = threading.Thread(target=self._poll, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)
        return False

    @property
    def peak_mb(self) -> float:
        return self._peak / (1024 ** 2)


def peak_gpu_mb() -> float | None:
    """Peak allocated GPU memory in MB, or None when no CUDA device exists."""
    if not torch.cuda.is_available():
        return None
    return torch.cuda.max_memory_allocated() / (1024 ** 2)  # pragma: no cover


# ---------------------------------------------------------------------------
# data / frozen artifacts
# ---------------------------------------------------------------------------

def check_val_split(split_csv) -> Path:
    """Accept ONLY a file named exactly ``val.csv`` (project convention)."""
    p = Path(split_csv)
    if p.name != "val.csv":
        raise ValueError(
            f"system evaluation is validation-only: expected val.csv, got {p.name!r}"
        )
    return p


def load_labeled_val_volumes():
    """The official 18-volume labeled validation cohort (env convention:
    ``df[df.labeled]``), in CSV order. Returns a list of dicts with keys
    name, disease, n_slices, case_id, eye_id, label."""
    import pandas as pd

    df = pd.read_csv(SPLITS_DIR / "val.csv")
    df = df[df["labeled"].astype(bool)]
    cols = ["name", "disease", "n_slices", "case_id", "eye_id", "label"]
    return df[cols].to_dict("records")


def load_embeddings(volume_id: str):
    """Frozen per-scan embeddings + lesion burden for one volume.

    Returns (emb float32 (N,512) ndarray, burden float32 (N,) ndarray).
    Burden is POST-HOC evaluation information only — it must never enter an
    agent observation (frozen scientific rule).
    """
    d = torch.load(EMB_DIR / f"{volume_id}.emb.pt", weights_only=True)
    emb = d["emb"].numpy().astype(np.float32, copy=False)
    burden = d["burden"].numpy().astype(np.float32, copy=False)
    return emb, burden


def load_processed_volume(volume_id: str) -> dict:
    """Raw processed volume arrays (imgs uint8 (N,224,224), mask,
    lesion_burden, disease, name)."""
    d = np.load(PROCESSED_DIR / f"{volume_id}.npz")
    return {k: d[k] for k in d.files}


def load_classifier():
    """Frozen probe classifier, loaded exactly as src/training does."""
    from src.models.classifier import VolumeClassifier

    payload = torch.load(CLASSIFIER_PATH, weights_only=True)
    clf = VolumeClassifier()
    clf.load_state_dict(payload["classifier"])
    clf.eval()
    for p in clf.parameters():
        p.requires_grad_(False)
    return clf


def classifier_md5() -> str:
    return hashlib.md5(CLASSIFIER_PATH.read_bytes()).hexdigest()


def model_registry():
    """Frozen C4 model registry (C4-S1/S2/S3) from the §14A infrastructure."""
    from src.evaluation.adaptivity_analysis import MODEL_REGISTRY

    return MODEL_REGISTRY


def load_frozen_actor(model_id: str, state_dim: int):
    """Load a frozen C4 Q-network AFTER identity verification (expected path,
    size, SHA-256 via the §14A registry) and wrap it in the greedy-evaluation
    facade (no epsilon, no optimizer, no replay buffer).

    ``state_dim`` must come from the constructed environment's
    ``observation_space.shape[0]`` — exactly as the committed §14A pipeline
    does. Returns ``(actor, checkpoint_path)``.
    """
    from src.evaluation import adaptivity_analysis as aa

    spec = aa.MODEL_REGISTRY[model_id]
    ckpt_path = aa._verify_model(spec, REPO_ROOT)
    payload = torch.load(ckpt_path, weights_only=True)
    net = aa._load_q_network(payload["q"], state_dim, DEVICE)
    return aa._GreedyActor(net, DEVICE), ckpt_path


def c4_env_kwargs() -> dict:
    """The frozen C4 environment configuration (Reward V2 coefficients)."""
    from src.evaluation import adaptivity_analysis as aa

    return dict(aa.C4_ENV_KWARGS)


# ---------------------------------------------------------------------------
# output safety
# ---------------------------------------------------------------------------

def ensure_output_dirs() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)


def safe_output_path(path) -> Path:
    """Resolve ``path`` and refuse any location inside a frozen result tree."""
    p = Path(path).resolve()
    for frozen in _FROZEN_WRITE_DENY:
        if p == frozen or frozen in p.parents:
            raise ValueError(f"refusing to write into frozen tree: {p}")
    return p


def write_csv(path, fieldnames: list[str], rows: list[dict]) -> Path:
    p = safe_output_path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow(r)
    return p


def write_json(path, payload: dict) -> Path:
    p = safe_output_path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, default=_json_default)
    return p


def _json_default(o):
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    return str(o)
