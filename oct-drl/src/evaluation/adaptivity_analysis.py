"""Phase 5D-A1 — validation-only controlled identical-start adaptivity (§14A).

Implements, EXACTLY, the frozen protocol
``reports/05d_a0_adaptivity_protocol.md`` (FROZEN 2026-10-23, protocol commit
0bbc550), operationalizing the binding B1 §14(A)/§14(B) adaptivity criteria
without changing any threshold. This module COMPUTES the §14A statistics and
applies the frozen pass/fail thresholds; it performs no training, no
checkpoint selection, no TEST access, and never mutates agent epsilon (the
greedy actor exposes none).

VALIDATION-ONLY scope (binding)
-------------------------------

Every public entry point that takes a split path requires the split FILENAME
to be exactly "val.csv" — a pure string check performed BEFORE any file is
read. Anything else (the sealed held-out split, train.csv, arbitrary names)
raises ValueError before any read. ``results/final_test/`` is never read,
created, or written by this module.

Frozen model registry (protocol section B)
------------------------------------------

``MODEL_REGISTRY`` maps exactly three frozen model IDs (C4-S1, C4-S2, C4-S3)
to immutable ``ModelSpec`` identities (training seed, checkpoint episode,
repo-relative checkpoint path, byte size 5376401, SHA-256). The
production-facing API accepts ONLY a frozen model ID — no arbitrary
checkpoint paths, no globbing, no latest-checkpoint logic. The keyword-only
seam ``_model_spec_override`` exists ONLY for hermetic synthetic tests; it is
underscore-private and never weakens the production registry.

Binding pre-read verification order (protocol sections B/P)
-----------------------------------------------------------

Before ANY split content is read, in this exact order:

1. split basename == "val.csv"                            -> ValueError
2. model ID present in the frozen registry                -> ValueError
3. expected checkpoint path (repo-relative, no '..',
   resolves inside the repo, exists)                      -> RuntimeError /
                                                            FileNotFoundError
4. checkpoint file size matches the frozen size           -> RuntimeError
5. checkpoint SHA-256 matches the frozen hash             -> RuntimeError
6. classifier MD5 == CLASSIFIER_MD5, computed from the
   SUPPLIED classifier path (never assumed)               -> RuntimeError

Only after all six pass is the split read (at environment construction).
Additionally, if any validation volume has total lesion burden B_v <= 0 (or
missing burden), execution STOPs with an error whose message contains
"PROTOCOL CLARIFICATION REQUIRED" — no volume is ever silently excluded.

Controlled identical-start schedule (protocol section D)
--------------------------------------------------------

START_FRACTIONS = (0.25, 0.50, 0.75); start_pos(f, N) = min(N-1, floor(f*N))
(N = 512 -> 128/256/384). Frozen reset seeds R1/R2/R3 = 4501/4502/4503, the
SAME seed per stratum across all volumes and models. Every reset passes BOTH
the explicit volume index AND the overridden start_pos; the reset seed never
selects the volume. Greedy argmax-Q on CPU, evidence_noise = 0.0, no epsilon
mutation, no training/replay/optimizer updates.

Analysis structure
------------------

Trajectory generation (``run_adaptivity_analysis``) is separated from the
analysis math: ``analyze_model_traces`` consumes per-trajectory trace dicts
plus per-volume burden arrays and computes A1, A2, B, and the per-model
label, so synthetic tests can feed fabricated traces directly without any
environment, model, or file access. All helper functions are pure and
individually testable.

A1 (section F): per restart stratum, all unordered volume pairs; exact
full-sequence equality; per-stratum fractions plus the pooled fraction;
A1 PASS iff pooled <= 0.50 (inclusive). No CI, no independence assumptions.

A2 (sections G-I): per volume, the mean of the 3 restart
first_select_norm = first_select_index/(N-1) values is paired with
max_burden_norm = argmax(burden, lowest-index ties)/(N-1);
scipy.stats.spearmanr on the volume-level vectors; permutation null from a
FRESH np.random.default_rng(45) PER MODEL with 1000 unconditional
rng.permutation draws; null_p95 = np.percentile(nulls, 95, method="linear");
A2 PASS iff observed_rho > null_p95 STRICTLY; descriptive
p_empirical = (1 + count(null >= observed)) / 1001. Any trajectory without
a successful SELECT, or constant/undefined vectors, makes A2 NOT EVALUABLE
and A2 FAILS conservatively (no imputation, no dropping).

B (sections J-L): burden percentiles via within-volume average ranks for
ties (scipy.stats.rankdata), burden_percentile = (rank-1)/(N-1) in [0,1].
K = unique successful selected count per trajectory; K = 0 anywhere makes B
NOT EVALUABLE and B FAILS conservatively. Matched uniform-random baseline:
FRESH np.random.default_rng(46) PER MODEL, fixed consumption order volumes
(sorted by volume index) -> restarts R1,R2,R3 -> draws 1..1000, every draw
unconditional, rng.choice(N, K, replace=False) per draw. Aggregation
restart -> volume mean -> cohort mean for BOTH agent and baseline;
selected_relevance_advantage = agent_cohort - random_cohort; B PASS iff
advantage > 0.10 STRICTLY.

Labels (sections N/O): A = A1 AND A2. A+B -> ADAPTIVE_ACQUISITION_POLICY;
B only -> CONTENT_SENSITIVE_SELECTION; A only ->
STATE_DEPENDENT_POLICY_WITHOUT_DEMONSTRATED_RELEVANCE; neither ->
NO_DEMONSTRATED_ADAPTIVITY_OR_CONTENT_SENSITIVE_SELECTION. Method level over
the 3 frozen models: >=2/3 A&B -> ADAPTIVE_ACQUISITION_STABLE_ACROSS_SEEDS;
else >=2/3 B -> CONTENT_SENSITIVE_SELECTION_STABLE_ACROSS_SEEDS; else >=2/3
A -> STATE_DEPENDENT_NAVIGATION_STABLE_WITHOUT_DEMONSTRATED_RELEVANCE; else
ADAPTIVITY_EVIDENCE_UNSTABLE_ACROSS_SEEDS. No best-seed selection, no seed
dropping.

Frozen constants introduced by the protocol (recorded in every output
artifact; never tuning knobs)::

    START_FRACTIONS              = (0.25, 0.50, 0.75)
    CONTROLLED_RESET_SEEDS       = (4501, 4502, 4503)
    ADAPTIVITY_PERMUTATION_SEED  = 45
    N_PERMUTATIONS               = 1000
    ADAPTIVITY_RANDOM_SEED       = 46
    N_RANDOM_DRAWS               = 1000

The private keywords ``_n_permutations`` / ``_n_random_draws`` are TEST-ONLY
seams for hermetic synthetic fixtures (mirroring the ``_n_draws`` convention
of ``src/training/baselines.py``); reported §14A analysis always uses the
frozen constants. Importing this module has no side effects.
"""

from __future__ import annotations

import hashlib
import json
import math
import subprocess
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path
from types import MappingProxyType

import numpy as np
import torch
from scipy import stats as scipy_stats

from src.env.oct_navigation_env import ACTION_NAMES, OCTNavigationEnv
from src.models.dqn import DuelingQNet, QNet
from src.training.baselines import _load_classifier, _md5
from src.training.validation import _greedy_action

# --------------------------------------------------------------------------
# Frozen constants (protocol "Frozen constants"; binding, non-tunable)
# --------------------------------------------------------------------------
EXPECTED_SPLIT_NAME = "val.csv"
PROTOCOL_COMMIT = "0bbc550"

START_FRACTIONS = (0.25, 0.50, 0.75)          # R1, R2, R3 (section D)
CONTROLLED_RESET_SEEDS = (4501, 4502, 4503)   # R1, R2, R3 (section D)
ADAPTIVITY_PERMUTATION_SEED = 45              # A2 permutation null (section I)
N_PERMUTATIONS = 1000                         # A2 permutation null (section I)
ADAPTIVITY_RANDOM_SEED = 46                   # B matched baseline (section K)
N_RANDOM_DRAWS = 1000                         # B matched baseline (section K)

A1_IDENTICAL_FRACTION_THRESHOLD = 0.50   # A1 PASS iff pooled <= 0.50 (sec. M)
B_ADVANTAGE_THRESHOLD = 0.10             # B PASS iff advantage > 0.10 (sec. M)

CLASSIFIER_MD5 = "76b468f6c7690f2669bb39de64f77fcd"   # section B
CLASSIFIER_EXPECTED_PATH = "checkpoints/classifier.pt"

_REPO_ROOT = Path(__file__).resolve().parents[2]

# Frozen C4_step_high environment configuration (protocol section A; the same
# frozen values as the final configuration — duplicated here so this module
# never imports the sealed TEST evaluation module).
C4_ENV_KWARGS = MappingProxyType({
    "reward_version": "v2",
    "w_clinical": 1.0,
    "w_lesion": 2.0,
    "step_cost": 0.02,
    "revisit_pen": 0.05,
    "w_terminal": 1.0,
    "invalid_pen": 0.05,
    "evidence_noise": 0.0,
    "max_steps": 64,
})

# Action alphabet (section E): indices 0..7 of env action_history.
ACTION_ALPHABET = ("-32", "-8", "-1", "+1", "+8", "+32", "SELECT", "STOP")

# Per-model interpretation labels (section N) and method-level labels (O).
LABEL_ADAPTIVE_ACQUISITION_POLICY = "ADAPTIVE_ACQUISITION_POLICY"
LABEL_CONTENT_SENSITIVE_SELECTION = "CONTENT_SENSITIVE_SELECTION"
LABEL_STATE_DEPENDENT_NO_RELEVANCE = \
    "STATE_DEPENDENT_POLICY_WITHOUT_DEMONSTRATED_RELEVANCE"
LABEL_NO_ADAPTIVITY = \
    "NO_DEMONSTRATED_ADAPTIVITY_OR_CONTENT_SENSITIVE_SELECTION"
METHOD_ADAPTIVE_ACQUISITION_STABLE = "ADAPTIVE_ACQUISITION_STABLE_ACROSS_SEEDS"
METHOD_CONTENT_SENSITIVE_STABLE = \
    "CONTENT_SENSITIVE_SELECTION_STABLE_ACROSS_SEEDS"
METHOD_STATE_DEPENDENT_STABLE = \
    "STATE_DEPENDENT_NAVIGATION_STABLE_WITHOUT_DEMONSTRATED_RELEVANCE"
METHOD_ADAPTIVITY_UNSTABLE = "ADAPTIVITY_EVIDENCE_UNSTABLE_ACROSS_SEEDS"


# --------------------------------------------------------------------------
# Frozen model registry (protocol section B) — exactly three identities
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class ModelSpec:
    """Immutable binding identity of one frozen §14A model (section B)."""
    model_id: str
    training_seed: int
    checkpoint_episode: int
    checkpoint_path: str      # repo-relative POSIX path
    checkpoint_size: int      # bytes
    checkpoint_sha256: str


MODEL_REGISTRY = MappingProxyType({
    "C4-S1": ModelSpec(
        model_id="C4-S1", training_seed=1, checkpoint_episode=3000,
        checkpoint_path="runs/5c_level6/C4_step_high/seed1/checkpoints/agent_ep3000.pt",
        checkpoint_size=5376401,
        checkpoint_sha256="7dd9c56958226430500f59d3efbb5c7498146a22a3754097f4b883ef9f5b7609"),
    "C4-S2": ModelSpec(
        model_id="C4-S2", training_seed=2, checkpoint_episode=4500,
        checkpoint_path="runs/5c_level6/C4_step_high/seed2/checkpoints/agent_ep4500.pt",
        checkpoint_size=5376401,
        checkpoint_sha256="cdd7844517dbfaf9603e8dc8745a347a86cc059af2d05305ce32c0bb70c28d00"),
    "C4-S3": ModelSpec(
        model_id="C4-S3", training_seed=3, checkpoint_episode=4000,
        checkpoint_path="runs/5c_level6/C4_step_high/seed3/checkpoints/agent_ep4000.pt",
        checkpoint_size=5376401,
        checkpoint_sha256="b4bc1724324a4f9e29519eb201d156763c291d2d705193223e8203677e0479ef"),
})


# --------------------------------------------------------------------------
# Binding verification (order is part of the frozen contract, sections B/P)
# --------------------------------------------------------------------------
def _check_val_split(split_csv) -> Path:
    """(1) Accept only val.csv; reject anything else before ANY file read."""
    p = Path(split_csv)
    if p.name != EXPECTED_SPLIT_NAME:
        raise ValueError(
            f"§14A adaptivity analysis accepts only {EXPECTED_SPLIT_NAME!r}; "
            f"got {p.name!r}. train/held-out/arbitrary splits are rejected "
            "before reading.")
    return p


def _sha256(path) -> str:
    """Actual SHA-256 hex digest of the file (computed, never assumed)."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _resolve_checkpoint(spec: ModelSpec, repo_root) -> Path:
    """(3) The on-disk checkpoint must be exactly the frozen registry path."""
    rel = Path(spec.checkpoint_path)
    if rel.is_absolute() or ".." in rel.parts:
        raise RuntimeError(
            f"registry checkpoint path {spec.checkpoint_path!r} must be a "
            "repo-relative path without '..'; STOP before §14A execution.")
    root = Path(repo_root)
    ckpt = root / rel
    try:
        resolved_rel = ckpt.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        raise RuntimeError(
            f"checkpoint {ckpt} resolves outside repo root {root}; STOP "
            "before §14A execution.") from None
    if resolved_rel != rel.as_posix():
        raise RuntimeError(
            f"checkpoint path mismatch: registry expects {rel.as_posix()!r}, "
            f"resolved {resolved_rel!r}; STOP before §14A execution.")
    if not ckpt.is_file():
        raise FileNotFoundError(
            f"frozen checkpoint not found: {ckpt}; STOP before §14A "
            "execution. A checkpoint is never regenerated or replaced.")
    return ckpt


def _verify_model(spec: ModelSpec, repo_root) -> Path:
    """Binding steps (3)-(5): expected path, size, SHA-256 — pre-split-read."""
    ckpt = _resolve_checkpoint(spec, repo_root)
    size = ckpt.stat().st_size
    if size != spec.checkpoint_size:
        raise RuntimeError(
            f"checkpoint size mismatch for {spec.model_id}: expected "
            f"{spec.checkpoint_size} bytes, got {size}; STOP before §14A "
            "execution.")
    digest = _sha256(ckpt)
    if digest != spec.checkpoint_sha256:
        raise RuntimeError(
            f"checkpoint SHA-256 mismatch for {spec.model_id}: expected "
            f"{spec.checkpoint_sha256}, got {digest}; STOP before §14A "
            "execution.")
    return ckpt


def _verify_classifier(classifier_path, expected_md5: str) -> str:
    """(6) Classifier MD5 computed from the SUPPLIED path — never assumed."""
    if classifier_path is None:
        raise ValueError("classifier_path is required (the frozen probe is "
                         "never defaulted implicitly)")
    p = Path(classifier_path)
    if not p.is_file():
        raise FileNotFoundError(f"classifier not found: {p}; STOP before "
                                "§14A execution.")
    digest = _md5(p)
    if digest != expected_md5:
        raise RuntimeError(
            f"classifier MD5 mismatch: expected {expected_md5}, got "
            f"{digest}; STOP before §14A execution.")
    return digest


def _git_hash():
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL,
        ).decode().strip()
    except Exception:
        return None


# --------------------------------------------------------------------------
# Controlled identical-start schedule (protocol section D) — pure helpers
# --------------------------------------------------------------------------
def compute_start_pos(fraction: float, n: int) -> int:
    """start_pos(f, N) = min(N - 1, floor(f * N))  (section D; N = 512 ->
    128/256/384 for the frozen fractions)."""
    n = int(n)
    if n < 1:
        raise ValueError(f"volume depth must be >= 1, got {n}")
    if not 0.0 <= float(fraction) <= 1.0:
        raise ValueError(f"start fraction must be in [0, 1], got {fraction}")
    return min(n - 1, int(math.floor(float(fraction) * n)))


def build_controlled_schedule(depths) -> list[dict]:
    """The frozen controlled identical-start schedule (section D).

    depths: per-volume actual B-scan counts in fixed cohort order. Returns
    one record per (volume_idx, restart stratum) with the frozen start
    fraction, the computed start_pos, and the frozen reset seed (4501/4502/
    4503 — the SAME seed per stratum across all volumes and all models).
    """
    schedule = []
    for volume_idx, depth in enumerate(depths):
        for restart_id, (fraction, seed) in enumerate(
                zip(START_FRACTIONS, CONTROLLED_RESET_SEEDS)):
            schedule.append({
                "volume_idx": int(volume_idx),
                "restart_id": int(restart_id),
                "start_fraction": float(fraction),
                "start_pos": compute_start_pos(fraction, int(depth)),
                "reset_seed": int(seed),
            })
    return schedule


# --------------------------------------------------------------------------
# Trace-derived pure helpers
# --------------------------------------------------------------------------
def unique_selected_indices(trace: dict) -> list[int]:
    """UNIQUE successfully selected B-scan indices, first-success order.

    ``selected_indices`` already contains only successful SELECTs (a
    duplicate/invalid SELECT never enters it; a STOP never implies a
    SELECT); deduplication here is a defensive no-op for env-produced
    traces and makes the K definition unambiguous for synthetic traces.
    """
    return list(dict.fromkeys(int(i) for i in trace["selected_indices"]))


def extract_first_select_index(trace: dict) -> int | None:
    """First SUCCESSFUL SELECT index, or None (section G).

    Only an actual successful SELECT counts; a duplicate/invalid SELECT and
    a STOP never do. None means the trajectory has no successful SELECT.
    """
    sel = unique_selected_indices(trace)
    return sel[0] if sel else None


def normalize_index(index: int, n: int) -> float:
    """index / (N - 1) for N > 1 (sections G/H)."""
    n = int(n)
    if n <= 1:
        raise ValueError(f"normalized positions require N > 1, got N={n}")
    return int(index) / (n - 1)


def max_burden_index(burden) -> int:
    """Argmax of the frozen lesion burden; ties resolve to the LOWEST index
    (section H). No outcome-dependent tie resolution."""
    b = np.asarray(burden, dtype=float)
    if b.ndim != 1 or b.shape[0] == 0:
        raise ValueError("burden must be a non-empty 1-D array")
    return int(np.argmax(b))   # np.argmax returns the first maximal index


def burden_percentiles(burden) -> np.ndarray:
    """Within-volume burden percentile ranks in [0, 1] (section J).

    Average ranks for ties (scipy.stats.rankdata semantics);
    burden_percentile_i = (rank_i - 1) / (N - 1) for N > 1, so 0 = lowest
    burden rank and 1 = highest. No rescaling, no thresholding.
    """
    b = np.asarray(burden, dtype=float)
    if b.ndim != 1 or b.shape[0] <= 1:
        raise ValueError(f"burden percentiles require N > 1, got shape "
                         f"{b.shape}")
    ranks = scipy_stats.rankdata(b, method="average")
    return (ranks - 1.0) / (b.shape[0] - 1)


def _require_positive_burdens(burdens, volumes) -> list[np.ndarray]:
    """Cohort completeness precondition (sections C/H/P): every volume must
    have lesion-burden info with B_v > 0, aligned to the sorted volumes."""
    if len(burdens) != len(volumes):
        raise RuntimeError(
            f"PROTOCOL CLARIFICATION REQUIRED: got {len(burdens)} burden "
            f"arrays for {len(volumes)} validation volumes; no volume may "
            "be silently excluded.")
    out = []
    for (volume_index, volume_id, depth, _), burden in zip(volumes, burdens):
        if burden is None:
            raise RuntimeError(
                "PROTOCOL CLARIFICATION REQUIRED: validation volume "
                f"{volume_id!r} (index {volume_index}) lacks lesion-burden "
                "information; no volume may be silently excluded.")
        b = np.asarray(burden, dtype=float)
        if b.ndim != 1 or b.shape[0] != int(depth):
            raise RuntimeError(
                "PROTOCOL CLARIFICATION REQUIRED: burden length "
                f"{b.shape[0] if b.ndim == 1 else b.shape} does not match "
                f"actual depth {depth} for volume {volume_id!r}.")
        if not np.all(np.isfinite(b)) or float(b.sum()) <= 0.0:
            raise RuntimeError(
                "PROTOCOL CLARIFICATION REQUIRED: total lesion burden B_v "
                f"<= 0 (or non-finite) for validation volume {volume_id!r} "
                f"(index {volume_index}); execution must STOP rather than "
                "exclude the volume.")
        out.append(b)
    return out


def _ordered_volumes(traces) -> list[tuple[int, str, int, list[dict]]]:
    """Group traces into volumes sorted by volume_index; restart-sorted.

    Every volume must carry exactly the frozen restart strata
    (0..len(START_FRACTIONS)-1) with a single consistent actual depth —
    cohort completeness is never silently relaxed.
    """
    by_volume: dict[int, list[dict]] = {}
    for t in traces:
        by_volume.setdefault(int(t["volume_index"]), []).append(t)
    if not by_volume:
        raise ValueError("no trajectories supplied")
    n_restarts = len(START_FRACTIONS)
    volumes = []
    for volume_index in sorted(by_volume):
        vt = sorted(by_volume[volume_index], key=lambda t: int(t["restart_id"]))
        restart_ids = [int(t["restart_id"]) for t in vt]
        if restart_ids != list(range(n_restarts)):
            raise ValueError(
                f"volume_index {volume_index} must carry exactly restart_ids "
                f"{list(range(n_restarts))}, got {restart_ids}; cohort "
                "completeness is never silently relaxed.")
        depths = {int(t["actual_depth"]) for t in vt}
        if len(depths) != 1:
            raise ValueError(
                f"inconsistent actual_depth {sorted(depths)} within "
                f"volume_index {volume_index}")
        volumes.append((volume_index, str(vt[0]["volume_id"]),
                        depths.pop(), vt))
    return volumes


# --------------------------------------------------------------------------
# Criterion A1 — trajectory diversity (protocol section F) — pure
# --------------------------------------------------------------------------
def sequences_identical(seq_a, seq_b) -> bool:
    """EXACT full-sequence equality (section E/F): chronological, including
    invalid attempts, no padding, no truncation for comparison."""
    return list(seq_a) == list(seq_b)


def compute_a1(traces, *, threshold: float = A1_IDENTICAL_FRACTION_THRESHOLD
               ) -> dict:
    """A1: identical-sequence fractions per restart stratum + pooled.

    Within EACH restart stratum, every unordered pair of volumes is compared
    (general n; 18 volumes -> C(18,2) = 153 pairs per stratum, 459 pooled).
    A1 PASS iff the POOLED fraction <= 0.50 (inclusive). No pair may be
    discarded; no CI and no independence assumption is attached.
    """
    strata: dict[int, list[dict]] = {}
    for t in traces:
        strata.setdefault(int(t["restart_id"]), []).append(t)
    per_stratum = []
    total_pairs = 0
    total_identical = 0
    for restart_id in sorted(strata):
        vol_traces = sorted(strata[restart_id],
                            key=lambda t: int(t["volume_index"]))
        n_pairs = 0
        n_identical = 0
        for a, b in combinations(vol_traces, 2):
            n_pairs += 1
            if sequences_identical(a["action_sequence"], b["action_sequence"]):
                n_identical += 1
        total_pairs += n_pairs
        total_identical += n_identical
        per_stratum.append({
            "restart_id": int(restart_id),
            "start_fraction": float(START_FRACTIONS[restart_id])
                              if 0 <= restart_id < len(START_FRACTIONS) else None,
            "n_pairs": n_pairs,
            "n_identical": n_identical,
            "identical_fraction": (n_identical / n_pairs
                                   if n_pairs else None),
        })
    pooled_fraction = (total_identical / total_pairs) if total_pairs else None
    return {
        "per_stratum": per_stratum,
        "pooled": {
            "n_pairs": total_pairs,
            "n_identical": total_identical,
            "identical_fraction": pooled_fraction,
        },
        "threshold": float(threshold),
        "decision_rule": "pooled identical_fraction <= 0.50 (inclusive)",
        # conservative: no pairs -> cannot demonstrate diversity -> FAIL
        "a1_pass": bool(pooled_fraction is not None
                        and pooled_fraction <= threshold),
    }


# --------------------------------------------------------------------------
# Criterion A2 — first SELECT vs lesion location (sections G-I) — pure
# --------------------------------------------------------------------------
def spearman_permutation_null(x, y, *, seed: int = ADAPTIVITY_PERMUTATION_SEED,
                              n_permutations: int = N_PERMUTATIONS) -> dict:
    """Spearman rho + frozen permutation null (section I).

    x = mean_first_select_norm (held fixed), y = max_burden_norm (permuted
    across volumes). A FRESH np.random.default_rng(seed) stream is created
    per call (i.e. per model); exactly n_permutations UNCONDITIONAL
    rng.permutation draws; scipy.stats.spearmanr throughout; null_p95 =
    np.percentile(nulls, 95, method="linear"). PASS iff observed > null_p95
    STRICTLY. Constant/undefined vectors -> NOT EVALUABLE, conservative
    FAIL; no replacement correlation is invented.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if x.ndim != 1 or y.ndim != 1 or x.shape != y.shape:
        raise ValueError(f"volume-level vectors must be 1-D with equal "
                         f"length, got {x.shape} and {y.shape}")
    base = {"n_permutations": int(n_permutations), "permutation_seed": int(seed),
            "decision_rule": "observed_rho > null_p95 (strict)"}
    if (not np.all(np.isfinite(x)) or not np.all(np.isfinite(y))
            or np.all(x == x[0]) or np.all(y == y[0])):
        return {**base, "evaluable": False,
                "reason": "constant or undefined volume-level vector",
                "observed_rho": None, "null_p95": None, "p_empirical": None,
                "passed": False}
    observed = float(scipy_stats.spearmanr(x, y).statistic)
    if not math.isfinite(observed):
        return {**base, "evaluable": False,
                "reason": "Spearman rho mathematically undefined",
                "observed_rho": None, "null_p95": None, "p_empirical": None,
                "passed": False}
    rng = np.random.default_rng(seed)      # FRESH stream per model (section I)
    n = y.shape[0]
    nulls = np.empty(int(n_permutations), dtype=float)
    for i in range(int(n_permutations)):
        perm = rng.permutation(n)          # unconditional draw
        nulls[i] = float(scipy_stats.spearmanr(x, y[perm]).statistic)
    null_p95 = float(np.percentile(nulls, 95, method="linear"))
    p_empirical = ((1 + int(np.count_nonzero(nulls >= observed)))
                   / (int(n_permutations) + 1))
    return {**base, "evaluable": True, "reason": None,
            "observed_rho": observed, "null_p95": null_p95,
            "p_empirical": float(p_empirical),
            "passed": bool(observed > null_p95)}


def compute_a2(traces, burdens, *, n_permutations: int = N_PERMUTATIONS,
               seed: int = ADAPTIVITY_PERMUTATION_SEED) -> dict:
    """A2: volume-level (mean_first_select_norm, max_burden_norm) pairs +
    frozen permutation null.

    First-SELECT completeness (section G): if ANY controlled trajectory has
    no successful SELECT, A2 is NOT EVALUABLE and FAILS conservatively; the
    affected trajectories are reported; nothing is imputed or dropped.
    """
    volumes = _ordered_volumes(traces)
    burdens = _require_positive_burdens(burdens, volumes)
    missing = []
    xs, ys, pairs = [], [], []
    for (volume_index, volume_id, depth, vt), burden in zip(volumes, burdens):
        first_norms = []
        for t in vt:
            first = extract_first_select_index(t)
            if first is None:
                missing.append({"volume_index": volume_index,
                                "volume_id": volume_id,
                                "restart_id": int(t["restart_id"])})
            else:
                first_norms.append(normalize_index(first, depth))
        mean_first = (float(np.mean(first_norms))
                      if len(first_norms) == len(vt) else None)
        mb_index = max_burden_index(burden)
        mb_norm = normalize_index(mb_index, depth)
        pairs.append({"volume_index": volume_index, "volume_id": volume_id,
                      "mean_first_select_norm": mean_first,
                      "max_burden_index": mb_index,
                      "max_burden_norm": mb_norm})
        xs.append(mean_first)
        ys.append(mb_norm)
    base = {"n_volumes": len(volumes),
            "n_trajectories": sum(len(vt) for _, _, _, vt in volumes),
            "missing_first_select": missing,
            "volume_pairs": pairs,
            "decision_rule": "observed_rho > null_p95 (strict)"}
    if missing:
        return {**base, "evaluable": False,
                "reason": "trajectory without a successful SELECT",
                "observed_rho": None, "null_p95": None, "p_empirical": None,
                "a2_pass": False}
    null = spearman_permutation_null(xs, ys, seed=seed,
                                     n_permutations=n_permutations)
    return {**base, "evaluable": bool(null["evaluable"]),
            "reason": null["reason"], "observed_rho": null["observed_rho"],
            "null_p95": null["null_p95"], "p_empirical": null["p_empirical"],
            "n_permutations": null["n_permutations"],
            "permutation_seed": null["permutation_seed"],
            "a2_pass": bool(null["passed"])}


# --------------------------------------------------------------------------
# Criterion B — selected-slice relevance vs matched random (sections J-L)
# --------------------------------------------------------------------------
def aggregate_restart_volume_cohort(restart_records, value_key: str) -> dict:
    """restart -> volume mean -> cohort mean (section L).

    None anywhere propagates (an unevaluable restart makes its volume — and
    hence the cohort — undefined; nothing is imputed or dropped).
    """
    by_volume: dict[int, list] = {}
    for r in restart_records:
        by_volume.setdefault(int(r["volume_index"]), []).append(r[value_key])
    per_volume = []
    for volume_index in sorted(by_volume):
        vals = by_volume[volume_index]
        mean = (float(np.mean(vals))
                if all(v is not None for v in vals) else None)
        per_volume.append({"volume_index": volume_index,
                           f"{value_key}_mean": mean})
    vol_means = [v[f"{value_key}_mean"] for v in per_volume]
    cohort = (float(np.mean(vol_means))
              if vol_means and all(v is not None for v in vol_means) else None)
    return {"per_volume": per_volume, "cohort": cohort}


def compute_b(traces, burdens, *, n_draws: int = N_RANDOM_DRAWS,
              seed: int = ADAPTIVITY_RANDOM_SEED,
              threshold: float = B_ADVANTAGE_THRESHOLD) -> dict:
    """B: agent selected-slice burden percentile vs K-matched uniform random.

    K = unique successful selected count per trajectory; K = 0 anywhere ->
    B NOT EVALUABLE, conservative FAIL (reported; no imputation, no
    exclusion). A FRESH np.random.default_rng(seed) stream per call (per
    model), consumed in the fixed order volumes (sorted by volume index) ->
    restarts R1,R2,R3 -> draws 1..n_draws; every draw is an UNCONDITIONAL
    rng.choice(N, K, replace=False) so stream consumption never depends on
    data values. Aggregation restart -> volume -> cohort for BOTH sides;
    advantage = agent_cohort - random_cohort; PASS iff advantage > 0.10
    STRICTLY.
    """
    volumes = _ordered_volumes(traces)
    burdens = _require_positive_burdens(burdens, volumes)
    rng = np.random.default_rng(seed)      # FRESH stream per model (section K)
    zero_selection = []
    per_restart = []
    for (volume_index, volume_id, depth, vt), burden in zip(volumes, burdens):
        pct = burden_percentiles(burden)
        for t in vt:                       # restart strata R1, R2, R3 order
            sel = unique_selected_indices(t)
            k = len(sel)
            if k == 0:
                zero_selection.append({"volume_index": volume_index,
                                       "volume_id": volume_id,
                                       "restart_id": int(t["restart_id"])})
            agent_pct = (float(np.mean(pct[sel])) if k else None)
            draw_means = []
            for _ in range(int(n_draws)):
                # unconditional draw — consumed even when K == 0 so the
                # stream never depends on data values
                drawn = rng.choice(depth, size=k, replace=False)
                if k:
                    draw_means.append(float(np.mean(pct[drawn])))
            per_restart.append({
                "volume_index": volume_index,
                "volume_id": volume_id,
                "restart_id": int(t["restart_id"]),
                "K_unique_selected": k,
                "agent_selected_percentile": agent_pct,
                # restart-level mean across the n_draws unconditional draws —
                # the protocol's random_selected_percentile_bar(restart)
                "random_selected_percentile": (float(np.mean(draw_means))
                                               if draw_means else None),
            })
    evaluable = not zero_selection
    agent_agg = aggregate_restart_volume_cohort(
        per_restart, "agent_selected_percentile")
    random_agg = aggregate_restart_volume_cohort(
        per_restart, "random_selected_percentile")
    agent_cohort = agent_agg["cohort"] if evaluable else None
    random_cohort = random_agg["cohort"] if evaluable else None
    advantage = (agent_cohort - random_cohort
                 if agent_cohort is not None and random_cohort is not None
                 else None)
    return {
        "evaluable": evaluable,
        "reason": None if evaluable else
                  "trajectory with K = 0 unique selected B-scans",
        "zero_selection_trajectories": zero_selection,
        "per_restart": per_restart,
        "per_volume_agent": agent_agg["per_volume"],
        "per_volume_random": random_agg["per_volume"],
        "agent_cohort_selected_percentile": agent_cohort,
        "random_cohort_selected_percentile": random_cohort,
        "selected_relevance_advantage": advantage,
        "threshold": float(threshold),
        "decision_rule": "selected_relevance_advantage > 0.10 (strict)",
        "b_pass": bool(advantage is not None and advantage > threshold),
        "n_random_draws": int(n_draws),
        "random_seed": int(seed),
    }


# --------------------------------------------------------------------------
# Labels (sections N/O) — pure
# --------------------------------------------------------------------------
def classify_model_label(a_pass: bool, b_pass: bool) -> str:
    """Per-model §14A interpretation label (section N)."""
    if a_pass and b_pass:
        return LABEL_ADAPTIVE_ACQUISITION_POLICY
    if b_pass:
        return LABEL_CONTENT_SENSITIVE_SELECTION
    if a_pass:
        return LABEL_STATE_DEPENDENT_NO_RELEVANCE
    return LABEL_NO_ADAPTIVITY


def classify_method_level(model_flags) -> dict:
    """Across-seed stability classification (section O), >= 2/3 rule.

    model_flags: one mapping per frozen model with keys model_id, a_pass,
    b_pass (exactly the per-model criterion outcomes). No best-seed
    selection, no seed dropping.
    """
    flags = [{"model_id": str(m["model_id"]),
              "a_pass": bool(m["a_pass"]),
              "b_pass": bool(m["b_pass"])} for m in model_flags]
    n = len(flags)
    if n == 0:
        raise ValueError("method-level classification requires >= 1 model")
    needed = int(math.ceil(2 * n / 3))
    n_a = sum(f["a_pass"] for f in flags)
    n_b = sum(f["b_pass"] for f in flags)
    n_ab = sum(f["a_pass"] and f["b_pass"] for f in flags)
    if n_ab >= needed:
        method_label = METHOD_ADAPTIVE_ACQUISITION_STABLE
    elif n_b >= needed:
        method_label = METHOD_CONTENT_SENSITIVE_STABLE
    elif n_a >= needed:
        method_label = METHOD_STATE_DEPENDENT_STABLE
    else:
        method_label = METHOD_ADAPTIVITY_UNSTABLE
    return {"n_models": n, "required_for_stable": needed,
            "n_a_pass": int(n_a), "n_b_pass": int(n_b),
            "n_a_and_b_pass": int(n_ab),
            "per_model": flags, "method_label": method_label}


# --------------------------------------------------------------------------
# Per-model analysis on (possibly synthetic) traces — the synthetic-test seam
# --------------------------------------------------------------------------
def _per_volume_block(volumes, burdens, a2: dict, b_block: dict) -> list[dict]:
    """One record per volume: depth, burden anchor, A2 pair, B means."""
    a2_pairs = {p["volume_index"]: p for p in a2["volume_pairs"]}
    b_agent = {p["volume_index"]: p["agent_selected_percentile_mean"]
               for p in b_block["per_volume_agent"]}
    b_random = {p["volume_index"]: p["random_selected_percentile_mean"]
                for p in b_block["per_volume_random"]}
    out = []
    for (volume_index, volume_id, depth, _), burden in zip(volumes, burdens):
        pair = a2_pairs[volume_index]
        out.append({
            "volume_index": volume_index,
            "volume_id": volume_id,
            "actual_depth": int(depth),
            "burden_total": float(burden.sum()),
            "max_burden_index": pair["max_burden_index"],
            "max_burden_norm": pair["max_burden_norm"],
            "mean_first_select_norm": pair["mean_first_select_norm"],
            "agent_selected_percentile_mean": b_agent[volume_index],
            "random_selected_percentile_mean": b_random[volume_index],
        })
    return out


def analyze_model_traces(traces, burdens, *, model_id=None,
                         _n_permutations=None, _n_random_draws=None) -> dict:
    """Compute A1, A2, B and the per-model label from controlled traces.

    traces: per-trajectory dicts (one per model x volume x controlled
        restart) carrying at least volume_index, volume_id, restart_id,
        actual_depth, action_sequence, selected_indices. burdens: one 1-D
        lesion-burden array per volume, aligned to the volumes sorted by
        volume_index. This function performs NO file, model, or environment
        access, so synthetic tests can feed fabricated traces directly.
        ``_n_permutations`` / ``_n_random_draws`` are TEST-ONLY seams;
        reported §14A analysis always uses the frozen 1000/1000.
    """
    volumes = _ordered_volumes(traces)
    burdens = _require_positive_burdens(burdens, volumes)
    n_perm = N_PERMUTATIONS if _n_permutations is None else int(_n_permutations)
    n_draws = N_RANDOM_DRAWS if _n_random_draws is None else int(_n_random_draws)
    a1 = compute_a1(traces)
    a2 = compute_a2(traces, burdens, n_permutations=n_perm)
    b_block = compute_b(traces, burdens, n_draws=n_draws)
    a_pass = bool(a1["a1_pass"] and a2["a2_pass"])
    b_pass = bool(b_block["b_pass"])
    return {
        "model_id": model_id,
        "A1": a1,
        "A2": a2,
        "B": b_block,
        "a_pass": a_pass,
        "b_pass": b_pass,
        "label": classify_model_label(a_pass, b_pass),
        "per_volume": _per_volume_block(volumes, burdens, a2, b_block),
    }


# --------------------------------------------------------------------------
# Greedy model loading (no epsilon, no optimizer, no replay — eval only)
# --------------------------------------------------------------------------
def _load_q_network(state_dict, state_dim: int, device: str):
    """Build the frozen architecture from a checkpoint 'q' state dict."""
    dueling = any(k.split(".", 1)[0] in ("body", "value", "advantage")
                  for k in state_dict)
    net = (DuelingQNet if dueling else QNet)(state_dim)
    net.load_state_dict(state_dict)
    net.to(device).eval()
    for p in net.parameters():
        p.requires_grad_(False)
    return net


class _GreedyActor:
    """Greedy-evaluation facade exposing exactly what the runner needs.

    ``validation._greedy_action`` consumes only ``.q`` and ``.device``.
    There is NO epsilon attribute, no optimizer, and no replay buffer:
    nothing exists that could be mutated.
    """

    __slots__ = ("q", "device")

    def __init__(self, q, device):
        self.q = q
        self.device = device


def _run_controlled_episode(env, actor, entry: dict, model_id: str) -> dict:
    """One greedy controlled-start episode; returns the §14A trace record.

    The reset passes BOTH the explicit volume index AND the overridden
    start_pos (section D); the reset seed is a recorded formality and never
    selects the volume. Greedy argmax-Q under the caller's torch.no_grad;
    no epsilon, no training. The full ordered action sequence (indices into
    ACTION_ALPHABET) includes invalid attempts; nothing is padded,
    truncated, or ignored.
    """
    state, _ = env.reset(seed=int(entry["reset_seed"]),
                         options={"volume_idx": int(entry["volume_idx"]),
                                  "start_pos": int(entry["start_pos"])})
    while True:
        action = _greedy_action(actor, state)
        state, _, terminated, truncated, _ = env.step(action)
        if terminated or truncated:
            break
    invalid_stops = sum(1 for step in env.reward_history
                        if step.get("note") == "invalid_stop_empty_selection")
    n = int(env.n)
    n_sel = len(env.selected)
    first_select = int(env.selected[0]) if n_sel else None
    return {
        "model_id": str(model_id),
        "volume_id": env.volume_name,
        "volume_index": int(entry["volume_idx"]),
        "restart_id": int(entry["restart_id"]),
        "actual_depth": n,
        "start_fraction": float(entry["start_fraction"]),
        "start_pos": int(entry["start_pos"]),
        "reset_seed": int(entry["reset_seed"]),
        "action_sequence": list(env.action_history),
        "action_names": [ACTION_NAMES[a] for a in env.action_history],
        "visited_indices": list(env.visited_positions),
        "selected_indices": list(env.selected),
        "first_select_index": first_select,
        "first_select_norm": (normalize_index(first_select, n)
                              if first_select is not None else None),
        "termination_type": env.termination_type,
        "truncated": bool(env.termination_type == "truncated"),
        "n_steps": int(env.t),
        "n_unique_visited": len(env.unique_visited),
        "n_selected": n_sel,
        "n_revisits": int(env.n_revisits),
        "invalid_stop_count": int(invalid_stops),
        "invalid_stop_rate": (invalid_stops / env.t if env.t else None),
    }


# --------------------------------------------------------------------------
# Output safety
# --------------------------------------------------------------------------
def _json_default(o):
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(f"not JSON-serializable: {type(o).__name__}")


def write_result(result: dict, out_path, *, allow_overwrite: bool = False
                 ) -> Path:
    """Explicit artifact write; never silently overwrites, never mkdirs.

    An explicit out_path is REQUIRED (no default location exists — in
    particular nothing ever defaults to results/final_test or any official
    artifact location), any path inside results/final_test is refused
    outright (TEST artifacts are closed), and an existing file raises
    FileExistsError unless allow_overwrite=True is passed deliberately.
    The parent directory must already exist.
    """
    if out_path is None:
        raise ValueError("an explicit out_path is required; §14A output has "
                         "no default location")
    p = Path(out_path)
    parts = p.parts
    if any(parts[i] == "results" and parts[i + 1] == "final_test"
           for i in range(len(parts) - 1)):
        raise ValueError(f"refusing to write into results/final_test "
                         f"({p}); TEST artifacts are closed")
    if p.exists() and not allow_overwrite:
        raise FileExistsError(
            f"refusing to overwrite existing output file: {p}")
    p.write_text(json.dumps(result, indent=2, default=_json_default) + "\n",
                 encoding="utf-8")
    return p


# --------------------------------------------------------------------------
# Public API — controlled trajectory generation + frozen analysis
# --------------------------------------------------------------------------
@torch.no_grad()
def run_adaptivity_analysis(model_id: str, emb_dir, split_csv, classifier_path,
                            *, out_path=None, repo_root=None,
                            device: str = "cpu",
                            _model_spec_override: ModelSpec | None = None,
                            _expected_classifier_md5: str = CLASSIFIER_MD5,
                            _n_permutations=None, _n_random_draws=None,
                            _allow_overwrite: bool = False) -> dict:
    """Run the frozen §14A controlled adaptivity analysis for ONE fixed model.

    Binding verification order (all BEFORE any split read): (1) split
    basename == "val.csv" -> ValueError; (2) model ID in the frozen registry
    -> ValueError; (3) expected checkpoint path -> RuntimeError /
    FileNotFoundError; (4) checkpoint size -> RuntimeError; (5) checkpoint
    SHA-256 -> RuntimeError; (6) classifier MD5 computed from the supplied
    path -> RuntimeError. Greedy argmax-Q on CPU; no training, no optimizer,
    no replay, no epsilon (the actor exposes none), no checkpoint selection.
    If any validation volume has B_v <= 0 or lacks burden info, execution
    STOPs with "PROTOCOL CLARIFICATION REQUIRED" before any episode is run.
    See the module docstring for the full contract.

    ``_model_spec_override``, ``_expected_classifier_md5``,
    ``_n_permutations``, ``_n_random_draws`` and ``_allow_overwrite`` are
    TEST-ONLY seams for hermetic synthetic fixtures; reported §14A analysis
    uses the frozen registry and constants only.
    """
    # (1) split basename guard — pure string check, before ANY file access
    split = _check_val_split(split_csv)
    # (2) frozen registry lookup (no arbitrary paths, no globbing, no latest)
    if _model_spec_override is not None:
        spec = _model_spec_override          # TEST-ONLY seam (synthetic ckpts)
    else:
        try:
            spec = MODEL_REGISTRY[model_id]
        except KeyError:
            raise ValueError(
                f"unknown §14A model ID {model_id!r}; the frozen registry "
                f"contains exactly {sorted(MODEL_REGISTRY)}") from None
    # (3)-(5) checkpoint path / size / SHA-256 — before any split read
    ckpt_path = _verify_model(spec, repo_root if repo_root is not None
                              else _REPO_ROOT)
    # (6) classifier MD5 from the supplied path — before any split read
    classifier_md5 = _verify_classifier(classifier_path,
                                        _expected_classifier_md5)

    clf = _load_classifier(classifier_path)
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    if "q" not in ckpt:
        raise RuntimeError(f"checkpoint {ckpt_path} lacks the top-level 'q' "
                           "state dict; STOP before §14A execution.")
    if "episode" in ckpt and int(ckpt["episode"]) != spec.checkpoint_episode:
        raise RuntimeError(
            f"checkpoint stored episode {int(ckpt['episode'])} does not match "
            f"the frozen registry episode {spec.checkpoint_episode} for "
            f"{spec.model_id}; STOP before §14A execution.")

    # the split is read HERE, at environment construction — after all six
    # verification steps have passed
    env = OCTNavigationEnv(emb_dir, split, classifier=clf, random_start=True,
                           device=device, **C4_ENV_KWARGS)

    # explicit enumeration of EVERY validation volume, fixed cohort order
    n_volumes = len(env.df)
    meta = [env._load(i) for i in range(n_volumes)]
    depths = [int(m[0].shape[0]) for m in meta]
    burdens = [m[1] for m in meta]
    # cohort completeness precondition (sections C/H/P): B_v > 0 and burden
    # present for every volume, BEFORE any controlled episode is run
    stub_volumes = [(i, str(env.df.iloc[i]["name"]), depths[i], None)
                    for i in range(n_volumes)]
    burdens = _require_positive_burdens(burdens, stub_volumes)

    # frozen controlled identical-start schedule (section D)
    schedule = build_controlled_schedule(depths)

    q = _load_q_network(ckpt["q"], env.observation_space.shape[0], device)
    actor = _GreedyActor(q, device)     # eval mode; no epsilon exists
    traces = [_run_controlled_episode(env, actor, entry, spec.model_id)
              for entry in schedule]

    analysis = analyze_model_traces(traces, burdens, model_id=spec.model_id,
                                    _n_permutations=_n_permutations,
                                    _n_random_draws=_n_random_draws)
    n_perm = (N_PERMUTATIONS if _n_permutations is None
              else int(_n_permutations))
    n_draws = (N_RANDOM_DRAWS if _n_random_draws is None
               else int(_n_random_draws))
    result = {
        "metadata": {
            "protocol": "reports/05d_a0_adaptivity_protocol.md",
            "protocol_commit": PROTOCOL_COMMIT,
            "model_id": spec.model_id,
            "checkpoint_path": spec.checkpoint_path,
            "checkpoint_size": spec.checkpoint_size,
            "checkpoint_sha256": spec.checkpoint_sha256,
            "training_seed": spec.training_seed,
            "checkpoint_episode": spec.checkpoint_episode,
            "classifier_path": str(classifier_path),
            "classifier_md5": classifier_md5,
            "split": str(split),
            "split_basename": split.name,
            "device": device,
            "start_fractions": [float(f) for f in START_FRACTIONS],
            "controlled_reset_seeds": [int(s) for s in CONTROLLED_RESET_SEEDS],
            "adaptivity_permutation_seed": ADAPTIVITY_PERMUTATION_SEED,
            "n_permutations": n_perm,
            "adaptivity_random_seed": ADAPTIVITY_RANDOM_SEED,
            "n_random_draws": n_draws,
            "a1_threshold": A1_IDENTICAL_FRACTION_THRESHOLD,
            "b_threshold": B_ADVANTAGE_THRESHOLD,
            "env_config": dict(C4_ENV_KWARGS),
            "n_volumes": n_volumes,
            "git_hash": _git_hash(),
        },
        "schedule": schedule,
        "per_trajectory": traces,
        "per_volume": analysis["per_volume"],
        "A1": analysis["A1"],
        "A2": analysis["A2"],
        "B": analysis["B"],
        "a_pass": analysis["a_pass"],
        "b_pass": analysis["b_pass"],
        "label": analysis["label"],
    }
    if out_path is not None:
        write_result(result, out_path, allow_overwrite=_allow_overwrite)
    return result
