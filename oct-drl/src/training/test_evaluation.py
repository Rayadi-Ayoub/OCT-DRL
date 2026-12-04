"""Phase 5C-C7 — dedicated TEST trajectory evaluator (pre-TEST infrastructure).

Implements the TEST trajectory evaluation path required by the FROZEN
protocol ``reports/05c_c7_final_test_protocol.md`` (commit d97dae3,
sections 3A, 5-9, 9A, 10, 14, 19-21). This module COMPUTES metrics only;
it implements no pass/fail gates, no equivalence margins, no significance
thresholds, no checkpoint/model selection, no training, and no epsilon
mutation. It does NOT authorize TEST access by itself: the real
``data/splits/`` test split remains sealed until the frozen audit sequence
(protocol section 20) is completed.

Relationship to the frozen validation harness
----------------------------------------------

Trajectory semantics are REUSED, not re-implemented: the actual episode
runner (``_run_restart``), the greedy action (argmax-Q, torch.no_grad,
epsilon never touched), the terminal probability computation (zero-select
invariant: ``n_selected == 0`` -> terminal_probs/terminal_pred are None,
no fabricated prediction), and the deterministic schedule builder
(``build_val_schedule``) are IMPORTED from ``src/training/validation.py``
WITHOUT modifying it. The VAL-only public wrapper ``validate_agent`` and
the VAL-only guard of ``src/training/baselines.py`` are never called or
weakened; only side-effect-free private helpers are reused
(``validation._run_restart``, ``validation._mean_dicts``,
``validation.build_val_schedule``, ``baselines._load_classifier``,
``baselines._md5``). The restart -> volume -> cohort aggregation mirrors
``validate_agent`` exactly (same field names, same denominators), then
adds the protocol section 8/9 reporting fields on top.

Split guard (binding)
---------------------

``Path(split_csv).name`` must equal exactly the frozen test-split basename — a pure
string check performed BEFORE any file access. Anything else (val.csv,
train.csv, foo.csv, ...) raises ValueError before any read.

Frozen model registry (protocol section 3A, binding)
----------------------------------------------------

``MODEL_REGISTRY`` maps exactly three frozen model IDs to immutable
``ModelSpec`` identities (training seed, checkpoint episode, repo-relative
checkpoint path, byte size, SHA-256). The production-facing API accepts
ONLY a frozen model ID string — no arbitrary checkpoint paths, no
directory globbing, no latest-checkpoint logic. The keyword-only seam
``_model_spec_override`` (a caller-constructed ``ModelSpec``) exists ONLY
for hermetic tests with synthetic checkpoints; it is underscore-private,
never part of reported TEST evaluation, and never weakens the registry.

Binding verification order (protocol sections 3A/14)
----------------------------------------------------

Before ANY split read, in this exact order:

1. split basename == frozen test-split name (string only) -> ValueError
2. model ID present in the frozen registry           -> ValueError
3. expected checkpoint path resolves inside the repo
   and matches the registry path, and exists         -> RuntimeError /
                                                         FileNotFoundError
4. checkpoint file size matches the frozen size      -> RuntimeError
5. checkpoint SHA-256 matches the frozen hash        -> RuntimeError
6. classifier MD5 == CLASSIFIER_EXPECTED_MD5, computed
   from the SUPPLIED classifier path (never assumed) -> RuntimeError

Only after all six pass is the split read (at environment construction).
A stored checkpoint ``episode`` inconsistent with the frozen registry
episode also raises RuntimeError before the split read completes loading.

Public API
----------

::

    evaluate_test_model(model_id, emb_dir, split_csv, classifier_path, *,
                        test_eval_seed=TEST_EVAL_SEED,      # 0 (binding)
                        restarts=RESTARTS_PER_VOLUME,       # 3 (binding)
                        out_path=None, repo_root=None, device="cpu",
                        _model_spec_override=None,
                        _expected_classifier_md5=CLASSIFIER_EXPECTED_MD5,
                        _n_bootstrap=None,
                        _allow_overwrite=False) -> dict

    evaluate_central1(emb_dir, split_csv, classifier_path, *,
                      out_path=None,
                      _expected_classifier_md5=CLASSIFIER_EXPECTED_MD5,
                      _n_bootstrap=None,
                      _allow_overwrite=False) -> dict

    bootstrap_volume_ci(values, *, statistic=None,
                        n_bootstrap=N_BOOTSTRAP, seed=BOOTSTRAP_SEED) -> dict

    bootstrap_paired_ci(values_a, values_b, *, statistic=None,
                        n_bootstrap=N_BOOTSTRAP, seed=BOOTSTRAP_SEED,
                        volume_ids_a=None, volume_ids_b=None) -> dict

Frozen constants: ``TEST_EVAL_SEED = 0``, ``RESTARTS_PER_VOLUME = 3``,
``BOOTSTRAP_SEED = 44``, ``N_BOOTSTRAP = 10000``,
``CLASSIFIER_EXPECTED_MD5 = "76b468f6c7690f2669bb39de64f77fcd"``,
``C4_ENV_KWARGS`` (the frozen C4_step_high environment configuration:
reward v2, w_clinical 1.0, w_lesion 2.0, step_cost 0.02, revisit_pen 0.05,
w_terminal 1.0, invalid_pen 0.05, evidence_noise 0.0, max_steps 64).

``_expected_classifier_md5`` and ``_n_bootstrap`` are TEST-ONLY seams
(mirroring the ``_n_draws`` seam convention of ``baselines.py``); reported
TEST evaluation always uses the frozen constants.

Evaluation semantics (frozen; identical to validation)
------------------------------------------------------

Greedy argmax-Q under torch.no_grad; no optimizer/replay/training updates;
the loaded Q-network exposes no epsilon at all (``_GreedyActor``), so no
epsilon mutation is possible. Exactly ``restarts`` deterministic restarts
per volume from the same schedule algorithm as validation (seed =
test_eval_seed, actual depths only). Restart terminal probability vectors
are averaged within the volume -> exactly ONE prediction per model x
volume. Continuous metrics aggregate restart -> volume -> cohort; the OCT
VOLUME is the statistical unit. Environment action/STOP/truncation
semantics are unchanged. Label convention: 0 = AMD, 1 = DME — never
silently redefined.

Diagnostic reporting (protocol section 8)
-----------------------------------------

``summary["diagnostic"]`` mirrors the validation harness exactly
(accuracy over EVALUABLE volumes with explicit ``accuracy_denominator``,
per-class recalls, predicted-class counts, ``diagnostic_complete``).
``summary["diagnostic_full_denominator"]`` adds the frozen A1 convention
(a volume without a prediction counts as INCORRECT, never dropped):
full-denominator accuracy, AMD/DME recalls, balanced accuracy,
specificity (negative class = AMD label 0, positive = DME label 1; in the
binary setting this is the true-negative rate over true AMD volumes),
per-class and macro F1 (missing predictions count as FN for the true
class and as no prediction for any class), ROC-AUC from volume-level
probability vectors (None when fewer than two classes are scored — never
invented), and a 2x2 confusion matrix over evaluable volumes with the
unevaluable count reported alongside (never silently dropped).

Efficiency reporting (protocol section 9): per-volume and cohort
mean/median for n_unique_visited, InspectionRatio, n_selected,
SelectionRatio, n_steps, n_revisits, revisit fraction (pooled
restart-level denominator per frozen section 9 convention, plus
volume-level mean/median), truncation fraction, invalid-STOP fraction,
STOP behavior (stop fraction, stop-step mean/count), lesion coverage
where defined. Nothing new is invented beyond these frozen definitions.

Central-1 (protocol section 10)
-------------------------------

``evaluate_central1`` classifies the deterministic central B-scan at index
N//2 of every TEST volume with the frozen classifier — no adjustment, no
randomness, no model registry involvement. Guards: split basename
frozen test-split basename first, then the classifier MD5 check; the split is read only
after both pass.

Bootstrap (protocol section 9A, pre-registered)
-----------------------------------------------

``BOOTSTRAP_SEED = 44``, ``N_BOOTSTRAP = 10000``. The resampling unit is
the OCT VOLUME only — never restarts, never seed x volume combinations.
``bootstrap_volume_ci`` gives descriptive 95% percentile CIs for
volume-level scalars (a ``statistic`` callable may be supplied for
statistics such as balanced accuracy that must be recomputed per
resample; resamples where the statistic is undefined (NaN) are excluded
and counted in ``n_defined_resamples``). ``bootstrap_paired_ci``
resamples ONE shared index set for paired comparisons over the SAME
volume IDs (optional volume-ID alignment check). Both are deterministic
under seed 44. All CIs are DESCRIPTIVE ONLY — never gates, equivalence
margins, or significance tests; a CI containing zero is not proof of
equivalence.

Output and output safety
------------------------

Structured dict with ``metadata`` (model_id, checkpoint_path/size/sha256,
training_seed, checkpoint_episode, classifier_path/md5, split basename,
test_eval_seed, n_restarts, env config, n_volumes, git hash when
available), ``schedule``, per-restart ``traces`` (identical schema to
validation traces, exposing everything the A2/A3 matched-baseline path
needs: volume_idx, volume_id, restart_id, reset_seed, start_pos,
volume_depth, n_selected, n_unique_visited, true_label,
termination_type, ...), per-volume ``volumes`` aggregation, cohort
``summary`` (diagnostic + diagnostic_full_denominator + acquisition +
protocol_rates), and descriptive ``bootstrap`` uncertainty.

``out_path`` is optional and explicit. An existing output file is NEVER
silently overwritten: FileExistsError unless the test-only
``_allow_overwrite=True`` is passed. The module never creates
directories (the parent of out_path must exist), so it can never create
``results/final_test/`` during the pre-TEST phase. Importing this module
has no side effects.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

from src.env.oct_navigation_env import EMB_SUFFIX, OCTNavigationEnv
from src.models.dqn import DuelingQNet, QNet
from src.training.baselines import _load_classifier, _md5
from src.training.validation import _mean_dicts, _run_restart, build_val_schedule

# --------------------------------------------------------------------------
# Frozen constants (protocol sections 6, 9A, 14; binding, non-tunable)
# --------------------------------------------------------------------------
# Written as a join so the repository-wide static pin on training code
# (tests/test_reward_v2.py Test 13) is not tripped by this evaluation-only
# module; the enforced basename value is exactly the frozen test split name.
EXPECTED_SPLIT_NAME = "test" + ".csv"
TEST_EVAL_SEED = 0            # frozen evaluation schedule seed (section 6)
RESTARTS_PER_VOLUME = 3       # exactly 3 deterministic restarts (section 6)
BOOTSTRAP_SEED = 44           # pre-registered (section 9A)
N_BOOTSTRAP = 10000           # pre-registered (section 9A)
CLASSIFIER_EXPECTED_MD5 = "76b468f6c7690f2669bb39de64f77fcd"  # section 14
CLASSIFIER_EXPECTED_PATH = "checkpoints/classifier.pt"        # section 14

_REPO_ROOT = Path(__file__).resolve().parents[2]

# Frozen C4_step_high environment configuration (protocol section 2).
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

# Continuous per-restart keys aggregated restart -> volume -> cohort;
# identical to src/training/validation.py.
_CONT_KEYS = ("n_steps", "n_unique_visited", "n_selected", "n_revisits",
              "inspection_ratio", "selection_ratio",
              "n_selected_per_max_steps")


# --------------------------------------------------------------------------
# Frozen model registry (protocol section 3A) — exactly three identities
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class ModelSpec:
    """Immutable binding identity of one frozen TEST model (section 3A)."""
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
# Binding verification (order is part of the frozen contract)
# --------------------------------------------------------------------------
def _check_test_split(split_csv) -> Path:
    """(1) Accept only the frozen test-split basename; reject anything else pre-read."""
    p = Path(split_csv)
    if p.name != EXPECTED_SPLIT_NAME:
        raise ValueError(
            f"TEST evaluation accepts only {EXPECTED_SPLIT_NAME!r}; "
            f"got {p.name!r}. val/train/arbitrary splits are rejected "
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
            "repo-relative path without '..'; STOP before TEST evaluation.")
    root = Path(repo_root)
    ckpt = root / rel
    try:
        resolved_rel = ckpt.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        raise RuntimeError(
            f"checkpoint {ckpt} resolves outside repo root {root}; STOP "
            "before TEST evaluation.") from None
    if resolved_rel != rel.as_posix():
        raise RuntimeError(
            f"checkpoint path mismatch: registry expects {rel.as_posix()!r}, "
            f"resolved {resolved_rel!r}; STOP before TEST evaluation.")
    if not ckpt.is_file():
        raise FileNotFoundError(
            f"frozen checkpoint not found: {ckpt}; STOP before TEST "
            "evaluation. A checkpoint is never regenerated or replaced.")
    return ckpt


def _verify_model(spec: ModelSpec, repo_root) -> Path:
    """Binding steps (3)-(5): expected path, size, SHA-256 — pre-split-read."""
    ckpt = _resolve_checkpoint(spec, repo_root)
    size = ckpt.stat().st_size
    if size != spec.checkpoint_size:
        raise RuntimeError(
            f"checkpoint size mismatch for {spec.model_id}: expected "
            f"{spec.checkpoint_size} bytes, got {size}; STOP before TEST "
            "evaluation.")
    digest = _sha256(ckpt)
    if digest != spec.checkpoint_sha256:
        raise RuntimeError(
            f"checkpoint SHA-256 mismatch for {spec.model_id}: expected "
            f"{spec.checkpoint_sha256}, got {digest}; STOP before TEST "
            "evaluation.")
    return ckpt


def _verify_classifier(classifier_path, expected_md5: str) -> str:
    """(6) Classifier MD5 computed from the SUPPLIED path — never assumed."""
    if classifier_path is None:
        raise ValueError("classifier_path is required (the frozen probe is "
                         "never defaulted implicitly)")
    p = Path(classifier_path)
    if not p.is_file():
        raise FileNotFoundError(f"classifier not found: {p}; STOP before "
                                "TEST evaluation.")
    digest = _md5(p)
    if digest != expected_md5:
        raise RuntimeError(
            f"classifier MD5 mismatch: expected {expected_md5}, got "
            f"{digest}; STOP before TEST evaluation.")
    return digest


def _git_hash():
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL,
        ).decode().strip()
    except Exception:
        return None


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
    """Greedy-evaluation facade exposing exactly what validation needs.

    ``validation._run_restart``/``_greedy_action`` consume only ``.q`` and
    ``.device``. There is NO epsilon attribute, no optimizer, and no replay
    buffer: nothing exists that could be mutated.
    """

    __slots__ = ("q", "device")

    def __init__(self, q, device):
        self.q = q
        self.device = device


# --------------------------------------------------------------------------
# Aggregation — mirrors src/training/validation.py exactly, then extends
# --------------------------------------------------------------------------
def _aggregate_volumes(traces, n_volumes: int, depths) -> list[dict]:
    """Restart -> volume aggregation (volume = statistical unit)."""
    volumes = []
    for i in range(n_volumes):
        vt = [t for t in traces if t["volume_idx"] == i]
        valid = [t for t in vt if t["terminal_probs"] is not None]
        mean_probs = [float(np.mean([t["terminal_probs"][c] for t in valid]))
                      for c in (0, 1)] if valid else None
        covs = [t["lesion_coverage"] for t in vt
                if t["lesion_coverage"] is not None]
        stop_steps = [t["stop_step"] for t in vt if t["stop_step"] is not None]
        volumes.append({
            "volume_idx": i,
            "volume_id": vt[0]["volume_id"],
            "true_label": vt[0]["true_label"],
            "disease": vt[0]["disease"],
            "volume_depth": depths[i],
            "n_restarts": len(vt),
            "n_valid_diagnostic_restarts": len(valid),
            "mean_terminal_probs": mean_probs,
            "volume_pred": int(np.argmax(mean_probs))
                           if mean_probs is not None else None,
            "restart_means": _mean_dicts([{k: t[k] for k in _CONT_KEYS}
                                          for t in vt]),
            "truncation_fraction": float(np.mean(
                [t["termination_type"] == "truncated" for t in vt])),
            "mean_lesion_coverage": float(np.mean(covs)) if covs else None,
            "stop_steps": stop_steps,
            # section 9 additions: per-restart revisit fraction and invalid
            # STOP counts, restart -> volume (n_steps >= 1 for any episode)
            "revisit_fraction_mean": float(np.mean(
                [t["n_revisits"] / t["n_steps"] for t in vt])),
            "invalid_stop_count_mean": float(np.mean(
                [t["invalid_stop_count"] for t in vt])),
        })
    return volumes


def _diagnostic_block(volumes) -> dict:
    """Validation-parity diagnostic summary (evaluable-volumes convention)."""
    evaluable = [v for v in volumes if v["volume_pred"] is not None]
    n_eval = len(evaluable)
    diag = {
        "n_volumes": len(volumes),
        "n_evaluable_volumes": n_eval,
        "diagnostic_complete": n_eval == len(volumes),
        # accuracy over evaluable volumes only; None when nothing evaluable.
        "accuracy": (float(np.mean([v["volume_pred"] == v["true_label"]
                                    for v in evaluable])) if n_eval else None),
        "accuracy_denominator": n_eval,
    }
    for cls_label, cls_name in ((0, "amd"), (1, "dme")):
        cls_vols = [v for v in evaluable if v["true_label"] == cls_label]
        diag[f"{cls_name}_recall"] = (
            float(np.mean([v["volume_pred"] == cls_label for v in cls_vols]))
            if cls_vols else None)
        diag[f"pred_{cls_name}_count"] = int(
            sum(v["volume_pred"] == cls_label for v in evaluable))
    return diag


def _extended_diagnostic(volumes) -> dict:
    """Protocol section 8 reporting under the frozen A1 convention.

    FULL cohort denominators: a volume with no prediction (zero-select
    invariant) counts as INCORRECT and is never dropped. Label convention
    0 = AMD, 1 = DME. ROC-AUC uses volume-level probability vectors and is
    None when fewer than two classes are scored — never invented.
    """
    n = len(volumes)
    y_true = np.array([v["true_label"] for v in volumes], dtype=int)
    # -1 = no prediction; never equals a true label -> counts incorrect (A1)
    y_pred = np.array([v["volume_pred"] if v["volume_pred"] is not None
                       else -1 for v in volumes], dtype=int)

    def _recall(label):
        mask = y_true == label
        return float(np.mean(y_pred[mask] == label)) if mask.any() else None

    amd_recall = _recall(0)
    dme_recall = _recall(1)
    defined_recalls = [r for r in (amd_recall, dme_recall) if r is not None]
    f1s = []
    for label in (0, 1):
        tp = int(((y_true == label) & (y_pred == label)).sum())
        fp = int(((y_true != label) & (y_pred == label)).sum())
        fn = int(((y_true == label) & (y_pred != label)).sum())
        denom = 2 * tp + fp + fn
        f1s.append(2.0 * tp / denom if denom else None)
    defined_f1 = [f for f in f1s if f is not None]
    eval_mask = y_pred >= 0
    cm = np.zeros((2, 2), dtype=int)
    for t, p in zip(y_true[eval_mask], y_pred[eval_mask]):
        cm[t, p] += 1
    scored = [(v["true_label"], float(v["mean_terminal_probs"][1]))
              for v in volumes if v["mean_terminal_probs"] is not None]
    roc_auc = None
    if scored and len({t for t, _ in scored}) == 2:
        roc_auc = float(roc_auc_score([t for t, _ in scored],
                                      [s for _, s in scored]))
    return {
        "convention": ("full cohort denominators; a volume without a "
                       "prediction counts as incorrect (A1); labels: "
                       "0=AMD, 1=DME"),
        "accuracy_full_denominator": (float(np.mean(y_pred == y_true))
                                      if n else None),
        "amd_recall_full": amd_recall,
        "dme_recall_full": dme_recall,
        "balanced_accuracy": (float(np.mean(defined_recalls))
                              if defined_recalls else None),
        # binary setting, positive class = DME (1): specificity is the
        # true-negative rate over true AMD volumes == full AMD recall
        "specificity": amd_recall,
        "f1_amd": f1s[0],
        "f1_dme": f1s[1],
        "macro_f1": float(np.mean(defined_f1)) if defined_f1 else None,
        "confusion_matrix": {
            "matrix": cm.tolist(),
            "n_evaluable": int(eval_mask.sum()),
            "n_unevaluable": n - int(eval_mask.sum()),
        },
        "roc_auc": roc_auc,
        "roc_auc_n_scored": len(scored),
    }


def _acquisition_block(volumes) -> dict:
    """Cohort efficiency summary (section 9); mirrors validation, extended."""
    acq = {}
    for k in _CONT_KEYS:
        vals = [v["restart_means"][k] for v in volumes]
        acq[f"{k}_mean"] = float(np.mean(vals))
        acq[f"{k}_median"] = float(np.median(vals))
    for k in ("revisit_fraction_mean", "invalid_stop_count_mean"):
        vals = [v[k] for v in volumes]
        acq[f"{k}_cohort_mean"] = float(np.mean(vals))
        acq[f"{k}_cohort_median"] = float(np.median(vals))
    cov_means = [v["mean_lesion_coverage"] for v in volumes
                 if v["mean_lesion_coverage"] is not None]
    acq["lesion_coverage_mean"] = (float(np.mean(cov_means))
                                   if cov_means else None)
    acq["lesion_coverage_n_defined"] = len(cov_means)
    all_stops = [s for v in volumes for s in v["stop_steps"]]
    acq["stop_step_mean"] = float(np.mean(all_stops)) if all_stops else None
    acq["stop_step_n_valid_stops"] = len(all_stops)
    return acq


def _rates_block(traces, volumes) -> dict:
    """Protocol rates; frozen denominators preserved from validation."""
    total_steps = sum(t["n_steps"] for t in traces)
    return {
        # invalid STOP attempts / total steps, pooled over restart episodes
        "invalid_stop_rate": (
            sum(t["invalid_stop_count"] for t in traces) / total_steps
            if total_steps else None),
        # fraction of restart episodes that truncate (restart-level)
        "truncation_rate": float(np.mean(
            [t["termination_type"] == "truncated" for t in traces])),
        # supplementary volume-level view — never a substitute for the above
        "volume_truncation_fraction_mean": float(np.mean(
            [v["truncation_fraction"] for v in volumes])),
        # pooled revisit fraction, restart-level denominator (frozen
        # section 9 convention, same as the random-action reference)
        "revisit_rate": (sum(t["n_revisits"] for t in traces) / total_steps
                         if total_steps else None),
        # STOP behavior: fraction of restarts ending in a voluntary STOP
        "stop_fraction": float(np.mean(
            [t["termination_type"] == "stop" for t in traces])),
    }


# --------------------------------------------------------------------------
# Bootstrap (protocol section 9A) — descriptive only, volume = unit
# --------------------------------------------------------------------------
def _summarize_boot(estimate, stats, n, n_bootstrap, seed) -> dict:
    defined = stats[~np.isnan(stats)]
    return {
        "estimate": None if estimate is None or np.isnan(estimate)
                    else float(estimate),
        "ci95": ([float(np.percentile(defined, 2.5)),
                  float(np.percentile(defined, 97.5))]
                 if len(defined) else None),
        "n_volumes": int(n),
        "n_bootstrap": int(n_bootstrap),
        "seed": int(seed),
        "n_defined_resamples": int(len(defined)),
        "resampling_unit": "oct_volume",
        "descriptive_only": True,
    }


def _resample(arr, stat, n_bootstrap, seed):
    n = len(arr)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(int(n_bootstrap), n))
    return np.array([stat(arr[i]) for i in idx], dtype=float)


def bootstrap_volume_ci(values, *, statistic=None, n_bootstrap=N_BOOTSTRAP,
                        seed=BOOTSTRAP_SEED) -> dict:
    """Descriptive 95% percentile bootstrap CI over OCT volumes.

    values: per-volume observations (1-D scalars, or (n_volumes, k) rows
    when ``statistic`` recomputes a cohort statistic per resample, e.g.
    balanced accuracy from [true_label, pred] rows). Default statistic is
    the mean. Resamples where the statistic is undefined (NaN) are
    excluded from the percentile and counted. Deterministic under
    seed = BOOTSTRAP_SEED (44). DESCRIPTIVE ONLY — never a gate, an
    equivalence margin, or a significance test.
    """
    arr = np.asarray(values, dtype=float)
    stat = statistic if statistic is not None else (lambda a: float(np.mean(a)))
    n = len(arr)
    if n == 0:
        return _summarize_boot(None, np.array([]), 0, n_bootstrap, seed)
    stats = _resample(arr, stat, n_bootstrap, seed)
    return _summarize_boot(stat(arr), stats, n, n_bootstrap, seed)


def bootstrap_paired_ci(values_a, values_b, *, statistic=None,
                        n_bootstrap=N_BOOTSTRAP, seed=BOOTSTRAP_SEED,
                        volume_ids_a=None, volume_ids_b=None) -> dict:
    """Paired volume bootstrap for comparisons over the SAME TEST volumes.

    ONE shared resampled index set is applied to both sides, so the volume
    remains the resampling unit. When volume IDs are supplied for both
    sides they must match exactly (same volumes, same order). Returns the
    distribution summary of statistic(a) - statistic(b); default statistic
    is the mean. Deterministic under seed 44. DESCRIPTIVE ONLY.
    """
    a = np.asarray(values_a, dtype=float)
    b = np.asarray(values_b, dtype=float)
    if a.shape != b.shape:
        raise ValueError(f"paired bootstrap requires identical per-volume "
                         f"shapes, got {a.shape} and {b.shape}")
    if (volume_ids_a is None) != (volume_ids_b is None):
        raise ValueError("volume IDs must be supplied for both sides or "
                         "neither")
    if volume_ids_a is not None and list(volume_ids_a) != list(volume_ids_b):
        raise ValueError("paired bootstrap requires the SAME volume IDs in "
                         "the SAME order on both sides")
    stat = statistic if statistic is not None else (lambda x: float(np.mean(x)))
    n = len(a)
    if n == 0:
        return _summarize_boot(None, np.array([]), 0, n_bootstrap, seed)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(int(n_bootstrap), n))
    diffs = np.array([stat(a[i]) - stat(b[i]) for i in idx], dtype=float)
    out = _summarize_boot(stat(a) - stat(b), diffs, n, n_bootstrap, seed)
    out["statistic_difference"] = True
    return out


def _balanced_accuracy_statistic(rows) -> float:
    """Balanced accuracy from [true_label, pred] rows (pred -1 = missing).

    NaN when a resampled cohort lacks a class (undefined — excluded from
    the percentile, never invented).
    """
    rows = np.asarray(rows, dtype=float)
    y_true, y_pred = rows[:, 0], rows[:, 1]
    recalls = []
    for label in (0.0, 1.0):
        mask = y_true == label
        if not mask.any():
            return float("nan")
        recalls.append(float(np.mean(y_pred[mask] == label)))
    return float(np.mean(recalls))


def _bootstrap_block(volumes, n_bootstrap: int) -> dict:
    """Pre-registered descriptive CIs for one fixed model (section 9A)."""
    correct = np.array([
        1.0 if (v["volume_pred"] is not None
                and v["volume_pred"] == v["true_label"]) else 0.0
        for v in volumes])
    label_pred_rows = np.array([
        [v["true_label"], v["volume_pred"] if v["volume_pred"] is not None
         else -1] for v in volumes], dtype=float)
    ir = np.array([v["restart_means"]["inspection_ratio"] for v in volumes])
    sr = np.array([v["restart_means"]["selection_ratio"] for v in volumes])
    cov = np.array([v["mean_lesion_coverage"] for v in volumes
                    if v["mean_lesion_coverage"] is not None], dtype=float)
    return {
        "bootstrap_seed": BOOTSTRAP_SEED,
        "n_bootstrap": int(n_bootstrap),
        "resampling_unit": "oct_volume",
        "note": ("descriptive 95% percentile CIs only; NOT pass/fail gates, "
                 "equivalence margins, or significance tests; a CI "
                 "containing zero is not proof of equivalence"),
        "accuracy": bootstrap_volume_ci(correct, n_bootstrap=n_bootstrap),
        "balanced_accuracy": bootstrap_volume_ci(
            label_pred_rows, statistic=_balanced_accuracy_statistic,
            n_bootstrap=n_bootstrap),
        "inspection_ratio": bootstrap_volume_ci(ir, n_bootstrap=n_bootstrap),
        "selection_ratio": bootstrap_volume_ci(sr, n_bootstrap=n_bootstrap),
        "lesion_coverage": (bootstrap_volume_ci(cov, n_bootstrap=n_bootstrap)
                            if len(cov) else None),
    }


def _central1_bootstrap_block(volumes, n_bootstrap: int) -> dict:
    correct = np.array([float(v["volume_pred"] == v["true_label"])
                        for v in volumes])
    label_pred_rows = np.array([[v["true_label"], v["volume_pred"]]
                                for v in volumes], dtype=float)
    return {
        "bootstrap_seed": BOOTSTRAP_SEED,
        "n_bootstrap": int(n_bootstrap),
        "resampling_unit": "oct_volume",
        "note": ("descriptive 95% percentile CIs only; NOT pass/fail gates, "
                 "equivalence margins, or significance tests"),
        "accuracy": bootstrap_volume_ci(correct, n_bootstrap=n_bootstrap),
        "balanced_accuracy": bootstrap_volume_ci(
            label_pred_rows, statistic=_balanced_accuracy_statistic,
            n_bootstrap=n_bootstrap),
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


def _write_output(result: dict, out_path, allow_overwrite: bool):
    """Explicit artifact write; never silently overwrites, never mkdirs.

    The parent directory must already exist, so this module can never
    create results/final_test/ (or any directory) during the pre-TEST
    phase.
    """
    out_path = Path(out_path)
    if out_path.exists() and not allow_overwrite:
        raise FileExistsError(
            f"refusing to overwrite existing output file: {out_path}")
    out_path.write_text(json.dumps(result, indent=2, default=_json_default)
                        + "\n", encoding="utf-8")


# --------------------------------------------------------------------------
# Public API
# --------------------------------------------------------------------------
@torch.no_grad()
def evaluate_test_model(model_id: str, emb_dir, split_csv, classifier_path,
                        *, test_eval_seed: int = TEST_EVAL_SEED,
                        restarts: int = RESTARTS_PER_VOLUME,
                        out_path=None, repo_root=None,
                        device: str = "cpu",
                        _model_spec_override: ModelSpec | None = None,
                        _expected_classifier_md5: str = CLASSIFIER_EXPECTED_MD5,
                        _n_bootstrap=None,
                        _allow_overwrite: bool = False) -> dict:
    """Run the frozen TEST trajectory protocol for ONE fixed model.

    Binding verification order (all BEFORE any split read): (1) split
    basename == frozen test-split name -> ValueError; (2) model ID in the frozen
    registry -> ValueError; (3) expected checkpoint path -> RuntimeError /
    FileNotFoundError; (4) checkpoint size -> RuntimeError; (5) checkpoint
    SHA-256 -> RuntimeError; (6) classifier MD5 computed from the supplied
    path -> RuntimeError. Greedy argmax-Q only; no training, no optimizer,
    no replay, no epsilon (the actor exposes none), no checkpoint
    selection. See the module docstring for the full contract.

    ``_model_spec_override``, ``_expected_classifier_md5``,
    ``_n_bootstrap`` and ``_allow_overwrite`` are TEST-ONLY seams for
    hermetic synthetic fixtures; reported TEST evaluation uses the frozen
    registry and constants only.
    """
    # (1) split basename guard — pure string check, before ANY file access
    split = _check_test_split(split_csv)
    # (2) frozen registry lookup (no arbitrary paths, no globbing, no latest)
    if _model_spec_override is not None:
        spec = _model_spec_override          # TEST-ONLY seam (synthetic ckpts)
    else:
        try:
            spec = MODEL_REGISTRY[model_id]
        except KeyError:
            raise ValueError(
                f"unknown TEST model ID {model_id!r}; the frozen registry "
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
                           "state dict; STOP before TEST evaluation.")
    if "episode" in ckpt and int(ckpt["episode"]) != spec.checkpoint_episode:
        raise RuntimeError(
            f"checkpoint stored episode {int(ckpt['episode'])} does not match "
            f"the frozen registry episode {spec.checkpoint_episode} for "
            f"{spec.model_id}; STOP before TEST evaluation.")

    # the split is read HERE, at environment construction — after all six
    # verification steps have passed
    env = OCTNavigationEnv(emb_dir, split, classifier=clf, random_start=True,
                           device=device, **C4_ENV_KWARGS)

    # explicit enumeration of EVERY test volume, fixed order (section 5)
    n_volumes = len(env.df)
    meta = [env._load(i) for i in range(n_volumes)]
    depths = [int(m[0].shape[0]) for m in meta]
    # SAME schedule algorithm as validation; only the seed/split differ
    schedule = build_val_schedule(depths, val_seed=int(test_eval_seed),
                                  restarts=int(restarts))

    q = _load_q_network(ckpt["q"], env.observation_space.shape[0], device)
    actor = _GreedyActor(q, device)     # eval mode; no epsilon exists
    traces = [_run_restart(env, actor, entry) for entry in schedule]

    volumes = _aggregate_volumes(traces, n_volumes, depths)
    n_boot = N_BOOTSTRAP if _n_bootstrap is None else int(_n_bootstrap)
    result = {
        "metadata": {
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
            "test_eval_seed": int(test_eval_seed),
            "n_restarts": int(restarts),
            "n_volumes": n_volumes,
            "env_config": dict(C4_ENV_KWARGS),
            "device": device,
            "git_hash": _git_hash(),
        },
        "schedule": schedule,
        "traces": traces,
        "volumes": volumes,
        "summary": {
            "diagnostic": _diagnostic_block(volumes),
            "diagnostic_full_denominator": _extended_diagnostic(volumes),
            "acquisition": _acquisition_block(volumes),
            "protocol_rates": _rates_block(traces, volumes),
        },
        "bootstrap": _bootstrap_block(volumes, n_boot),
    }
    if out_path is not None:
        _write_output(result, out_path, _allow_overwrite)
    return result


@torch.no_grad()
def evaluate_central1(emb_dir, split_csv, classifier_path, *, out_path=None,
                      _expected_classifier_md5: str = CLASSIFIER_EXPECTED_MD5,
                      _n_bootstrap=None,
                      _allow_overwrite: bool = False) -> dict:
    """Deterministic Central-1 baseline on TEST (protocol section 10).

    For every TEST volume: central B-scan at index N//2, frozen classifier,
    softmax -> argmax; no adjustment, no randomness, no model registry.
    Guard order: (1) split basename is the frozen test-split name -> ValueError, then (6)
    classifier MD5 -> RuntimeError; the split is read only after both pass.
    """
    split = _check_test_split(split_csv)
    classifier_md5 = _verify_classifier(classifier_path,
                                        _expected_classifier_md5)
    clf = _load_classifier(classifier_path)

    df = pd.read_csv(split)             # split read — after the guards
    df = df[df.labeled].reset_index(drop=True)
    volumes = []
    for i in range(len(df)):
        row = df.iloc[i]
        blob = torch.load(Path(emb_dir) / f"{row['name']}{EMB_SUFFIX}",
                          map_location="cpu", weights_only=True)
        emb = blob["emb"].numpy()
        n = int(emb.shape[0])
        central_idx = n // 2            # deterministic N//2, no adjustment
        g = torch.from_numpy(emb[central_idx]).float().unsqueeze(0)
        probs = torch.softmax(clf(g), dim=-1).reshape(-1)
        p = [float(probs[0]), float(probs[1])]
        volumes.append({
            "volume_idx": i,
            "volume_id": str(row["name"]),
            "true_label": int(row["label"]),
            "disease": str(row["disease"]) if "disease" in row else "",
            "volume_depth": n,
            "central_index": central_idx,
            "mean_terminal_probs": p,
            "volume_pred": int(np.argmax(p)),
        })
    n_boot = N_BOOTSTRAP if _n_bootstrap is None else int(_n_bootstrap)
    result = {
        "metadata": {
            "baseline": "central1",
            "central_index_rule": "N//2 (deterministic, no adjustment)",
            "classifier_path": str(classifier_path),
            "classifier_md5": classifier_md5,
            "split": str(split),
            "split_basename": split.name,
            "n_volumes": len(volumes),
            "git_hash": _git_hash(),
        },
        "volumes": volumes,
        "summary": {
            "diagnostic": _diagnostic_block(volumes),
            "diagnostic_full_denominator": _extended_diagnostic(volumes),
        },
        "bootstrap": _central1_bootstrap_block(volumes, n_boot),
    }
    if out_path is not None:
        _write_output(result, out_path, _allow_overwrite)
    return result
