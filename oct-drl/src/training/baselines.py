"""Phase 5C-B1 addendum — frozen matched baselines from validation traces.

Implements, EXACTLY, the frozen addendum
``reports/05c_b1_addendum_matched_baselines.md`` (FROZEN 2026-10-22,
commit 12ac099). This module COMPUTES reference baselines only; it
implements no B1 gate thresholds, no selection logic, and never touches
the test split. It consumes saved validation traces
(``val_traces_ep*.jsonl`` written by ``src/training/train_rl.py`` from
``src/training/validation.py``) plus val-only embedding files. Burden is
post-hoc evaluation only — it never enters any observation or policy
state. No RL policy or environment state is modified.

Public API
----------

Frozen, non-tunable module-level constants (addendum "Frozen constants";
recorded in every output artifact; never CLI/tuning knobs)::

    BASELINE_SEED      = 42     # A2/A3 Monte Carlo draws
    RANDOM_POLICY_SEED = 43     # §9 random-action revisit reference
    N_BASELINE_DRAWS   = 1000

::

    compute_baselines(traces_path, emb_dir, split_csv, classifier_path,
                      *, out_path=None) -> dict

    traces_path     JSONL of per-restart validation trace records.
    emb_dir         directory of ``{volume_id}.emb.pt`` files, each holding
                    {"emb": (N,512) tensor, "burden": (N,) tensor}.
    split_csv       validation split CSV; the FILENAME must be exactly
                    "val.csv" — anything else (train.csv, the test split,
                    validation.csv, foo.csv) raises ValueError BEFORE any
                    file is read. The test split is never inspected.
    classifier_path REQUIRED (None raises ValueError). The frozen probe,
                    loaded exactly as src/training/train_rl.py does:
                    torch.load(..., weights_only=True)["classifier"] into a
                    default VolumeClassifier, eval(), frozen parameters.
                    Its path and ACTUAL computed MD5 are recorded in the
                    output (the MD5 is computed, never hard-coded).
    out_path        optional; if given, the result dict is also written
                    there as JSON (None serializes as null — intended for
                    undefined coverage).

Frozen baselines (see the addendum for binding definitions)
-----------------------------------------------------------

A2 — selection-matched Random-K. Per restart, K_vr = trace n_selected,
N_v = trace volume_depth. N_BASELINE_DRAWS draws of K_vr distinct indices
uniformly without replacement from range(N_v); coverage_d =
min(1, burden[drawn].sum() / B_v) with B_v = burden.sum(); B_v == 0 ->
undefined (excluded); K_vr == 0 with B_v > 0 -> 0.0 (not skipped).
Aggregation: draws -> restart mean -> volume mean -> cohort mean over
volumes with defined coverage = "random_k_coverage_bar", the SOLE
§10/§12 coverage bar.

A3 — inspection-matched Random-M (NOT the rejected two-stage M->K
sampler; K is never sampled from M). Per restart, M_vr = trace
n_unique_visited (>= 1). Per draw: I_d = M_vr distinct indices uniform
without replacement; g_d = mean(emb[I_d]); p_d = softmax(classifier(g_d))
under torch.no_grad(), exactly mirroring
validation._terminal_probs semantics; inspection_coverage_d =
min(1, burden[I_d].sum() / B_v) (B_v == 0 -> undefined; this is coverage
of the INSPECTED set, never interchanged with A2 selected coverage).
Aggregation: arithmetic MEAN of the 1000 p_d vectors per restart (never
majority vote of argmax labels) -> mean over the volume's restarts ->
volume_pred = argmax. Cohort diagnostics at VOLUME level only, FULL
denominators (/n_volumes, /n AMD volumes, /n DME volumes); a volume with
no available prediction counts as INCORRECT (A1) and is never dropped.

Random-action revisit reference (§9, descriptive only, separate from A3):
a uniform-random-ACTION policy over all 8 actions {0..7} is run in
OCTNavigationEnv(emb_dir, val.csv, classifier=None, max_steps=64) for
each trace restart with reset(seed=trace reset_seed, options={volume_idx,
start_pos}). reward_version is the env default "v1": the collected
metrics (n_revisits, n_steps, unique_visited) depend only on environment
dynamics, which are reward-version-independent, so the reward version is
irrelevant to this reference. Env semantics unchanged (invalid STOP does
not terminate, duplicate SELECT unchanged, truncation stays truncation).
revisit_rate = n_revisits_total / n_steps_total POOLED over restarts
(frozen denominator); inspection_ratio_mean = restart-level mean of
len(unique_visited)/n.

RNG discipline (frozen): ONE np.random.default_rng(BASELINE_SEED) stream
for ALL A2+A3 Monte Carlo draws, consumed in fixed deterministic loop
order volume -> restart -> draw; within each draw the A2 subset is drawn
first, then the A3 subset. Subset draws are performed unconditionally
(even when B_v == 0 or K == 0) so stream consumption never depends on
data values. A SEPARATE np.random.default_rng(RANDOM_POLICY_SEED) stream
drives the random-action reference, so changes to A2/A3 draw consumption
cannot affect it. Training seed, val_seed, and agent RNGs are never used.

The private keyword ``_n_draws`` (default None -> N_BASELINE_DRAWS) is a
TEST-ONLY seam for hermetic sanity checks; it is not part of the frozen
API and must never be used for reported baselines. The frozen
N_BASELINE_DRAWS = 1000 is the only default.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from src.env.oct_navigation_env import OCTNavigationEnv
from src.models.classifier import VolumeClassifier

# Frozen, non-tunable evaluation constants (addendum "Frozen constants").
BASELINE_SEED = 42
RANDOM_POLICY_SEED = 43
N_BASELINE_DRAWS = 1000

EXPECTED_SPLIT_NAME = "val.csv"
EMB_SUFFIX = ".emb.pt"
N_ACTIONS = 8  # {-32, -8, -1, +1, +8, +32, SELECT, STOP}
RANDOM_REFERENCE_MAX_STEPS = 64


def _check_val_split(split_csv) -> Path:
    """Accept only the validation split; reject anything else before read."""
    p = Path(split_csv)
    if p.name != EXPECTED_SPLIT_NAME:
        raise ValueError(
            f"Matched baselines accept only {EXPECTED_SPLIT_NAME!r}; "
            f"got {p.name!r}. train/test splits are rejected before reading.")
    return p


def _md5(path) -> str:
    """Actual MD5 hex digest of the file (computed, never hard-coded)."""
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _load_classifier(classifier_path) -> VolumeClassifier:
    """Load the frozen probe exactly as src/training/train_rl.py does."""
    ckpt = torch.load(classifier_path, weights_only=True)
    clf = VolumeClassifier()
    clf.load_state_dict(ckpt["classifier"])
    clf.eval()
    for p in clf.parameters():
        p.requires_grad_(False)
    return clf


def _load_traces(traces_path) -> list[dict]:
    """Per-restart trace records, in fixed (volume_idx, restart_id) order."""
    traces = []
    with open(traces_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                traces.append(json.loads(line))
    return sorted(traces, key=lambda t: (t["volume_idx"], t["restart_id"]))


def _load_volume_arrays(emb_dir, volume_id: str):
    """(emb, burden) numpy arrays; same loading pattern as the env/eval code."""
    blob = torch.load(Path(emb_dir) / f"{volume_id}{EMB_SUFFIX}",
                      map_location="cpu", weights_only=True)
    return blob["emb"].numpy(), blob["burden"].numpy()


def _restart_baselines(trace: dict, emb: np.ndarray, burden: np.ndarray,
                       clf: VolumeClassifier, rng: np.random.Generator,
                       n_draws: int) -> dict:
    """A2 + A3 Monte Carlo draws for one restart (one BASELINE_SEED stream)."""
    n = int(trace["volume_depth"])
    k = int(trace["n_selected"])          # K_vr (A2 matching count)
    m = int(trace["n_unique_visited"])    # M_vr >= 1 (A3 matching count)
    if not 0 <= k <= n:
        raise ValueError(f"trace n_selected {k} outside [0, {n}]")
    if not 1 <= m <= n:
        raise ValueError(f"trace n_unique_visited {m} outside [1, {n}]")
    b_total = float(burden.sum())         # B_v

    cov_k, cov_m, probs = [], [], []
    for _ in range(n_draws):
        # Fixed consumption order per draw: A2 subset first, then A3.
        # Draws are unconditional so the stream never depends on data.
        sel = rng.choice(n, size=k, replace=False)
        insp = rng.choice(n, size=m, replace=False)
        if b_total > 0:
            # K == 0 -> empty selection sums to 0.0 -> coverage 0.0.
            cov_k.append(min(1.0, float(burden[sel].sum()) / b_total))
            cov_m.append(min(1.0, float(burden[insp].sum()) / b_total))
        g = torch.from_numpy(emb[insp].mean(axis=0)).float().unsqueeze(0)
        p = torch.softmax(clf(g), dim=-1).reshape(-1)
        probs.append([float(p[0]), float(p[1])])

    probs_mean = [float(np.mean([p[c] for p in probs])) for c in (0, 1)]
    return {
        "volume_idx": int(trace["volume_idx"]),
        "volume_id": str(trace["volume_id"]),
        "restart_id": int(trace["restart_id"]),
        "K_vr": k,
        "M_vr": m,
        # None (undefined) iff B_v == 0 — excluded downstream, never 0-filled.
        "random_k_coverage_mean": float(np.mean(cov_k)) if cov_k else None,
        "inspection_coverage_mean": float(np.mean(cov_m)) if cov_m else None,
        # arithmetic mean of probability vectors — never majority vote
        "inspection_matched_probs_mean": probs_mean,
        "inspection_matched_pred": int(np.argmax(probs_mean)),
    }


def _volume_baselines(volume_idx: int, restarts: list[dict],
                      true_label: int) -> dict:
    """Restart -> volume aggregation (volume = statistical unit)."""
    cov_k = [r["random_k_coverage_mean"] for r in restarts
             if r["random_k_coverage_mean"] is not None]
    cov_m = [r["inspection_coverage_mean"] for r in restarts
             if r["inspection_coverage_mean"] is not None]
    valid = [r["inspection_matched_probs_mean"] for r in restarts
             if r["inspection_matched_probs_mean"] is not None]
    volume_probs = ([float(np.mean([p[c] for p in valid])) for c in (0, 1)]
                    if valid else None)
    return {
        "volume_idx": int(volume_idx),
        "volume_id": restarts[0]["volume_id"],
        "true_label": int(true_label),
        "random_k_coverage_mean": float(np.mean(cov_k)) if cov_k else None,
        "inspection_coverage_mean": float(np.mean(cov_m)) if cov_m else None,
        "inspection_matched_volume_probs": volume_probs,
        # None only if NO restart has a prediction (A1: counts incorrect)
        "inspection_matched_volume_pred": int(np.argmax(volume_probs))
        if volume_probs is not None else None,
    }


def _random_action_reference(traces: list[dict], emb_dir, split: Path) -> dict:
    """§9 uniform-random-ACTION revisit reference (descriptive only).

    Read-only use of the environment with unchanged semantics; a separate
    np.random.default_rng(RANDOM_POLICY_SEED) stream, independent of the
    BASELINE_SEED stream. reward_version is the env default "v1" — the
    collected metrics are reward-independent.
    """
    env = OCTNavigationEnv(emb_dir, split, classifier=None,
                           max_steps=RANDOM_REFERENCE_MAX_STEPS)
    rng = np.random.default_rng(RANDOM_POLICY_SEED)
    n_revisits_total = 0
    n_steps_total = 0
    ratios = []
    for trace in traces:
        env.reset(seed=int(trace["reset_seed"]),
                  options={"volume_idx": int(trace["volume_idx"]),
                           "start_pos": int(trace["start_pos"])})
        while True:
            action = int(rng.integers(0, N_ACTIONS))
            _, _, terminated, truncated, _ = env.step(action)
            if terminated or truncated:
                break
        n_revisits_total += int(env.n_revisits)
        n_steps_total += int(env.t)
        ratios.append(len(env.unique_visited) / env.n)
    return {
        # pooled over restarts — the frozen restart-level denominator
        "revisit_rate": (n_revisits_total / n_steps_total
                         if n_steps_total else None),
        "n_revisits_total": n_revisits_total,
        "n_steps_total": n_steps_total,
        "inspection_ratio_mean": float(np.mean(ratios)) if ratios else None,
    }


@torch.no_grad()
def compute_baselines(traces_path, emb_dir, split_csv, classifier_path,
                      *, out_path=None, _n_draws=None) -> dict:
    """Compute the frozen matched baselines (A2, A3, §9 random reference).

    See the module docstring for the full contract. ``_n_draws`` is a
    TEST-ONLY seam; reported baselines always use N_BASELINE_DRAWS = 1000.
    """
    split = _check_val_split(split_csv)   # reject before ANY file is read
    if classifier_path is None:
        raise ValueError("classifier_path is required (the frozen probe is "
                         "never defaulted implicitly)")
    n_draws = N_BASELINE_DRAWS if _n_draws is None else int(_n_draws)

    traces = _load_traces(traces_path)
    clf = _load_classifier(classifier_path)
    classifier_record = {"path": str(classifier_path),
                         "md5": _md5(classifier_path)}

    # ONE BASELINE_SEED stream for ALL A2+A3 draws, consumed in fixed
    # volume -> restart -> draw order.
    rng = np.random.default_rng(BASELINE_SEED)
    per_restart: list[dict] = []
    per_volume: list[dict] = []
    by_volume: dict[int, list[dict]] = {}
    for trace in traces:
        by_volume.setdefault(int(trace["volume_idx"]), []).append(trace)
    for volume_idx in sorted(by_volume):
        vtraces = by_volume[volume_idx]
        emb, burden = _load_volume_arrays(emb_dir, vtraces[0]["volume_id"])
        restarts = [_restart_baselines(t, emb, burden, clf, rng, n_draws)
                    for t in vtraces]
        per_restart.extend(restarts)
        per_volume.append(_volume_baselines(
            volume_idx, restarts, int(vtraces[0]["true_label"])))

    # ---- cohort (volume level only, FULL denominators; A1) ----
    n_volumes = len(per_volume)
    bar_vals = [v["random_k_coverage_mean"] for v in per_volume
                if v["random_k_coverage_mean"] is not None]
    insp_cov = [v["inspection_coverage_mean"] for v in per_volume
                if v["inspection_coverage_mean"] is not None]

    def _correct(v) -> bool:
        # unavailable prediction counts as INCORRECT (A1) — never dropped
        pred = v["inspection_matched_volume_pred"]
        return pred is not None and pred == v["true_label"]

    cohort = {
        # A2 cohort mean over volumes with defined coverage — sole §10/§12 bar
        "random_k_coverage_bar": (float(np.mean(bar_vals))
                                  if bar_vals else None),
        "inspection_matched_accuracy": (float(np.mean([_correct(v)
                                        for v in per_volume]))
                                        if n_volumes else None),
        "inspection_coverage_mean": (float(np.mean(insp_cov))
                                     if insp_cov else None),
        "n_volumes": n_volumes,
        "n_coverage_defined": len(bar_vals),
    }
    for label, name in ((0, "amd"), (1, "dme")):
        cls_vols = [v for v in per_volume if v["true_label"] == label]
        cohort[f"inspection_matched_{name}_recall"] = (
            float(np.mean([_correct(v) for v in cls_vols]))
            if cls_vols else None)

    result = {
        "baseline_seed": BASELINE_SEED,
        "random_policy_seed": RANDOM_POLICY_SEED,
        "n_draws": n_draws,
        "source_traces": Path(traces_path).name,
        "split": split.name,
        "classifier": classifier_record,
        "per_restart": per_restart,
        "per_volume": per_volume,
        "cohort": cohort,
        "random_action_reference": _random_action_reference(
            traces, emb_dir, split),
    }
    if out_path is not None:
        Path(out_path).write_text(json.dumps(result, indent=2) + "\n",
                                  encoding="utf-8")
    return result
