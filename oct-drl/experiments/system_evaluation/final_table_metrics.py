"""Phase 6 system evaluation — final comparison-table diagnostic metrics.

Computes VALIDATION-ONLY diagnostic metrics (accuracy, AUC, F1) for the
four non-DRL comparison methods and, under the deterministic DRL protocol,
for the three frozen C4 agents, on the official 18-volume labeled
validation cohort (``common.load_labeled_val_volumes()``).

Label encoding (verified against ``data/splits/val.csv`` and the env /
classifier conventions in ``src/env/oct_navigation_env.py`` and
``src/training/validation.py``): **AMD = label 0, DME = label 1**. The
positive class for AUC/F1 is AMD (label 0); the scored probability is
``prob_amd = softmax(classifier(mean-pooled embeddings))[0]``.

Methods:

- ``full_volume``   — mean of ALL N embeddings per volume.
- ``random_k``      — K distinct uniform-random indices; per-volume stream
  ``np.random.default_rng(20261 + volume_idx)`` drawn once per volume
  (``latency_eval.RANDOM_K_SEED``).
- ``uniform_k``     — ``unique(rint(linspace(0, N-1, K)))``.
- ``central_k``     — K consecutive indices centered on ``N//2``.
- ``drl_C4-S1/S2/S3`` — deterministic greedy episode:
  ``OCTNavigationEnv(EMB_DIR, val.csv, classifier, random_start=True,
  **common.c4_env_kwargs())``, actor via ``common.load_frozen_actor``,
  reset seed 4502 and ``start_pos = N//2`` for every volume (the §14A
  controlled middle stratum, identical to ``latency_eval``), terminal
  probs from the selected evidence (``validation._terminal_probs``).
  **Zero-selection rule:** a volume whose episode ends with zero
  selections has no diagnostic representation; the empty pooled vector is
  never classified, ``prob_amd``/``pred`` are recorded as null, and the
  volume counts as INCORRECT for accuracy/F1 and is excluded from AUC
  (``n_scored`` recorded per method).

K per volume = ``max(1, ceil(mean unique selected))`` from the frozen
C4-S1 validation trace (``latency_eval.load_k_per_volume``); fallback K=1
for volumes absent from the trace. All index definitions are imported from
``experiments/system_evaluation/latency_eval.py`` — never re-implemented.

AUC is ``sklearn.metrics.roc_auc_score`` on the AMD-class probability; if
sklearn is unavailable a rank-based (Mann–Whitney) fallback is used and
``auc_method`` records which ran. F1 is binary with ``pos_label=0`` (AMD).

Also recorded (post-hoc, from the stored burden — evaluation information
only, never an observation input): mean selected-scan lesion coverage per
method, ``sum(burden[selected]) / sum(burden)`` per volume.

Validation-only: ``data/splits/test.csv`` is never read; the frozen trees
``results/final_test/`` and ``results/5d_adaptivity/`` are never written
(enforced by ``common``). No training or tuning; everything deterministic.

CSV columns: method, volume_id, prob_amd, pred, label, correct. Cohort
aggregate rows carry ``volume_id=ALL`` with ``correct`` = cohort accuracy
and the remaining value columns empty.

Run as::

    PYTHONPATH=. ../../../tools/tools/python.exe \
        experiments/system_evaluation/final_table_metrics.py
"""

from __future__ import annotations

import numpy as np
import torch

from experiments.system_evaluation import common
from experiments.system_evaluation.latency_eval import (
    DRL_RESET_SEED,
    RANDOM_K_SEED,
    _classify_pooled,
    baseline_indices,
    load_k_per_volume,
)
from src.env.oct_navigation_env import OCTNavigationEnv
from src.training.validation import _greedy_action, _terminal_probs

INDEX_METHODS = ("full_volume", "random_k", "uniform_k", "central_k")
DRL_MODEL_IDS = ("C4-S1", "C4-S2", "C4-S3")
METHODS = INDEX_METHODS + tuple(f"drl_{m}" for m in DRL_MODEL_IDS)

VAL_CSV = common.SPLITS_DIR / "val.csv"
CSV_FIELDS = ("method", "volume_id", "prob_amd", "pred", "label", "correct")

POS_LABEL = 0  # AMD = label 0 (verified against data/splits/val.csv)


# ---------------------------------------------------------------------------
# metrics
# ---------------------------------------------------------------------------

def _auc_rank_based(labels: list[int], scores: list[float]) -> float:
    """Mann–Whitney rank-based AUC fallback (positive class = POS_LABEL)."""
    pos = [s for y, s in zip(labels, scores) if y == POS_LABEL]
    neg = [s for y, s in zip(labels, scores) if y != POS_LABEL]
    if not pos or not neg:
        raise ValueError("rank-based AUC needs both classes present")
    wins = 0.0
    for ps in pos:
        for ns in neg:
            wins += 1.0 if ps > ns else 0.5 if ps == ns else 0.0
    return wins / (len(pos) * len(neg))


def _auc(labels: list[int], scores: list[float]) -> tuple[float, str]:
    """AUC for the AMD positive class (label 0) from ``prob_amd`` scores.

    sklearn's binary ``roc_auc_score`` expects the score of the GREATER
    label (DME = 1), so the AMD-class probability is passed as its
    complement ``1 - prob_amd == prob_dme``; this is numerically identical
    to the rank AUC of ``prob_amd`` with AMD as the positive class (and to
    the fallback below).
    """
    try:
        from sklearn.metrics import roc_auc_score

        return (float(roc_auc_score(labels, [1.0 - s for s in scores])),
                "sklearn roc_auc_score (AMD positive; score = 1 - prob_amd)")
    except ImportError:
        return (_auc_rank_based(labels, scores),
                "rank-based Mann-Whitney (AMD positive; score = prob_amd)")


def _f1(labels: list[int], preds: list[int]) -> float:
    """Binary F1, positive class AMD (label 0)."""
    try:
        from sklearn.metrics import f1_score

        return float(f1_score(labels, preds, pos_label=POS_LABEL,
                              zero_division=0))
    except ImportError:
        tp = sum(1 for y, p in zip(labels, preds)
                 if y == POS_LABEL and p == POS_LABEL)
        fp = sum(1 for y, p in zip(labels, preds)
                 if y != POS_LABEL and p == POS_LABEL)
        fn = sum(1 for y, p in zip(labels, preds)
                 if y == POS_LABEL and p != POS_LABEL)
        return 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0


def _coverage(burden: np.ndarray, idxs: np.ndarray) -> float | None:
    """Post-hoc lesion coverage of a selected index set (never observed)."""
    total = float(burden.sum())
    if total <= 0:
        return None
    return float(burden[idxs].sum() / total)


# ---------------------------------------------------------------------------
# per-method runners
# ---------------------------------------------------------------------------

def _run_index_method(method: str, clf, cohort: list[dict],
                      k_per_volume: dict[str, int]) -> list[dict]:
    rows = []
    for volume_idx, vol in enumerate(cohort):
        volume_id, n = str(vol["name"]), int(vol["n_slices"])
        emb, burden = common.load_embeddings(volume_id)
        idxs = (np.arange(n) if method == "full_volume"
                else baseline_indices(method, n,
                                      k_per_volume.get(volume_id, 1),
                                      volume_idx))
        probs = _classify_pooled(clf, emb, idxs)
        rows.append({
            "method": method, "volume_id": volume_id,
            "prob_amd": probs[0], "pred": int(probs[1] > probs[0]),
            "label": int(vol["label"]),
            "k": int(len(idxs)),
            "lesion_coverage": _coverage(burden, idxs),
        })
    return rows


@torch.no_grad()
def _run_drl_method(model_id: str, actor, clf, cohort: list[dict]
                    ) -> list[dict]:
    """Deterministic DRL protocol: reset seed 4502, start_pos = N//2."""
    rows = []
    for volume_idx, vol in enumerate(cohort):
        volume_id, n = str(vol["name"]), int(vol["n_slices"])
        env = OCTNavigationEnv(common.EMB_DIR, VAL_CSV, classifier=clf,
                               random_start=True, device=common.DEVICE,
                               **common.c4_env_kwargs())
        state, _ = env.reset(seed=DRL_RESET_SEED,
                             options={"volume_idx": int(volume_idx),
                                      "start_pos": int(n) // 2})
        while True:
            action = _greedy_action(actor, state)
            state, _, terminated, truncated, _ = env.step(action)
            if terminated or truncated:
                break
        probs = _terminal_probs(env)
        _emb, burden = common.load_embeddings(volume_id)
        selected = np.array(sorted(env.selected), dtype=int)
        cov = (_coverage(burden, selected) if len(selected) else 0.0)
        if probs is None:
            # Zero-selection rule: no diagnostic representation exists; the
            # empty pooled vector is never classified and the volume counts
            # as INCORRECT.
            rows.append({"method": f"drl_{model_id}", "volume_id": volume_id,
                         "prob_amd": None, "pred": None,
                         "label": int(vol["label"]), "correct": 0,
                         "k": 0, "lesion_coverage": cov,
                         "n_unique_visited": int(len(env.unique_visited)),
                         "termination": env.termination_type,
                         "zero_selection": True})
        else:
            pred = int(probs[1] > probs[0])
            rows.append({"method": f"drl_{model_id}", "volume_id": volume_id,
                         "prob_amd": probs[0], "pred": pred,
                         "label": int(vol["label"]),
                         "correct": int(pred == int(vol["label"])),
                         "k": int(len(selected)), "lesion_coverage": cov,
                         "n_unique_visited": int(len(env.unique_visited)),
                         "termination": env.termination_type,
                         "zero_selection": False})
    return rows


# ---------------------------------------------------------------------------
# aggregation
# ---------------------------------------------------------------------------

def _summarize(method: str, rows: list[dict]) -> dict:
    labels = [r["label"] for r in rows]
    # accuracy / F1: zero-selection rows already carry correct=0 and are
    # excluded from F1 (no prediction exists); AUC scores only rows with a
    # probability.
    accuracy = float(np.mean([r["correct"] for r in rows]))
    scored = [r for r in rows if r["prob_amd"] is not None]
    auc, auc_method = _auc([r["label"] for r in scored],
                           [r["prob_amd"] for r in scored])
    f1_rows = [r for r in rows if r["pred"] is not None]
    f1 = _f1([r["label"] for r in f1_rows], [r["pred"] for r in f1_rows])
    covs = [r["lesion_coverage"] for r in rows
            if r["lesion_coverage"] is not None]
    return {
        "accuracy": accuracy,
        "auc": auc,
        "auc_method": auc_method,
        "f1": f1,
        "f1_positive_class": "AMD (label 0)",
        "n_volumes": len(rows),
        "n_scored_auc": len(scored),
        "n_zero_selection": sum(1 for r in rows if r.get("zero_selection")),
        "mean_lesion_coverage_posthoc": (float(np.mean(covs))
                                         if covs else None),
    }


def main() -> None:
    common.check_val_split(VAL_CSV)          # validation-only, before any read
    common.ensure_output_dirs()
    cohort = common.load_labeled_val_volumes()
    clf = common.load_classifier()
    classifier_md5 = common.classifier_md5()
    k_per_volume = load_k_per_volume()

    all_rows: list[dict] = []
    for method in INDEX_METHODS:
        for r in _run_index_method(method, clf, cohort, k_per_volume):
            r["correct"] = int(r["pred"] == r["label"])
            all_rows.append(r)

    probe_env = OCTNavigationEnv(common.EMB_DIR, VAL_CSV, classifier=clf,
                                 random_start=True, device=common.DEVICE,
                                 **common.c4_env_kwargs())
    state_dim = int(probe_env.observation_space.shape[0])
    for model_id in DRL_MODEL_IDS:
        actor = common.load_frozen_actor(model_id, state_dim)[0]
        all_rows.extend(_run_drl_method(model_id, actor, clf, cohort))

    summaries = {m: _summarize(m, [r for r in all_rows if r["method"] == m])
                 for m in METHODS}

    csv_rows = []
    for r in all_rows:
        csv_rows.append({
            "method": r["method"], "volume_id": r["volume_id"],
            "prob_amd": ("" if r["prob_amd"] is None else r["prob_amd"]),
            "pred": ("" if r["pred"] is None else r["pred"]),
            "label": r["label"], "correct": r["correct"],
        })
    for m in METHODS:
        csv_rows.append({"method": m, "volume_id": "ALL", "prob_amd": "",
                         "pred": "", "label": "",
                         "correct": summaries[m]["accuracy"]})
    csv_path = common.write_csv(
        common.RESULTS_DIR / "final_table_metrics.csv",
        list(CSV_FIELDS), csv_rows)

    registry = common.model_registry()
    payload = {
        "section": "system_evaluation/final_table_metrics",
        "label_encoding": "AMD = 0 (positive class), DME = 1; verified "
                          "against data/splits/val.csv",
        "hardware_info": common.hardware_info(),
        "cohort": {"source": "common.load_labeled_val_volumes()",
                   "n_volumes": len(cohort),
                   "volume_ids": [str(v["name"]) for v in cohort]},
        "k_per_volume": k_per_volume,
        "seeds": {"random_k_base_seed": RANDOM_K_SEED,
                  "random_k_per_volume_seed": "RANDOM_K_SEED + volume_idx",
                  "drl_reset_seed": DRL_RESET_SEED,
                  "drl_start_pos": "N // 2"},
        "classifier_md5": classifier_md5,
        "frozen_models": {mid: {"checkpoint_path": s.checkpoint_path,
                                "checkpoint_episode": s.checkpoint_episode,
                                "checkpoint_sha256": s.checkpoint_sha256}
                          for mid, s in registry.items()},
        "zero_selection_rule": "a DRL volume with zero selections is never "
                               "classified (no fabricated probability); it "
                               "counts as INCORRECT for accuracy and is "
                               "excluded from AUC",
        "methods": summaries,
        "per_volume_rows": all_rows,
    }
    json_path = common.write_json(
        common.RESULTS_DIR / "final_table_metrics.json", payload)

    print(f"wrote {csv_path}")
    print(f"wrote {json_path}")
    for m in METHODS:
        s = summaries[m]
        print(f"{m:12s} acc={s['accuracy']:.4f} auc={s['auc']:.4f} "
              f"f1={s['f1']:.4f} coverage={s['mean_lesion_coverage_posthoc']}")


if __name__ == "__main__":
    main()
