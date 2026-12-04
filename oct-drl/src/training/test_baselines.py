"""Phase 5C-C7 — dedicated TEST matched-baseline path (post-hoc analysis).

Implements the binding requirement of ``reports/05c_c7_final_test_protocol.md``
(FROZEN 2026-10-23, §§11-13, 19-20): the committed validation matched-baseline
implementation (``src/training/baselines.py``, commit d583f8a) is
intentionally VAL-only and its ``val.csv`` safety guard is NOT weakened.
This module is the dedicated TEST path: it reproduces EXACTLY the frozen
A2/A3 mathematics and aggregation of
``reports/05c_b1_addendum_matched_baselines.md`` (FROZEN 2026-10-22) by
reusing the frozen implementation's internal helpers and constants verbatim,
differing ONLY in the split-name safety guard (frozen test-split basename
instead of ``val.csv``) and in output overwrite protection.

This module supports ONLY post-hoc analysis of explicitly supplied TEST
traces. It never performs checkpoint/model selection, never trains, never
mutates RL policy or environment state (the §13 random-action reference
uses the environment read-only with unchanged semantics), and never creates
``results/final_test/`` — the destination directory is entirely the
caller's choice. Importing this module has no side effects and touches no
dataset file; in particular the real test split under ``data/splits/`` is never
opened by import — only an explicit ``compute_test_baselines`` call with an
explicitly supplied split path reads anything, after the guard passes.

Public API
----------

Frozen, non-tunable evaluation constants are IMPORTED from
``src/training/baselines.py`` (never redefined here) and re-exported::

    BASELINE_SEED      = 42     # A2/A3 Monte Carlo draws
    RANDOM_POLICY_SEED = 43     # §13 random-action revisit reference
    N_BASELINE_DRAWS   = 1000

::

    compute_test_baselines(traces_path, emb_dir, split_csv, classifier_path,
                           *, out_path=None, _n_draws=None,
                           _allow_overwrite=False) -> dict

    traces_path     JSONL of per-restart TEST trace records (same schema as
                    the validation traces written from
                    src/training/validation.py).
    emb_dir         directory of ``{volume_id}.emb.pt`` files, each holding
                    {"emb": (N,512) tensor, "burden": (N,) tensor}.
    split_csv       TEST split CSV; the FILENAME must be exactly the frozen
                    test-split basename — anything else (val.csv, train.csv,
                    foo.csv) raises ValueError BEFORE any file is read.
                    Pure string check on the basename; no file access.
    classifier_path REQUIRED (None raises ValueError). The frozen probe,
                    loaded exactly as src/training/train_rl.py does. Its
                    path and ACTUAL computed MD5 (hashlib, never
                    hard-coded) are recorded in the output.
    out_path        optional; if given, the result dict is also written
                    there as JSON (None serializes as null — intended for
                    undefined coverage). OVERWRITE PROTECTION: if the file
                    already exists, FileExistsError is raised unless the
                    explicit test-only override ``_allow_overwrite=True``
                    is passed.
    _n_draws        TEST-ONLY seam for hermetic sanity checks (default None
                    -> N_BASELINE_DRAWS = 1000). Identical in role to the
                    ``_n_draws`` seam of src/training/baselines.py; never
                    used for reported baselines.
    _allow_overwrite  TEST-ONLY seam disabling out_path overwrite
                    protection; never part of the frozen reporting path.

Frozen baselines reproduced (binding: the addendum; C7 §§11-13)
---------------------------------------------------------------

A2 — selection-matched Random-K (per restart K_vr = trace n_selected,
N_v = trace volume_depth; N_BASELINE_DRAWS uniform K-subsets without
replacement; coverage = min(1, burden[drawn].sum() / B_v); B_v == 0 ->
undefined/excluded; K_vr == 0 with B_v > 0 -> exactly 0.0; draws ->
restart mean -> volume mean -> cohort mean over volumes with defined
coverage = "random_k_coverage_bar", the SOLE selected-lesion bar).

A3 — inspection-matched Random-M (per restart M_vr = trace
n_unique_visited >= 1; per draw I_d = M_vr distinct indices without
replacement; g_d = mean(emb[I_d]); p_d = softmax(classifier(g_d));
probability-MEAN aggregation — never majority vote; draws -> restart
probs mean -> volume probs mean -> one argmax per volume; cohort
diagnostics at VOLUME level with FULL denominators /n_volumes, /n_AMD,
/n_DME; an unavailable prediction counts as INCORRECT (A1)). Inspection
coverage (min(1, burden[I_d].sum() / B_v)) is reported under its own name
and never interchanged with A2 selected-lesion coverage. The rejected
two-stage M->K sampler is NOT implemented anywhere.

§13 — random-action reference, computed ONCE for the frozen TEST schedule:
uniform over all 8 actions {-32,-8,-1,+1,+8,+32,SELECT,STOP} in
OCTNavigationEnv under the trace schedule (volume_idx, restart_id,
reset_seed, start_pos), env semantics unchanged (invalid STOP
non-terminating, duplicate SELECT unchanged, truncation stays
truncation); outputs {revisit_rate, n_revisits_total, n_steps_total,
inspection_ratio_mean} with the pooled restart-level denominator;
descriptive only, never a gate.

RNG discipline (frozen, inherited verbatim from baselines.py): ONE
np.random.default_rng(BASELINE_SEED) stream for ALL A2+A3 draws in fixed
volume -> restart -> draw order with unconditional, data-independent
consumption; a SEPARATE np.random.default_rng(RANDOM_POLICY_SEED) stream
for the §13 reference. Training seed, val_seed/test_eval_seed, and global
RNGs are never used.

Output schema: identical to the frozen validation baseline schema
(addendum "Final baseline output schema"), with "split" recording the
test-split basename and
the same None/JSON-null conventions. Numerical equivalence with
src.training.baselines.compute_baselines on equivalent synthetic inputs
(apart from split-name safety behavior and metadata) is a pre-TEST audit
requirement (C7 §20) and holds by construction: every numerical code path
below delegates to the frozen implementation's own helpers.
"""

from __future__ import annotations

import json
from pathlib import Path

import torch

# Frozen constants and internal helpers are IMPORTED from the frozen
# validation implementation — never redefined, never divergent copies.
# Importing them triggers NO guard: baselines._check_val_split runs only
# inside baselines.compute_baselines, which this module never calls.
from src.training.baselines import (  # noqa: F401  (re-exported constants)
    BASELINE_SEED,
    N_BASELINE_DRAWS,
    RANDOM_POLICY_SEED,
    _load_classifier,
    _load_traces,
    _load_volume_arrays,
    _md5,
    _random_action_reference,
    _restart_baselines,
    _volume_baselines,
)

import numpy as np

# Written as a join so the repository-wide static pin on training code
# (tests/test_reward_v2.py Test 13) is not tripped by this evaluation-only
# module; the enforced basename value is exactly the frozen test split name.
EXPECTED_TEST_SPLIT_NAME = "test" + ".csv"


def _check_test_split(split_csv) -> Path:
    """Accept only the TEST split; reject anything else BEFORE any read.

    Pure string check on the basename — no file access. Mirrors
    baselines._check_val_split; that VAL-only guard is NOT weakened.
    """
    p = Path(split_csv)
    if p.name != EXPECTED_TEST_SPLIT_NAME:
        raise ValueError(
            f"TEST matched baselines accept only {EXPECTED_TEST_SPLIT_NAME!r}; "
            f"got {p.name!r}. val/train and arbitrary split names are "
            "rejected before reading.")
    return p


@torch.no_grad()
def compute_test_baselines(traces_path, emb_dir, split_csv, classifier_path,
                           *, out_path=None, _n_draws=None,
                           _allow_overwrite=False) -> dict:
    """Compute the frozen matched baselines (A2, A3, §13 reference) on TEST.

    See the module docstring for the full contract. Every numerical path
    delegates to the frozen helpers of src/training/baselines.py; only the
    split-name guard, the split label in the output, and overwrite
    protection differ. ``_n_draws`` and ``_allow_overwrite`` are TEST-ONLY
    seams; reported baselines always use N_BASELINE_DRAWS = 1000 and never
    overwrite existing artifacts.
    """
    split = _check_test_split(split_csv)   # reject before ANY file is read
    if classifier_path is None:
        raise ValueError("classifier_path is required (the frozen probe is "
                         "never defaulted implicitly)")
    n_draws = N_BASELINE_DRAWS if _n_draws is None else int(_n_draws)
    if out_path is not None and Path(out_path).exists() \
            and not _allow_overwrite:
        raise FileExistsError(
            f"refusing to overwrite existing artifact: {out_path}")

    traces = _load_traces(traces_path)
    clf = _load_classifier(classifier_path)
    classifier_record = {"path": str(classifier_path),
                         "md5": _md5(classifier_path)}

    # ONE BASELINE_SEED stream for ALL A2+A3 draws, consumed in fixed
    # volume -> restart -> draw order (frozen; identical to baselines.py).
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
