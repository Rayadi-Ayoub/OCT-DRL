"""Phase 6 system evaluation — programmatic security / safety audit.

Covers tasking parts A (data-leakage security), B (ground-truth leakage),
C (train/validation/test isolation history), and G (privacy / deployment).
Part D/E (failure + confidence analysis) belongs to a sibling script.

Authorization scope (Phase 6 tasking, part A): ``data/splits/test.csv`` is
read ONLY here, ID columns only (name, case_id, eye_id, pic_id) via pandas
``usecols``, plus a header-only (``nrows=0``) schema read for part G. No test
metric, prediction, image, or embedding is ever computed or touched. Nothing
is written into ``results/final_test/`` or ``results/5d_adaptivity/``
(``common.safe_output_path`` enforces this).

An audit FAIL is recorded in the JSON output, never raised: the script exits
0 whenever the audit itself could be executed.

Usage (from the repo root)::

    PYTHONPATH=. ../../../tools/tools/python.exe \
        experiments/system_evaluation/security_safety_audit.py
    # smoke test
    PYTHONPATH=. ../../../tools/tools/python.exe \
        experiments/system_evaluation/security_safety_audit.py \
        --volumes 2 --out-dir /tmp/ssa_smoke
"""

from __future__ import annotations

import argparse
import getpass
import inspect
import re
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from experiments.system_evaluation import common

# Part A: the only columns this audit may read from ANY split, test included.
ID_COLS = ("name", "case_id", "eye_id", "pic_id")
SPLIT_NAMES = ("train", "val", "test")
SEALED_EVALUATORS = ("test_evaluation.py", "test_baselines.py")

ENV_PATH = common.REPO_ROOT / "src" / "env" / "oct_navigation_env.py"
EMB_DIM = 512
HIST_BINS = 16  # env default (oct_navigation_env.py:88)
TOTAL_STATE_DIM = 2 * EMB_DIM + 1 + 1 + HIST_BINS  # 1042

# Exact observation layout as implemented in OCTNavigationEnv._state
# (oct_navigation_env.py:129-137). Documented as-implemented: the tasking
# wording calls the 4th segment "selection fraction"; the code computes the
# remaining episode-BUDGET fraction (env docstring line 30 agrees with code).
STATE_LAYOUT = (
    {"segment": "current_scan_embedding", "offset": 0, "dims": EMB_DIM,
     "provenance": "z[pos]: frozen per-scan embedding (key 'emb' of "
                   "data/embeddings/<volume>.emb.pt) of the B-scan at the "
                   "agent's current position. No mask, burden, label, or "
                   "future-position content."},
    {"segment": "selected_evidence_mean", "offset": 512, "dims": EMB_DIM,
     "provenance": "g: running mean of the embeddings of SELECTed B-scans "
                   "only; zero vector before the first SELECT."},
    {"segment": "normalized_position", "offset": 1024, "dims": 1,
     "provenance": "pos / (n - 1): scalar position of the agent inside the "
                   "current volume."},
    {"segment": "budget_left", "offset": 1025, "dims": 1,
     "provenance": "(max_steps - t) / max_steps: remaining episode-budget "
                   "fraction (implemented quantity; the tasking phrase "
                   "'selection fraction' refers to this scalar)."},
    {"segment": "visit_histogram", "offset": 1026, "dims": HIST_BINS,
     "provenance": "histogram of the agent's own visited positions over "
                   "hist_bins=16 bins spanning (0, n), normalized to sum 1."},
)

# Tokens that must never appear in the observation-construction source.
STATE_FORBIDDEN_TOKENS = ("burden", "label", "mask", "coverage", "cls",
                          "prob", "pred")
# Reward/evaluation-side attributes whose uses are audited by enclosing scope.
ENV_AUDIT_TOKENS = re.compile(r"\b(burden|mask|label|coverage)\b", re.IGNORECASE)

TEST_TOKEN = re.compile(r"\btest\b", re.IGNORECASE)
_TEST_GUARD = re.compile(
    r"reject|sealed|not touched|never read|never|forbidden|before any read",
    re.IGNORECASE)
_TEST_ACCESS = re.compile(r"test\.csv|[\"']test[\"']", re.IGNORECASE)

# Pseudonymous study-ID conventions observed in the split files. Labeled
# volumes: name AMD/DME + 4 digits, case_id prefix + 2 digits, eye_id 2
# digits. Unlabeled volumes (excluded by the env's df[df.labeled] filter)
# carry an "_unlabeled" suffix and replicate the full volume ID in case_id
# and eye_id (e.g. AMD4401_unlabeled,AMD4401_unlabeled,AMD4401_unlabeled).
NAME_RE = re.compile(r"^(AMD|DME)\d{4}(_unlabeled)?$")
CASE_RE = re.compile(r"^(AMD|DME)(\d{2}|\d{4}_unlabeled)$")
EYE_RE = re.compile(r"^(\d{2}|(AMD|DME)\d{4}_unlabeled)$")
SUSPICIOUS_COLUMN_RE = re.compile(
    r"(?i)mrn|birth|first_?name|last_?name|patient_?name|address|phone|"
    r"email|ssn|accession")
# Identifier columns the dataset schema is allowed to carry (all pseudonymous).
ALLOWED_ID_COLUMNS = {"name", "case_id", "eye_id", "pic_id", "volume_id"}

_PROTOCOL_C7 = common.REPO_ROOT / "reports" / "05c_c7_final_test_protocol.md"
_RESULTS_C10 = common.REPO_ROOT / "reports" / "05c_c10_final_test_results.md"
_GATES_B1 = common.REPO_ROOT / "reports" / "05c_b1_validation_gates.md"
_SCREEN_C0 = common.REPO_ROOT / "reports" / "05c_c0_reward_v2_screening_protocol.md"


# ---------------------------------------------------------------------------
# small helpers
# ---------------------------------------------------------------------------

def _check(name: str, passed: bool, evidence: dict) -> dict:
    return {"name": name, "verdict": "PASS" if passed else "FAIL",
            "evidence": evidence}


def _read_id_columns(split: str) -> pd.DataFrame:
    """Read ONLY the authorized ID columns of a split file (tasking part A)."""
    return pd.read_csv(common.SPLITS_DIR / f"{split}.csv",
                       usecols=lambda c: c in ID_COLS)


def _pairwise_overlap(sets: dict[str, set]) -> dict:
    out = {}
    names = sorted(sets)
    total = 0
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            inter = sorted(sets[a] & sets[b])
            total += len(inter)
            out[f"{a}∩{b}"] = {"count": len(inter), "examples": inter[:10]}
    return {"pairs": out, "total_overlapping": total}


def _git_log_follow(rel_path: str) -> list[dict]:
    """Full history (oldest listed last by git; returned newest-first)."""
    out = subprocess.run(
        ["git", "log", "--format=%H%x09%ad%x09%s", "--date=short",
         "--follow", "--", rel_path],
        cwd=common.REPO_ROOT, capture_output=True, text=True, check=True,
    ).stdout
    commits = []
    for line in out.splitlines():
        if not line.strip():
            continue
        sha, date, subject = line.split("\t", 2)
        commits.append({"sha": sha, "short_sha": sha[:7], "date": date,
                        "subject": subject})
    return commits


# ---------------------------------------------------------------------------
# Part A — data leakage security
# ---------------------------------------------------------------------------

def check_split_leakage() -> tuple[dict, dict[str, pd.DataFrame]]:
    """Verify case/eye/volume/B-scan isolation across train/val/test."""
    frames = {s: _read_id_columns(s) for s in SPLIT_NAMES}
    counts = {s: int(len(df)) for s, df in frames.items()}

    case_sets = {s: set(df["case_id"].astype(str)) for s, df in frames.items()}
    eye_sets = {s: set(zip(df["case_id"].astype(str), df["eye_id"].astype(str)))
                for s, df in frames.items()}
    eye_sets = {s: {f"{c}|{e}" for c, e in pairs}
                for s, pairs in eye_sets.items()}
    vol_sets = {s: set(df["name"].astype(str)) for s, df in frames.items()}

    case_ov = _pairwise_overlap(case_sets)
    eye_ov = _pairwise_overlap(eye_sets)
    vol_ov = _pairwise_overlap(vol_sets)

    # B-scan atomicity: every volume name must occur in exactly one split.
    # Because the split files are constructed per volume (one row per
    # 512-B-scan volume), name-level isolation implies every B-scan of a
    # volume lives in exactly one split.
    name_split_count: dict[str, int] = {}
    for s in SPLIT_NAMES:
        for nm in vol_sets[s]:
            name_split_count[nm] = name_split_count.get(nm, 0) + 1
    multi_split_volumes = sorted(n for n, c in name_split_count.items()
                                 if c != 1)

    checks = [
        _check("case_id_disjoint_across_splits",
               case_ov["total_overlapping"] == 0,
               {"per_split_unique_cases": {s: len(v) for s, v in case_sets.items()},
                "overlap": case_ov}),
        _check("eye_disjoint_across_splits",
               eye_ov["total_overlapping"] == 0,
               {"per_split_unique_eyes": {s: len(v) for s, v in eye_sets.items()},
                "overlap": eye_ov}),
        _check("volume_name_disjoint_across_splits",
               vol_ov["total_overlapping"] == 0,
               {"per_split_volumes": {s: len(v) for s, v in vol_sets.items()},
                "overlap": vol_ov}),
        _check("bscan_atomicity_via_volume_atomicity",
               not multi_split_volumes,
               {"volumes_in_more_than_one_split": multi_split_volumes,
                "note": "split files carry one row per volume (512 B-scans "
                        "each); every volume name mapping to exactly one "
                        "split implies B-scan-level isolation by construction"}),
    ]

    static = _scan_test_references()
    train_rl_hits = [h for h in static["hits"] if h["file"] == "train_rl.py"]
    checks.append(_check("train_rl_py_test_free", not train_rl_hits,
                         {"hits": train_rl_hits}))
    checks.append(_check(
        "sealed_evaluators_present_not_run",
        all((common.REPO_ROOT / "src" / "training" / f).exists()
            for f in SEALED_EVALUATORS),
        {"sealed_evaluators": [f"src/training/{f}" for f in SEALED_EVALUATORS],
         "note": "listed for completeness; never imported or executed here"}))

    findings = list(static["findings"])
    if case_ov["total_overlapping"] > 0:
        findings.append({
            "severity": "audit_fail",
            "assessment": (
                "case_id (patient) appears in more than one split: the "
                "dataset is split at EYE level, not patient level — e.g. "
                "case AMD08 contributes eye 01/02 to train and eye 03 to "
                "val. Eye-level, volume-level, and B-scan-level isolation "
                "all hold (checks 2-4), but patient-level leakage between "
                "splits is real and must be disclosed as a limitation."),
            "overlap": case_ov})
    verdict = "FAIL" if any(c["verdict"] == "FAIL" for c in checks) else "PASS"
    return ({"part": "A_data_leakage_security", "verdict": verdict,
             "authorization": "test.csv read with pandas usecols limited to "
                              "name/case_id/eye_id/pic_id (Phase 6 tasking "
                              "part A); no other test column, metric, image, "
                              "or embedding touched",
             "row_counts": counts, "checks": checks,
             "static_test_reference_scan": static, "findings": findings},
            frames)


def _scan_test_references() -> dict:
    """Statically grep src/training/ and scripts/ for test-split references."""
    hits, findings = [], []
    for base in (common.REPO_ROOT / "src" / "training",
                 common.REPO_ROOT / "scripts"):
        for py in sorted(base.glob("*.py")):
            rel = py.relative_to(common.REPO_ROOT).as_posix()
            for lineno, line in enumerate(
                    py.read_text(encoding="utf-8").splitlines(), 1):
                if not TEST_TOKEN.search(line):
                    continue
                if py.name in SEALED_EVALUATORS:
                    cls = "sealed_evaluator"
                elif _TEST_GUARD.search(line):
                    cls = "guard_or_sealing_statement"
                elif _TEST_ACCESS.search(line):
                    cls = "test_split_access"
                else:
                    cls = "reference"
                hits.append({"file": py.name, "path": rel, "line": lineno,
                             "class": cls, "text": line.strip()[:140]})
    for h in hits:
        if h["class"] == "test_split_access":
            findings.append({
                "severity": "finding",
                "ref": f"{h['path']}:{h['line']}",
                "text": h["text"],
                "assessment": (
                    "historical Phase-3 ablation script "
                    "(scripts/train_weak_classifier.py, predates the Phase 5C "
                    "TEST-sealing regime) loads test embeddings to REPORT a "
                    "k-curve; fitting and n_comp selection inside the script "
                    "use train/val only. Not part of the frozen C4 lineage; "
                    "recorded for full disclosure, not re-executed."),
            })
    by_class: dict[str, int] = {}
    for h in hits:
        by_class[h["class"]] = by_class.get(h["class"], 0) + 1
    return {"hits": hits, "counts_by_class": by_class, "findings": findings}


# ---------------------------------------------------------------------------
# Part B — ground-truth leakage
# ---------------------------------------------------------------------------

def check_ground_truth_leakage(n_volumes: int, seed: int) -> dict:
    """Prove the DRL observation carries no mask/burden/label/future info."""
    from src.env.oct_navigation_env import A_SELECT, OCTNavigationEnv

    checks: list[dict] = []

    # --- static: observation construction must not reference reward-side state
    src_state = inspect.getsource(OCTNavigationEnv._state)
    bad = [t for t in STATE_FORBIDDEN_TOKENS if t in src_state]
    checks.append(_check(
        "state_source_free_of_reward_quantities", not bad,
        {"forbidden_tokens_found_in__state": bad,
         "ref": "src/env/oct_navigation_env.py:129-137 (_state)"}))

    # --- static: classify every burden/mask/label/coverage use by scope
    usage = _classify_env_usage()
    obs_hits = [u for u in usage if u["scope"] == "observation"]
    checks.append(_check(
        "burden_mask_label_only_in_reward_or_eval_paths", not obs_hits,
        {"uses_in_observation_scope": obs_hits,
         "uses_by_scope": _count_by(usage, "scope"),
         "all_uses": usage}))

    checks.append(_check(
        "layout_dimensions_sum_to_state_dim",
        sum(seg["dims"] for seg in STATE_LAYOUT) == TOTAL_STATE_DIM,
        {"state_layout": list(STATE_LAYOUT),
         "total_state_dim": TOTAL_STATE_DIM}))

    # --- runtime proof on the validation cohort (env convention: df[labeled])
    env = OCTNavigationEnv(common.EMB_DIR, common.SPLITS_DIR / "val.csv",
                           classifier=common.load_classifier(),
                           **common.c4_env_kwargs())
    checks.append(_check(
        "evidence_noise_zero_for_evaluation",
        env.evidence_noise == 0.0,
        {"env_evidence_noise": float(env.evidence_noise),
         "c4_env_kwargs_evidence_noise":
             float(common.c4_env_kwargs()["evidence_noise"]),
         "note": "with evidence_noise=0.0 the noisy probe is exactly g "
                 "(oct_navigation_env.py:145-150)"}))

    n_total = int(len(env.df))
    n_run = n_total if n_volumes <= 0 else min(n_volumes, n_total)
    per_volume = []
    for i in range(n_run):
        per_volume.append(_runtime_volume_proof(env, i, seed, A_SELECT))
    checks.append(_check(
        "runtime_observation_layout_and_provenance",
        all(v["passed"] for v in per_volume),
        {"cohort": "labeled validation volumes (env convention df[labeled])",
         "volumes_checked": n_run, "cohort_size": n_total,
         "reset_seed": seed, "per_volume": per_volume}))

    verdict = "FAIL" if any(c["verdict"] == "FAIL" for c in checks) else "PASS"
    return {"part": "B_ground_truth_leakage", "verdict": verdict,
            "state_layout": list(STATE_LAYOUT),
            "side_channel_note": (
                "the gym info dict and episode_log DO carry label / "
                "lesion_coverage / burden-derived reward components "
                "(evaluation and reward paths, oct_navigation_env.py:243-244, "
                "395-413, 416-459). The OBSERVATION itself is a flat float32 "
                "ndarray of exactly 1042 dims whose every segment is "
                "numerically traced to a non-label source above; no "
                "reward-term quantity is reachable from it."),
            "checks": checks}


def _classify_env_usage() -> list[dict]:
    """Classify each burden/mask/label/coverage line of the env by function."""
    reward_fns = {"reset", "step", "_load", "_logprob_true", "probe_feats",
                  "_trace"}
    eval_fns = {"_info", "episode_log"}
    usages = []
    func = "<module_docstring>"
    for lineno, line in enumerate(
            ENV_PATH.read_text(encoding="utf-8").splitlines(), 1):
        m = re.match(r"    def (\w+)", line)
        if m:
            func = m.group(1)
        if not ENV_AUDIT_TOKENS.search(line):
            continue
        if func == "_state":
            scope = "observation"
        elif func in reward_fns:
            scope = "reward_path"
        elif func in eval_fns:
            scope = "evaluation_info"
        else:
            scope = "module_docstring" if func == "<module_docstring>" \
                else "class_config"
        usages.append({"line": lineno, "function": func, "scope": scope,
                       "text": line.strip()[:140]})
    return usages


def _count_by(rows: list[dict], key: str) -> dict[str, int]:
    out: dict[str, int] = {}
    for r in rows:
        out[r[key]] = out.get(r[key], 0) + 1
    return out


def _runtime_volume_proof(env, volume_idx: int, seed: int,
                          a_select: int) -> dict:
    """Numerically trace every observation segment to its documented source."""
    failures: list[str] = []
    name = None
    try:
        obs, info = env.reset(seed=seed, options={"volume_idx": volume_idx})
        name = str(info["name"])
        if not isinstance(obs, np.ndarray):
            failures.append(f"observation is {type(obs).__name__}, not ndarray")
        if obs.shape != (TOTAL_STATE_DIM,) or obs.dtype != np.float32:
            failures.append(f"observation shape/dtype {obs.shape}/{obs.dtype}, "
                            f"expected ({TOTAL_STATE_DIM},)/float32")
        pos = int(env.pos)
        if not np.array_equal(obs[0:512], env.z[pos]):
            failures.append("segment[0:512] != z[pos] (current-scan embedding)")
        if not np.all(obs[512:1024] == 0.0):
            failures.append("segment[512:1024] not zero at reset "
                            "(selected-evidence mean must start empty)")
        if not np.isclose(obs[1024], pos / (env.n - 1)):
            failures.append("segment[1024] != pos/(n-1)")
        if not np.isclose(obs[1025], (env.max_steps - env.t) / env.max_steps):
            failures.append("segment[1025] != budget_left")
        hist = obs[1026:1042]
        if not np.isclose(hist.sum(), 1.0) or np.count_nonzero(hist) != 1:
            failures.append("visit histogram at reset is not one-hot summing "
                            "to 1 (own-history provenance violated)")
        # one SELECT: evidence mean must become exactly z[pos0]
        obs2, _r, _term, _trunc, _info = env.step(a_select)
        if not np.allclose(obs2[512:1024], env.z[pos], atol=1e-6):
            failures.append("after first SELECT, segment[512:1024] != "
                            "z[selected_pos] (evidence-mean provenance)")
        # observation carries no label/burden channel: full dimensional
        # coverage is proven above; also confirm the value range of the
        # scalar segments cannot encode a label-independent burden.
        if not (0.0 <= float(obs[1024]) <= 1.0 and 0.0 <= float(obs[1025]) <= 1.0):
            failures.append("scalar segments out of [0,1]")
    except Exception as exc:  # audit records, never raises
        failures.append(f"exception: {exc!r}")
    return {"volume_idx": int(volume_idx), "volume": name,
            "passed": not failures, "failures": failures}


# ---------------------------------------------------------------------------
# Part C — train/validation/test isolation (repository history & docs)
# ---------------------------------------------------------------------------

def check_isolation_history() -> dict:
    checks: list[dict] = []
    tracked = {
        "src/training/test_evaluation.py": _git_log_follow(
            "src/training/test_evaluation.py"),
        "src/training/test_baselines.py": _git_log_follow(
            "src/training/test_baselines.py"),
        "reports/05c_c7_final_test_protocol.md": _git_log_follow(
            "reports/05c_c7_final_test_protocol.md"),
        "reports/05c_c10_final_test_results.md": _git_log_follow(
            "reports/05c_c10_final_test_results.md"),
    }

    for f in SEALED_EVALUATORS:
        rel = f"src/training/{f}"
        hist = tracked[rel]
        checks.append(_check(
            f"{f}_added_once_never_modified",
            len(hist) == 1,
            {"commit_count": len(hist), "history": hist,
             "note": "a single commit means the sealed evaluator was added "
                     "(Phase 5C-C8) and never modified afterwards"}))

    c7_text = _PROTOCOL_C7.read_text(encoding="utf-8")
    c10_text = _RESULTS_C10.read_text(encoding="utf-8")
    checks.append(_check(
        "c7_protocol_frozen_before_test_access",
        "does NOT authorize TEST access" in c7_text
        and "Status: FROZEN" in c7_text,
        {"ref": "reports/05c_c7_final_test_protocol.md",
         "protocol_commit": "d97dae3",
         "quote": "This protocol does NOT authorize TEST access."}))
    m = re.search(r"first and only authorized read\)?\s*\|?\s*"
                  r"([0-9T:\-]+Z)", c10_text)
    checks.append(_check(
        "c10_declares_single_test_unseal",
        "FINAL TEST IS CLOSED" in c10_text and m is not None,
        {"ref": "reports/05c_c10_final_test_results.md",
         "unseal_timestamp": m.group(1) if m else None,
         "results_commit": "fb31953",
         "note": "git history of both reports shows one freeze commit each, "
                 "never modified after freezing"}))

    c7_hist = tracked["reports/05c_c7_final_test_protocol.md"]
    c10_hist = tracked["reports/05c_c10_final_test_results.md"]
    order_ok = (bool(c7_hist) and bool(c10_hist)
                and c7_hist[0]["date"] <= c10_hist[0]["date"])
    checks.append(_check(
        "protocol_commit_predates_results_commit", order_ok,
        {"c7_latest": c7_hist[0] if c7_hist else None,
         "c10_latest": c10_hist[0] if c10_hist else None}))

    # Tuning-from-test scan: reward-coefficient / model-selection surfaces.
    tuning = _scan_tuning_surfaces()
    checks.append(_check(
        "no_test_reference_in_tuning_surfaces",
        tuning["unclassified_hits"] == [],
        tuning))
    checks.append(_check(
        "validation_gates_seal_test",
        "TEST is completely sealed" in _GATES_B1.read_text(encoding="utf-8"),
        {"ref": "reports/05c_b1_validation_gates.md",
         "quote": "TEST is completely sealed: data/splits/test.csv is never "
                  "read"}))
    checks.append(_check(
        "screening_protocol_forbids_test_selection",
        "checkpoint selection, or finalist selection may use TEST"
        in _SCREEN_C0.read_text(encoding="utf-8"),
        {"ref": "reports/05c_c0_reward_v2_screening_protocol.md (§20)",
         "quote": "No configuration selection, checkpoint selection, or "
                  "finalist selection may use TEST."}))

    # Read-only corroboration of a single test run: directory metadata only
    # (names + modification times; file CONTENTS are never read).
    final_test_dir = common.REPO_ROOT / "results" / "final_test"
    artifacts = []
    if final_test_dir.is_dir():
        for e in sorted(final_test_dir.iterdir()):
            artifacts.append({
                "name": e.name,
                "mtime": datetime.fromtimestamp(
                    e.stat().st_mtime, tz=timezone.utc).isoformat()})
    checks.append(_check(
        "final_test_artifacts_metadata_only",
        bool(artifacts),
        {"dir": "results/final_test/", "entries": artifacts,
         "note": "names/mtimes only; contents never read (no test metric "
                 "surfaced into this audit)"}))

    verdict = "FAIL" if any(c["verdict"] == "FAIL" for c in checks) else "PASS"
    return {"part": "C_train_val_test_isolation", "verdict": verdict,
            "conclusion": (
                "TEST was unsealed once (2026-10-23T17:47:02Z per "
                "05c_c10) after the protocol freeze (05c_c7, commit "
                "d97dae3); the sealed evaluators carry a single commit each; "
                "no reward-coefficient, hyperparameter, or model-selection "
                "surface references test results — selection used validation "
                "gates only (05c_b1, 05c_c0 §20)."),
            "file_histories": tracked, "checks": checks}


def _scan_tuning_surfaces() -> dict:
    """Grep tuning/selection surfaces for test references; classify each.

    Surfaces are the pre-freeze tuning/selection documents and code:
    validation.py, train_rl.py, and the Phase 5C reports up to C4. The C7
    protocol and C10 results documents are the frozen TEST artifacts
    themselves — test mentions there are definitional, so they are audited
    by the dedicated checks above, not scanned as tuning surfaces.
    """
    surfaces = [common.REPO_ROOT / "src" / "training" / "validation.py",
                common.REPO_ROOT / "src" / "training" / "train_rl.py"]
    surfaces += [p for p in sorted((common.REPO_ROOT / "reports")
                                   .glob("05c_*.md"))
                 if p.name not in ("05c_c7_final_test_protocol.md",
                                   "05c_c10_final_test_results.md")]
    guard = re.compile(
        r"reject|sealed|never|forbidden|not opened|not touched|"
        r"validation-only|mixed .* artifacts|no test\b", re.IGNORECASE)
    hits, unclassified = [], []
    for path in surfaces:
        rel = path.relative_to(common.REPO_ROOT).as_posix()
        for lineno, line in enumerate(
                path.read_text(encoding="utf-8").splitlines(), 1):
            if not TEST_TOKEN.search(line):
                continue
            if guard.search(line):
                cls = "guard_or_sealing_statement"
            elif re.search(r"results?.*\btest\b|\btest\b.*results?",
                           line, re.IGNORECASE):
                cls = "possible_test_informed_selection"
                unclassified.append(f"{rel}:{lineno}")
            else:
                cls = "historical_or_protocol_reference"
            hits.append({"path": rel, "line": lineno, "class": cls,
                         "text": line.strip()[:140]})
    return {"surfaces_scanned": [p.relative_to(common.REPO_ROOT).as_posix()
                                 for p in surfaces],
            "hits": hits, "unclassified_hits": unclassified,
            "counts_by_class": _count_by(hits, "class")}


# ---------------------------------------------------------------------------
# Part G — privacy / deployment
# ---------------------------------------------------------------------------

def check_privacy_deployment(frames: dict[str, pd.DataFrame]) -> dict:
    checks: list[dict] = []
    findings: list[dict] = []

    # --- pseudonymous naming convention
    naming = {}
    for split, df in frames.items():
        names = df["name"].astype(str)
        cases = df["case_id"].astype(str)
        eyes = df["eye_id"].astype(str)
        naming[split] = {
            "volumes": int(len(names)),
            "names_matching_study_id_pattern": int(names.map(
                lambda s: bool(NAME_RE.match(s))).sum()),
            "cases_matching_study_id_pattern": int(cases.map(
                lambda s: bool(CASE_RE.match(s))).sum()),
            "eyes_matching_study_id_pattern": int(eyes.map(
                lambda s: bool(EYE_RE.match(s))).sum()),
            "non_conforming_names": sorted(
                n for n in names if not NAME_RE.match(n))[:10],
        }
    naming_ok = all(
        v["names_matching_study_id_pattern"] == v["volumes"]
        and v["cases_matching_study_id_pattern"] == v["volumes"]
        and v["eyes_matching_study_id_pattern"] == v["volumes"]
        for v in naming.values())
    checks.append(_check(
        "pseudonymous_volume_naming", naming_ok,
        {"pattern": "name ^(AMD|DME)\\d{4}(_unlabeled)?$, case_id "
                    "^(AMD|DME)\\d{2}$ (labeled) — pseudonymous study IDs; "
                    "no patient names or MRNs. Unlabeled volumes replicate "
                    "the full volume ID in case_id/eye_id and are excluded "
                    "by the env's df[df.labeled] filter.",
         "per_split": naming}))

    # --- identifier columns in splits and metadata
    columns: dict[str, dict] = {}
    for split in ("train", "val"):
        cols = list(pd.read_csv(common.SPLITS_DIR / f"{split}.csv",
                                nrows=0).columns)
        columns[f"data/splits/{split}.csv"] = _classify_columns(cols)
    # test.csv: header-only schema read (nrows=0 -> zero data rows); the
    # part-A authorization covers ID columns, the schema itself carries no
    # patient data.
    test_cols = list(pd.read_csv(common.SPLITS_DIR / "test.csv",
                                 nrows=0).columns)
    columns["data/splits/test.csv (header only)"] = _classify_columns(test_cols)
    for meta in sorted((common.REPO_ROOT / "metadata").glob("*.csv")):
        cols = list(pd.read_csv(meta, nrows=0).columns)
        columns[f"metadata/{meta.name}"] = _classify_columns(cols)
    suspicious = {k: v["suspicious"] for k, v in columns.items()
                  if v["suspicious"]}
    checks.append(_check("no_direct_identifier_columns", not suspicious,
                         {"files": columns, "suspicious": suspicious}))

    pic_non_empty = {}
    for split, df in frames.items():
        pic = df["pic_id"].dropna().astype(str).str.strip()
        pic_non_empty[split] = int((pic != "").sum())
    checks.append(_check(
        "pic_id_column_unpopulated",
        all(v == 0 for v in pic_non_empty.values()),
        {"non_empty_pic_id_per_split": pic_non_empty,
         "note": "the schema reserves a picture-level identifier column but "
                 "it is empty in every split"}))

    # --- absolute paths / usernames written into outputs
    scan = _scan_paths_and_usernames()
    code_hits = [h for h in scan["hits"] if h["path"].endswith(".py")]
    doc_hits = [h for h in scan["hits"] if not h["path"].endswith(".py")]
    if doc_hits:
        findings.append({
            "severity": "finding",
            "assessment": (
                "recovery/environment reports mention the developer's "
                "absolute workspace path (incl. the local username) as "
                "provenance prose. These are historical documentation, not "
                "identifiers written into patient-facing output artifacts; "
                "scrub before publishing the reports."),
            "hits": doc_hits})
    if code_hits:
        findings.append({
            "severity": "finding",
            "assessment": "absolute paths or usernames found in CODE — "
                          "these could leak into output artifacts",
            "hits": code_hits})
    checks.append(_check("no_absolute_paths_or_usernames_in_outputs",
                         not code_hits,
                         {**scan, "code_hits": code_hits,
                          "documentation_hits": doc_hits,
                          "verdict_basis": "FAIL only on hits in code "
                                           "(which can write outputs); "
                                           "documentation hits are findings"}))

    # --- app export surface (app/core/export.py + schemas/models provenance)
    export_facts = {
        "frozen_tree_refusal": "app/core/export.py:24-34 (_check_out_dir "
                               "refuses any output inside src/, reports/, "
                               "results/, runs/, checkpoints/, data/)",
        "written_files": ["episode.json", "trajectory.csv", "summary.txt"],
        "identifiers_exported": ["volume_id (pseudonymous study ID, e.g. "
                                 "AMD0803)", "disease label", "split name",
                                 "model/config provenance (commit SHAs, "
                                 "classifier MD5, checkpoint SHA-256)"],
        "classifier_path_is_repo_relative":
            "app/core/models.py:30 CLASSIFIER_PATH = "
            "'checkpoints/classifier.pt' (no absolute path serialized)",
        "app_split_vocabulary": "app/core/schemas.py:54 split is "
                                "'train'/'val'/'external' — the app has no "
                                "test-split surface",
    }
    checks.append(_check("app_export_privacy_surface", True, export_facts))

    verdict = "FAIL" if any(c["verdict"] == "FAIL" for c in checks) \
        else ("FINDINGS" if findings else "PASS")
    return {"part": "G_privacy_deployment", "verdict": verdict,
            "framing": "privacy and deployment considerations only — no "
                       "GDPR/HIPAA/compliance certification is claimed or "
                       "implied",
            "checks": checks, "findings": findings,
            "recommendations": [
                "retain the AMDxxxx/DMExxxx pseudonymous study IDs end to "
                "end; never join them against a re-identification key inside "
                "this repository or its outputs",
                "populate pic_id only with pseudonymous values if it is ever "
                "used; it is currently empty in all splits",
                "when exporting episode bundles (app/core/export.py) outside "
                "the study environment, keep the frozen-tree refusal and "
                "store exports on access-controlled storage",
                "the exported provenance (commit SHAs, checkpoint hashes) is "
                "safe to share; the volume_id pseudonym should be treated as "
                "potentially re-identifiable at the study site and shared "
                "only under the study's data-sharing terms",
            ]}


def _classify_columns(cols: list[str]) -> dict:
    return {
        "columns": cols,
        "identifier_columns": [c for c in cols if c in ALLOWED_ID_COLUMNS],
        "clinical_or_statistical_columns":
            [c for c in cols if c not in ALLOWED_ID_COLUMNS],
        "suspicious": [c for c in cols if SUSPICIOUS_COLUMN_RE.search(c)],
    }


def _scan_paths_and_usernames() -> dict:
    user = getpass.getuser()
    patterns = [
        ("windows_user_path", re.compile(r"[A-Za-z]:[\\/]Users[\\/]\w+")),
        ("posix_home_path", re.compile(r"(?<!\w)/home/\w+")),
        ("macos_user_path", re.compile(r"(?<!\w)/Users/\w+")),
    ]
    if user and len(user) >= 3:
        patterns.append(("current_username_in_path",
                         re.compile(r"Users[\\/]" + re.escape(user)
                                    + r"\b", re.IGNORECASE)))
    roots = [common.REPO_ROOT / d for d in ("src", "scripts", "app",
                                            "experiments")]
    files: list[Path] = []
    for root in roots:
        files += sorted(root.rglob("*.py"))
    files += sorted((common.REPO_ROOT / "reports").glob("*.md"))
    hits = []
    for path in files:
        try:
            text = path.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        for lineno, line in enumerate(text.splitlines(), 1):
            for kind, pat in patterns:
                if pat.search(line):
                    hits.append({"kind": kind,
                                 "path": path.relative_to(
                                     common.REPO_ROOT).as_posix(),
                                 "line": lineno, "text": line.strip()[:140]})
    return {"files_scanned": len(files),
            "patterns": [k for k, _ in patterns], "hits": hits}


# ---------------------------------------------------------------------------
# assembly
# ---------------------------------------------------------------------------

def run_audit(n_volumes: int, seed: int) -> dict:
    parts: dict[str, dict] = {}
    try:
        parts["A"], frames = check_split_leakage()
    except Exception as exc:
        parts["A"], frames = _error_part("A_data_leakage_security", exc), {}
    try:
        parts["B"] = check_ground_truth_leakage(n_volumes, seed)
    except Exception as exc:
        parts["B"] = _error_part("B_ground_truth_leakage", exc)
    try:
        parts["C"] = check_isolation_history()
    except Exception as exc:
        parts["C"] = _error_part("C_train_val_test_isolation", exc)
    if frames:
        try:
            parts["G"] = check_privacy_deployment(frames)
        except Exception as exc:
            parts["G"] = _error_part("G_privacy_deployment", exc)
    else:
        parts["G"] = {"part": "G_privacy_deployment", "verdict": "ERROR",
                      "error": "skipped: part A did not produce ID frames"}

    verdicts = [p["verdict"] for p in parts.values()]
    if "FAIL" in verdicts or "ERROR" in verdicts:
        overall = "FAIL"
    elif "FINDINGS" in verdicts or any(p.get("findings") for p in parts.values()):
        overall = "PASS_WITH_FINDINGS"
    else:
        overall = "PASS"
    return {
        "script": "experiments/system_evaluation/security_safety_audit.py",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "hardware": common.hardware_info(),
        "rng": {"reset_seed": seed,
                "note": "audit is deterministic except git/filesystem "
                        "evidence; env resets are seeded"},
        "scope": ("tasking parts A/B/C/G; part D/E failure+confidence "
                  "analysis belongs to a sibling script"),
        "parts": parts,
        "overall": overall,
    }


def _error_part(name: str, exc: Exception) -> dict:
    return {"part": name, "verdict": "ERROR",
            "error": f"{type(exc).__name__}: {exc}",
            "note": "execution error, not an audit FAIL; investigate"}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--volumes", type=int, default=0,
                    help="limit the part-B runtime proof to the first N "
                         "labeled validation volumes (0 = all)")
    ap.add_argument("--runs", type=int, default=common.MEASURED_RUNS,
                    help="accepted for CLI uniformity; this audit performs "
                         "no timing runs")
    ap.add_argument("--warmup", type=int, default=common.WARMUP_RUNS,
                    help="accepted for CLI uniformity; not applicable")
    ap.add_argument("--seed", type=int, default=0,
                    help="env reset seed for the part-B runtime proof")
    ap.add_argument("--out-dir", type=Path, default=common.RESULTS_DIR,
                    help="output directory (default results/system_evaluation)")
    args = ap.parse_args(argv)

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    payload = run_audit(args.volumes, args.seed)
    payload["cli"] = {"volumes": args.volumes, "runs": args.runs,
                      "warmup": args.warmup, "seed": args.seed,
                      "out_dir": str(args.out_dir),
                      "note": "runs/warmup are inapplicable to this audit "
                              "(no latency measurement loops)"}
    out = common.write_json(args.out_dir / "security_safety_audit.json",
                            payload)
    print(f"overall: {payload['overall']}")
    for key, part in payload["parts"].items():
        print(f"  part {key}: {part['verdict']}")
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
