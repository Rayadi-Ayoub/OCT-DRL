"""Phase 5C-B1 addendum tests: frozen matched baselines.

Covers the implementation of ``reports/05c_b1_addendum_matched_baselines.md``
(FROZEN 2026-10-22) in ``src/training/baselines.py``: A2 selection-matched
Random-K coverage, A3 inspection-matched Random-M diagnosis/coverage, the
§9 random-action revisit reference, frozen seeds, split sealing, classifier
recording, aggregation discipline (draws -> restart -> volume -> cohort),
and the output schema.

Hermetic: every fixture is synthetic — volumes (``.emb.pt``), a ``val.csv``
split, trace JSONL, and classifier checkpoints are written under tmp_path.
No real dataset, no real embeddings, no real split files, no training.

TEST-SPLIT SEALING: this file NEVER references, opens, or reads the
repository's real ``data/splits/test.csv`` (or any other real split file).
The only paths named ``test.csv`` appearing here are synthetic tmp_path
paths (existent or deliberately nonexistent) used to verify that
non-``val.csv`` split names are rejected with ValueError BEFORE any read.

Run from repo root:
    PYTHONPATH=. ../../../tools/tools/python.exe -m pytest tests/test_matched_baselines.py -q
"""

import hashlib
import inspect
import json
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.env.oct_navigation_env import OCTNavigationEnv  # noqa: E402
from src.models.classifier import VolumeClassifier  # noqa: E402
from src.training import baselines  # noqa: E402
from src.training.baselines import compute_baselines  # noqa: E402

EMB_DIM = 512
N_DRAWS = 25  # test-only seam value for the shared fixture run

MOVE_DELTAS = {"-32": -32, "-8": -8, "-1": -1, "+1": 1, "+8": 8, "+32": 32}

TOP_KEYS = {"baseline_seed", "random_policy_seed", "n_draws", "source_traces",
            "split", "classifier", "per_restart", "per_volume", "cohort",
            "random_action_reference"}
RESTART_KEYS = {"volume_idx", "volume_id", "restart_id", "K_vr", "M_vr",
                "random_k_coverage_mean", "inspection_coverage_mean",
                "inspection_matched_probs_mean", "inspection_matched_pred"}
VOLUME_KEYS = {"volume_idx", "volume_id", "true_label",
               "random_k_coverage_mean", "inspection_coverage_mean",
               "inspection_matched_volume_probs",
               "inspection_matched_volume_pred"}
COHORT_KEYS = {"random_k_coverage_bar", "inspection_matched_accuracy",
               "inspection_matched_amd_recall",
               "inspection_matched_dme_recall", "inspection_coverage_mean",
               "n_volumes", "n_coverage_defined"}
RANDOM_REF_KEYS = {"revisit_rate", "n_revisits_total", "n_steps_total",
                   "inspection_ratio_mean"}


# ---------------------------------------------------------------- builders
def _write_volume(emb_dir: Path, name: str, burdens, f0):
    """Synthetic {name}.emb.pt: per-slice burden list + distinct feature-0."""
    burdens = np.asarray(burdens, dtype=np.float32)
    f0 = np.asarray(list(f0), dtype=np.float32)
    assert len(burdens) == len(f0)
    z = np.zeros((len(burdens), EMB_DIM), dtype=np.float32)
    z[:, 0] = f0
    torch.save({"emb": torch.from_numpy(z), "burden": torch.from_numpy(burdens)},
               emb_dir / f"{name}.emb.pt")
    return z, burdens


def _write_classifier(path, bias0: float = 0.0) -> Path:
    """Hand-set VolumeClassifier checkpoint: logit0 = relu(mean_f0) + bias0.

    With non-negative feature-0 embeddings this is logit0 = mean_f0 + bias0,
    logit1 = 0, so p0 = sigmoid(mean of feature 0 over the pooled slices) —
    an invertible pin of the pooled classifier input.
    """
    clf = VolumeClassifier()
    with torch.no_grad():
        l1, l2 = clf.head[0], clf.head[3]
        l1.weight.zero_()
        l1.bias.zero_()
        l1.weight[0, 0] = 1.0
        l2.weight.zero_()
        l2.bias.zero_()
        l2.weight[0, 0] = 1.0
        l2.bias[0] = bias0
    path = Path(path)
    torch.save({"classifier": clf.state_dict()}, path)
    return path


def _write_traces(path: Path, traces):
    path.write_text("\n".join(json.dumps(t) for t in traces) + "\n",
                    encoding="utf-8")
    return path


def _trace(v, name, label, disease, r, k, m, n, reset_seed, start_pos):
    return {"volume_idx": v, "volume_id": name, "true_label": label,
            "disease": disease, "restart_id": r, "reset_seed": reset_seed,
            "start_pos": start_pos % n, "volume_depth": n,
            "n_selected": k, "n_unique_visited": m,
            "selected_indices": list(range(k)), "n_revisits": 0,
            "n_steps": 3, "inspection_ratio": m / n,
            "termination_type": "stop" if k else "truncated"}


def _build_world(root: Path) -> SimpleNamespace:
    """3 volumes, depths 8/12/16; VOLB has B_v == 0; 3 restarts each."""
    emb_dir = root / "emb"
    emb_dir.mkdir()
    specs = [
        ("VOLA", "AMD", 0, [0.4, 0.3, 0.2, 0.1, 0, 0, 0, 0], range(1, 9)),
        ("VOLB", "DME", 1, [0.0] * 12, range(1, 13)),
        ("VOLC", "AMD", 0, [0.25] * 4 + [0.0] * 12, range(1, 17)),
    ]
    arrays, rows = {}, []
    for name, disease, label, burdens, f0 in specs:
        arrays[name] = _write_volume(emb_dir, name, burdens, f0)
        rows.append({"name": name, "disease": disease,
                     "labeled": True, "label": label})
    val_csv = root / "val.csv"
    pd.DataFrame(rows).to_csv(val_csv, index=False)
    km = {0: [(0, 1), (2, 4), (8, 4)],
          1: [(1, 2), (2, 5), (4, 12)],
          2: [(1, 3), (5, 9), (8, 16)]}
    traces = []
    for v, (name, disease, label, burdens, _) in enumerate(specs):
        n = len(burdens)
        for r, (k, m) in enumerate(km[v]):
            traces.append(_trace(v, name, label, disease, r, k, m, n,
                                 reset_seed=1000 + 10 * v + r,
                                 start_pos=v + r))
    traces_path = _write_traces(root / "val_traces_ep0001.jsonl", traces)
    clf = _write_classifier(root / "clf.pt")
    return SimpleNamespace(emb_dir=emb_dir, val_csv=val_csv,
                           traces=traces_path, clf=clf,
                           traces_list=traces, arrays=arrays)


def _build_micro_world(root: Path) -> SimpleNamespace:
    """1 volume (depth 4, burdens [0.1,0.2,0.3,0.4], B_v=1.0), 2 restarts."""
    emb_dir = root / "emb"
    emb_dir.mkdir()
    arrays = {"MICRO": _write_volume(emb_dir, "MICRO",
                                     [0.1, 0.2, 0.3, 0.4], [1, 2, 3, 4])}
    val_csv = root / "val.csv"
    pd.DataFrame([{"name": "MICRO", "disease": "AMD",
                   "labeled": True, "label": 0}]).to_csv(val_csv, index=False)
    traces = [_trace(0, "MICRO", 0, "AMD", 0, 2, 1, 4, 7, 0),
              _trace(0, "MICRO", 0, "AMD", 1, 2, 1, 4, 8, 1)]
    traces_path = _write_traces(root / "val_traces_ep0001.jsonl", traces)
    clf = _write_classifier(root / "clf.pt")
    return SimpleNamespace(emb_dir=emb_dir, val_csv=val_csv,
                           traces=traces_path, clf=clf,
                           traces_list=traces, arrays=arrays)


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    return _build_world(tmp_path_factory.mktemp("world"))


@pytest.fixture(scope="module")
def result(world):
    return compute_baselines(world.traces, world.emb_dir, world.val_csv,
                             world.clf, _n_draws=N_DRAWS)


# ------------------------------------------------------- RNG/test doubles
class _ScriptedRng:
    """choice() pops pre-scripted index sets; integers() returns a +1 move."""

    def __init__(self, choices):
        self._choices = list(choices)

    def choice(self, a, size=None, replace=True, **kw):
        if not self._choices:
            raise AssertionError("scripted choice queue exhausted")
        return self._choices.pop(0)

    def integers(self, *args, **kw):
        return 3  # "+1" movement action for the random-action reference


class _RngSpy:
    """Generator wrapper recording choice()/integers() calls, delegating draws."""

    def __init__(self, seed, real_default_rng):
        self._rng = real_default_rng(seed)
        self.choice_calls = []
        self.integer_calls = []

    def choice(self, a, size=None, replace=True, **kw):
        out = self._rng.choice(a, size=size, replace=replace, **kw)
        self.choice_calls.append(
            (a, size, replace, np.atleast_1d(np.asarray(out))))
        return out

    def integers(self, *args, **kw):
        self.integer_calls.append(args)
        return self._rng.integers(*args, **kw)

    def __getattr__(self, name):
        return getattr(self._rng, name)


def _run_with_rng_spy(world, monkeypatch, n_draws):
    spies = []
    real_default_rng = np.random.default_rng  # captured before patching

    def factory(seed=None, *a, **k):
        s = _RngSpy(seed, real_default_rng)
        spies.append(s)
        return s

    monkeypatch.setattr(np.random, "default_rng", factory)
    res = compute_baselines(world.traces, world.emb_dir, world.val_csv,
                            world.clf, _n_draws=n_draws)
    return res, spies


def _expected_choice_sequence(world, n_draws):
    """(a, size) pairs in frozen volume -> restart -> draw order, A2 then A3."""
    seq = []
    for t in world.traces_list:
        for _ in range(n_draws):
            seq.append((t["volume_depth"], t["n_selected"]))
            seq.append((t["volume_depth"], t["n_unique_visited"]))
    return seq


def _replicate(world, n_draws):
    """Independent re-implementation of the frozen A2/A3 BASELINE_SEED stream.

    Recomputes every draw with np.random.default_rng(BASELINE_SEED) in the
    documented fixed order (volume -> restart -> draw; A2 subset first, then
    A3 subset, unconditionally), plus per-draw coverage and classifier
    probabilities, for exact comparison against the implementation.
    """
    clf = baselines._load_classifier(world.clf)
    rng = np.random.default_rng(baselines.BASELINE_SEED)
    reps = {}
    with torch.no_grad():
        for t in world.traces_list:
            n, k, m = (t["volume_depth"], t["n_selected"],
                       t["n_unique_visited"])
            emb, burden = world.arrays[t["volume_id"]]
            b_total = float(burden.sum())
            covk, covm, probs, means = [], [], [], []
            for _ in range(n_draws):
                sel = rng.choice(n, size=k, replace=False)
                insp = rng.choice(n, size=m, replace=False)
                if b_total > 0:
                    covk.append(min(1.0, float(burden[sel].sum()) / b_total))
                    covm.append(min(1.0, float(burden[insp].sum()) / b_total))
                g = torch.from_numpy(emb[insp].mean(axis=0)).float().unsqueeze(0)
                p = torch.softmax(clf(g), dim=-1).reshape(-1)
                probs.append([float(p[0]), float(p[1])])
                means.append(g)
            reps[(t["volume_idx"], t["restart_id"])] = {
                "covk": float(np.mean(covk)) if covk else None,
                "covm": float(np.mean(covm)) if covm else None,
                "probs": [float(np.mean([p[c] for p in probs]))
                          for c in (0, 1)],
                "draw_probs": probs,
                "means": means,
            }
    return reps


def _spy_run(world):
    """One compute_baselines run with a subclassed env capturing episode logs.

    Cached on the module-scoped world so the four env-semantics pins share a
    single run of the §9 random-action reference.
    """
    if getattr(world, "spy_logs", None) is not None:
        return world.spy_result, world.spy_logs
    logs = []
    base = baselines.OCTNavigationEnv

    class SpyEnv(base):
        def step(self, action):
            s, r, term, trunc, info = super().step(action)
            if term or trunc:
                logs.append(self.episode_log())
            return s, r, term, trunc, info

    baselines.OCTNavigationEnv = SpyEnv
    try:
        res = compute_baselines(world.traces, world.emb_dir, world.val_csv,
                                world.clf, _n_draws=3)
    finally:
        baselines.OCTNavigationEnv = base
    world.spy_result, world.spy_logs = res, logs
    return res, logs


def _build_scripted_world(root: Path) -> SimpleNamespace:
    """3 volumes whose draw-scripted probabilities separate aggregation rules.

    bias0 = -1 -> p0 = sigmoid(mean_f0 - 1). W0/W1 (AMD, label 0): every
    slice gives p0 = 0.9 (pred 0, correct). W2 (DME, label 1): slice 0 gives
    p0 = 0.9, slices 1-3 give p0 = 0.35.
    """
    f0_hi = 1.0 + math.log(0.9 / 0.1)        # p0 = 0.9
    f0_lo = 1.0 + math.log(0.35 / 0.65)      # p0 = 0.35
    emb_dir = root / "emb"
    emb_dir.mkdir()
    arrays = {}
    rows = []
    for name, disease, label, f0 in (
            ("W0", "AMD", 0, [f0_hi] * 4),
            ("W1", "AMD", 0, [f0_hi] * 4),
            ("W2", "DME", 1, [f0_hi, f0_lo, f0_lo, f0_lo])):
        arrays[name] = _write_volume(emb_dir, name, [0.25] * 4, f0)
        rows.append({"name": name, "disease": disease,
                     "labeled": True, "label": label})
    val_csv = root / "val.csv"
    pd.DataFrame(rows).to_csv(val_csv, index=False)
    traces = []
    for v, row in enumerate(rows):
        for r in range(3):
            traces.append(_trace(v, row["name"], row["label"], row["disease"],
                                 r, 1, 1, 4, reset_seed=50 + 10 * v + r,
                                 start_pos=0))
    traces_path = _write_traces(root / "val_traces_ep0001.jsonl", traces)
    clf = _write_classifier(root / "clf.pt", bias0=-1.0)
    return SimpleNamespace(emb_dir=emb_dir, val_csv=val_csv,
                           traces=traces_path, clf=clf,
                           traces_list=traces, arrays=arrays,
                           p_hi=0.9, p_lo=0.35)


def _scripted_choices():
    """A2/A3 draw script for _build_scripted_world (K=1, M=1, 3 draws).

    Fixed volume -> restart -> draw order, A2 subset first then A3 subset:
    W2 restart 0 inspects slice 0 (p0=0.9), restarts 1-2 inspect slice 1
    (p0=0.35). Everything else inspects/selects slice 0.
    """
    choices = []
    for v in range(3):
        for r in range(3):
            a3 = 0 if (v < 2 or r == 0) else 1
            for _ in range(3):
                choices.append(np.array([0]))        # A2 K=1 draw
                choices.append(np.array([a3]))       # A3 M=1 draw
    return choices


# ============================================================ 1. determinism
def test_deterministic_identical_output_dicts(world, result):
    again = compute_baselines(world.traces, world.emb_dir, world.val_csv,
                              world.clf, _n_draws=N_DRAWS)
    assert again == result


# ====================================================== 2/3. K/M matching
def test_k_vr_equals_trace_n_selected(world, result):
    exp = {(t["volume_idx"], t["restart_id"]): t for t in world.traces_list}
    assert len(result["per_restart"]) == len(exp) == 9
    for rec in result["per_restart"]:
        assert rec["K_vr"] == exp[(rec["volume_idx"], rec["restart_id"])][
            "n_selected"]


def test_m_vr_equals_trace_n_unique_visited(world, result):
    exp = {(t["volume_idx"], t["restart_id"]): t for t in world.traces_list}
    for rec in result["per_restart"]:
        assert rec["M_vr"] == exp[(rec["volume_idx"], rec["restart_id"])][
            "n_unique_visited"]
        assert rec["M_vr"] >= 1  # start position is always visited


# ================================ 4/5/10. without-replacement sampling (spy)
def test_sampling_is_without_replacement(world, monkeypatch):
    _, spies = _run_with_rng_spy(world, monkeypatch, n_draws=10)
    baseline_spies = [s for s in spies if s.choice_calls]
    assert len(baseline_spies) == 1  # ONE BASELINE_SEED stream for A2+A3
    calls = baseline_spies[0].choice_calls
    assert len(calls) == 9 * 10 * 2
    for _, size, replace, out in calls:
        assert replace is False
        assert len(set(int(i) for i in out)) == size  # distinct indices


def test_sampled_indices_within_actual_volume_depth(world, monkeypatch):
    _, spies = _run_with_rng_spy(world, monkeypatch, n_draws=10)
    calls = [s for s in spies if s.choice_calls][0].choice_calls
    expected = _expected_choice_sequence(world, 10)
    assert [(a, size) for a, size, _, _ in calls] == expected
    for (a, size, _, out) in calls:
        assert a in (8, 12, 16)  # actual N_v, never a hardcoded depth
        if size:
            assert int(out.min()) >= 0 and int(out.max()) < a


def test_a3_draws_exactly_m_slices_per_draw(world, monkeypatch):
    _, spies = _run_with_rng_spy(world, monkeypatch, n_draws=10)
    calls = [s for s in spies if s.choice_calls][0].choice_calls
    # odd positions are the A3 draws (A2 first within each draw)
    a3_sizes = [size for _, size, _, _ in calls[1::2]]
    expected_m = [t["n_unique_visited"] for t in world.traces_list
                  for _ in range(10)]
    assert a3_sizes == expected_m


# ==================================================== 6. variable depths
def test_variable_depths_supported(world, result):
    depths = {t["volume_idx"]: t["volume_depth"] for t in world.traces_list}
    assert sorted(set(depths.values())) == [8, 12, 16]
    assert len(result["per_volume"]) == 3
    for rec in result["per_restart"]:
        n = depths[rec["volume_idx"]]
        assert 0 <= rec["K_vr"] <= n
        assert 1 <= rec["M_vr"] <= n


# ============================================ 7/8/9. coverage semantics (A2)
def test_k_zero_positive_burden_coverage_exactly_zero(result):
    rec = next(r for r in result["per_restart"]
               if r["volume_idx"] == 0 and r["restart_id"] == 0)
    assert rec["K_vr"] == 0
    assert rec["random_k_coverage_mean"] == 0.0  # empty selection, not None


def test_zero_burden_coverage_undefined_and_excluded(result):
    recs = [r for r in result["per_restart"] if r["volume_idx"] == 1]  # B_v=0
    assert len(recs) == 3
    assert all(r["random_k_coverage_mean"] is None for r in recs)
    assert all(r["inspection_coverage_mean"] is None for r in recs)
    vol = result["per_volume"][1]
    assert vol["random_k_coverage_mean"] is None
    assert vol["inspection_coverage_mean"] is None
    defined = [v["random_k_coverage_mean"] for v in result["per_volume"]
               if v["random_k_coverage_mean"] is not None]
    assert result["cohort"]["n_coverage_defined"] == len(defined) == 2
    assert result["cohort"]["random_k_coverage_bar"] == float(np.mean(defined))


def test_a2_coverage_formula_hand_computed(tmp_path, monkeypatch):
    """min(1, sum(burden[drawn]) / B_v) on scripted draws: {1,3} -> 0.6."""
    world = _build_micro_world(tmp_path)
    choices = []
    for _ in range(3):   # restart 0: sel {1,3} -> 0.2+0.4; insp {0} -> 0.1
        choices += [np.array([1, 3]), np.array([0])]
    for _ in range(3):   # restart 1: sel {2,3} -> 0.3+0.4; insp {0} -> 0.1
        choices += [np.array([2, 3]), np.array([0])]
    monkeypatch.setattr(np.random, "default_rng",
                        lambda *a, **k: _ScriptedRng(choices))
    res = compute_baselines(world.traces, world.emb_dir, world.val_csv,
                            world.clf, _n_draws=3)
    r0, r1 = res["per_restart"]
    assert r0["random_k_coverage_mean"] == pytest.approx(0.2 + 0.4, abs=1e-6)
    assert r1["random_k_coverage_mean"] == pytest.approx(0.3 + 0.4, abs=1e-6)
    assert r0["inspection_coverage_mean"] == pytest.approx(0.1, abs=1e-6)
    assert r1["inspection_coverage_mean"] == pytest.approx(0.1, abs=1e-6)


# ============================ 11/13/14. classifier input + mean aggregation
def test_a3_classifier_receives_mean_of_all_m_embeddings(world, monkeypatch):
    recorded = []
    orig_load = baselines._load_classifier

    class Recorder(torch.nn.Module):
        def __init__(self, clf):
            super().__init__()
            self.clf = clf

        def forward(self, g):
            recorded.append(g.detach().clone())
            return self.clf(g)

    monkeypatch.setattr(baselines, "_load_classifier",
                        lambda p: Recorder(orig_load(p)))
    n_draws = 10
    compute_baselines(world.traces, world.emb_dir, world.val_csv,
                      world.clf, _n_draws=n_draws)
    captured = list(recorded)  # snapshot before _replicate uses the loader
    reps = _replicate(world, n_draws)
    expected = [g for t in world.traces_list
                for g in reps[(t["volume_idx"], t["restart_id"])]["means"]]
    assert len(captured) == len(expected) == 9 * n_draws
    for got, exp in zip(captured, expected):
        assert got.shape == (1, EMB_DIM)
        assert torch.equal(got, exp)  # exact mean over the M sampled rows


def test_restart_probs_are_arithmetic_mean_of_draw_probs(world, result):
    """Golden replication of the frozen stream: coverage + probs per restart."""
    reps = _replicate(world, N_DRAWS)
    saw_divergence_from_majority = False
    for rec in result["per_restart"]:
        rep = reps[(rec["volume_idx"], rec["restart_id"])]
        assert rec["random_k_coverage_mean"] == rep["covk"]
        assert rec["inspection_coverage_mean"] == rep["covm"]
        # arithmetic mean of the per-draw probability vectors
        assert rec["inspection_matched_probs_mean"] == rep["probs"]
        assert rec["inspection_matched_pred"] == int(np.argmax(rep["probs"]))
        # teeth: not a majority vote of argmax labels (mean of one-hots)
        onehot = [[1.0, 0.0] if p[0] >= p[1] else [0.0, 1.0]
                  for p in rep["draw_probs"]]
        mv = [float(np.mean([o[c] for o in onehot])) for c in (0, 1)]
        if rec["inspection_matched_probs_mean"] != mv:
            saw_divergence_from_majority = True
    assert saw_divergence_from_majority


def test_no_majority_vote_aggregation(tmp_path, monkeypatch):
    """Scripted restart preds [0,1,1] but argmax-of-mean = 0 on volume W2."""
    world = _build_scripted_world(tmp_path)
    monkeypatch.setattr(np.random, "default_rng",
                        lambda *a, **k: _ScriptedRng(_scripted_choices()))
    res = compute_baselines(world.traces, world.emb_dir, world.val_csv,
                            world.clf, _n_draws=3)
    recs = [r for r in res["per_restart"] if r["volume_idx"] == 2]
    assert recs[0]["inspection_matched_probs_mean"] == \
        pytest.approx([world.p_hi, 1 - world.p_hi], abs=1e-5)
    for r in recs[1:]:
        assert r["inspection_matched_probs_mean"] == \
            pytest.approx([world.p_lo, 1 - world.p_lo], abs=1e-5)
    assert [r["inspection_matched_pred"] for r in recs] == [0, 1, 1]
    vol = res["per_volume"][2]
    mean_p0 = (world.p_hi + 2 * world.p_lo) / 3  # 0.5333 > 0.5
    assert vol["inspection_matched_volume_probs"] == \
        pytest.approx([mean_p0, 1 - mean_p0], abs=1e-5)
    # argmax of the MEAN vector: 0 — majority vote of restart argmaxes: 1
    assert vol["inspection_matched_volume_pred"] == 0


# ====================================== 15/16. volume-level aggregation unit
def test_restart_probs_aggregate_to_single_volume_vector(result):
    for v in result["per_volume"]:
        recs = [r for r in result["per_restart"]
                if r["volume_idx"] == v["volume_idx"]]
        expected = [float(np.mean([r["inspection_matched_probs_mean"][c]
                                   for r in recs])) for c in (0, 1)]
        assert v["inspection_matched_volume_probs"] == expected
        assert sum(expected) == pytest.approx(1.0)  # ONE probability vector
        assert v["inspection_matched_volume_pred"] == int(np.argmax(expected))


def test_one_volume_prediction_per_volume(world, result):
    assert len(result["per_volume"]) == 3
    assert len(result["per_restart"]) == 9
    assert result["cohort"]["n_volumes"] == 3
    for v in result["per_volume"]:
        assert v["inspection_matched_volume_pred"] in (0, 1)


# ================================ 17. two coverages are separate quantities
def test_inspection_and_selected_coverage_are_distinct(result):
    rec = next(r for r in result["per_restart"]
               if r["volume_idx"] == 0 and r["restart_id"] == 2)
    assert rec["K_vr"] == 8 and rec["M_vr"] == 4
    assert rec["random_k_coverage_mean"] == 1.0  # K == N_v selects all burden
    assert 0.0 < rec["inspection_coverage_mean"] < 1.0
    assert rec["inspection_coverage_mean"] != rec["random_k_coverage_mean"]
    # distinct schema names on every record
    for r in result["per_restart"]:
        assert "random_k_coverage_mean" in r
        assert "inspection_coverage_mean" in r


# ========================= 18/19. volume = statistical unit, denominators
def test_cohort_counts_are_volume_counts_not_restart_or_draw_counts(result):
    c = result["cohort"]
    assert c["n_volumes"] == 3
    assert len(result["per_volume"]) == 3
    assert len(result["per_restart"]) == 9 != c["n_volumes"]
    assert c["n_coverage_defined"] == 2 <= c["n_volumes"]


def test_cohort_diagnostic_denominators_volume_based(world, result):
    """Fixture preds: VOLA/VOLC -> 0 (correct), VOLB (DME) -> 0 (incorrect)."""
    c = result["cohort"]
    assert c["inspection_matched_accuracy"] == pytest.approx(2 / 3)     # /3
    assert c["inspection_matched_amd_recall"] == pytest.approx(1.0)     # /2
    assert c["inspection_matched_dme_recall"] == pytest.approx(0.0)     # /1


def test_volume_level_aggregation_rules_out_restart_pooling(tmp_path,
                                                            monkeypatch):
    """W2 volume pred (0) is correct-for-nobody under restart pooling.

    Restart-level pooling would score W2 as 2/3 correct (cohort 8/9);
    majority-vote aggregation would make W2 correct (cohort 3/3). The
    frozen volume-level rule gives exactly 2/3.
    """
    world = _build_scripted_world(tmp_path)
    monkeypatch.setattr(np.random, "default_rng",
                        lambda *a, **k: _ScriptedRng(_scripted_choices()))
    res = compute_baselines(world.traces, world.emb_dir, world.val_csv,
                            world.clf, _n_draws=3)
    c = res["cohort"]
    assert c["n_volumes"] == 3
    assert c["inspection_matched_accuracy"] == pytest.approx(2 / 3, abs=1e-6)
    assert c["inspection_matched_accuracy"] != pytest.approx(8 / 9)
    assert c["inspection_matched_accuracy"] != pytest.approx(1.0)
    assert c["inspection_matched_amd_recall"] == pytest.approx(1.0)   # /2
    assert c["inspection_matched_dme_recall"] == pytest.approx(0.0)   # /1


def test_unavailable_prediction_counts_incorrect_a1():
    """A1: a volume with no available prediction gets None and is incorrect."""
    restarts = [{"volume_id": "VX", "random_k_coverage_mean": None,
                 "inspection_coverage_mean": None,
                 "inspection_matched_probs_mean": None} for _ in range(3)]
    v = baselines._volume_baselines(0, restarts, 1)
    assert v["inspection_matched_volume_probs"] is None
    assert v["inspection_matched_volume_pred"] is None
    # the cohort _correct rule: None pred -> False, never dropped
    src = inspect.getsource(baselines.compute_baselines)
    assert "pred is not None and" in src


# ============================================ 20-22. split sealing (val.csv)
@pytest.mark.parametrize("name", ["train.csv", "test.csv", "validation.csv",
                                  "foo.csv", "val2.csv", "VAL.csv"])
def test_non_val_split_names_rejected_before_read(world, tmp_path, name):
    # deliberately NONEXISTENT paths: a ValueError (not FileNotFoundError)
    # proves rejection happens before any file read is attempted
    bogus = tmp_path / "no_such_dir" / name
    with pytest.raises(ValueError):
        compute_baselines(world.traces, world.emb_dir, bogus, world.clf,
                          _n_draws=3)


def test_existing_train_csv_rejected(world, tmp_path):
    real = tmp_path / "train.csv"
    pd.DataFrame([{"name": "VOLA", "disease": "AMD", "labeled": True,
                   "label": 0}]).to_csv(real, index=False)
    with pytest.raises(ValueError):
        compute_baselines(world.traces, world.emb_dir, real, world.clf,
                          _n_draws=3)


def test_accepted_val_split_is_actually_read(world, tmp_path):
    # name passes the check but the file does not exist -> FileNotFoundError,
    # proving the accepted path really is opened (and rejection was pre-read)
    with pytest.raises(FileNotFoundError):
        compute_baselines(world.traces, world.emb_dir,
                          tmp_path / "missing" / "val.csv", world.clf,
                          _n_draws=3)


# ============================================ 23/24. classifier recording
def test_classifier_path_and_md5_recorded_and_computed(tmp_path):
    world = _build_micro_world(tmp_path)
    alt = _write_classifier(tmp_path / "clf_alt.pt", bias0=0.5)
    r1 = compute_baselines(world.traces, world.emb_dir, world.val_csv,
                           world.clf, _n_draws=3)
    r2 = compute_baselines(world.traces, world.emb_dir, world.val_csv,
                           alt, _n_draws=3)
    assert r1["classifier"]["path"] == str(world.clf)
    assert r1["classifier"]["md5"] == \
        hashlib.md5(world.clf.read_bytes()).hexdigest()
    assert r2["classifier"]["path"] == str(alt)
    assert r2["classifier"]["md5"] == hashlib.md5(alt.read_bytes()).hexdigest()
    # computed from file contents, never a hard-coded constant
    assert r1["classifier"]["md5"] != r2["classifier"]["md5"]


def test_classifier_path_required(tmp_path):
    world = _build_micro_world(tmp_path)
    with pytest.raises(ValueError):
        compute_baselines(world.traces, world.emb_dir, world.val_csv,
                          None, _n_draws=3)


# ============================================ 25/26. frozen seed constants
def test_frozen_seed_constants_pinned(result):
    assert baselines.BASELINE_SEED == 42
    assert baselines.RANDOM_POLICY_SEED == 43
    assert baselines.N_BASELINE_DRAWS == 1000
    assert result["baseline_seed"] == 42
    assert result["random_policy_seed"] == 43


def test_random_action_reference_deterministic_across_runs(world, result):
    again = compute_baselines(world.traces, world.emb_dir, world.val_csv,
                              world.clf, _n_draws=N_DRAWS)
    assert again["random_action_reference"] == \
        result["random_action_reference"]


# ============================================ 27. independent RNG streams
def test_n_draws_change_does_not_affect_random_action_reference(world,
                                                                result):
    res7 = compute_baselines(world.traces, world.emb_dir, world.val_csv,
                             world.clf, _n_draws=7)
    assert res7["n_draws"] == 7 and result["n_draws"] == N_DRAWS
    assert res7["random_action_reference"] == \
        result["random_action_reference"]
    # teeth: the A2/A3 stream consumption really did change
    assert res7["per_restart"][0]["inspection_matched_probs_mean"] != \
        result["per_restart"][0]["inspection_matched_probs_mean"]


# ============================================ 28. complete 8-action set
def test_random_policy_samples_complete_8_action_set(world, monkeypatch):
    _, spies = _run_with_rng_spy(world, monkeypatch, n_draws=3)
    policy_spies = [s for s in spies if s.integer_calls]
    assert policy_spies, "random-action reference must draw actions"
    for s in policy_spies:
        assert all(args == (0, baselines.N_ACTIONS)
                   for args in s.integer_calls)
    assert baselines.N_ACTIONS == 8  # {-32,-8,-1,+1,+8,+32,SELECT,STOP}
    src = inspect.getsource(baselines._random_action_reference)
    assert "rng.integers(0, N_ACTIONS)" in src


# ============================ 29-32. env semantics in the random reference
def test_random_reference_invalid_stop_does_not_terminate(world):
    _, logs = _spy_run(world)
    invalid = [(log, i) for log in logs
               for i, s in enumerate(log["steps"])
               if s.get("note") == "invalid_stop_empty_selection"]
    assert invalid, "fixture must exercise invalid STOPs"
    continued = 0
    for log, i in invalid:
        assert log["steps"][i]["components"]["r_invalid"] < 0.0  # penalty
        if i == len(log["steps"]) - 1:
            # an episode may only end here because the budget ran out
            assert log["termination_type"] == "truncated"
        else:
            continued += 1  # episode continued after the invalid STOP
    assert continued > 0


def test_random_reference_duplicate_select_semantics_unchanged(world):
    _, logs = _spy_run(world)
    dups = [s for log in logs for s in log["steps"]
            if s.get("note") == "duplicate_select"]
    assert dups, "fixture must exercise duplicate SELECTs"
    for s in dups:
        assert s["components"]["r_revisit"] < 0.0
        assert s["components"]["r_lesion"] == 0.0
        assert s["components"]["r_clinical"] == 0.0
    for log in logs:
        sel = log["selected_indices"]
        assert len(sel) == len(set(sel))  # never re-enters the selection


def test_random_reference_boundary_clip_and_revisit_accounting(world):
    _, logs = _spy_run(world)
    total_clips = 0
    for log in logs:
        pos = log["starting_position"]
        n = log["n_slices"]
        visited = {pos}
        expected_revisits = 0
        clips = 0
        for name in log["action_names"]:
            if name not in MOVE_DELTAS:
                continue
            target = pos + MOVE_DELTAS[name]
            new = min(max(target, 0), n - 1)
            if new == pos and (target < 0 or target > n - 1):
                clips += 1  # boundary-clipped non-move: NOT a revisit
            else:
                if new in visited:
                    expected_revisits += 1
                pos = new
                visited.add(new)
        # n_revisits counts only genuine navigation revisits
        assert log["n_revisits"] == expected_revisits
        total_clips += clips
    assert total_clips > 0, "fixture must exercise boundary clips"


def test_random_reference_truncation_and_stop_semantics(world):
    _, logs = _spy_run(world)
    assert len(logs) == len(world.traces_list) == 9
    kinds = set()
    for log in logs:
        kinds.add(log["termination_type"])
        if log["termination_type"] == "truncated":
            assert log["n_steps"] == baselines.RANDOM_REFERENCE_MAX_STEPS
        else:
            assert log["termination_type"] == "stop"
            assert log["n_selected"] >= 1  # only a VALID STOP terminates
    assert "truncated" in kinds


# ============================================ 33. pooled revisit denominator
def test_revisit_rate_is_pooled_over_restarts(world):
    res, logs = _spy_run(world)
    ref = res["random_action_reference"]
    exp_revisits = sum(log["n_revisits"] for log in logs)
    exp_steps = sum(log["n_steps"] for log in logs)
    assert ref["n_revisits_total"] == exp_revisits
    assert ref["n_steps_total"] == exp_steps
    # pooled totals, NOT the mean of per-restart rates
    assert ref["revisit_rate"] == exp_revisits / exp_steps
    per_episode = [log["n_revisits"] / log["n_steps"] for log in logs]
    assert ref["revisit_rate"] != pytest.approx(float(np.mean(per_episode)))
    assert ref["inspection_ratio_mean"] == pytest.approx(
        float(np.mean([log["inspection_ratio"] for log in logs])))


# ================================= 34. rejected two-stage M->K identity
def test_two_stage_mk_sampler_collapses_to_uniform_k_subset():
    """Regression pin for the rejected A3 two-stage design.

    P(S=s) = C(N-K,M-K) / [C(N,M)*C(M,K)] = 1/C(N,K): sampling K from a
    uniformly sampled M-set is marginally a uniform K-subset, i.e. exactly
    A2's sampler. Verified exactly (integer identity) and by Monte Carlo on
    selected-set coverage distributions.
    """
    n, m, k = 12, 7, 3
    # exact combinatorial identity (integer arithmetic, no tolerance)
    assert math.comb(n - k, m - k) * math.comb(n, k) == \
        math.comb(n, m) * math.comb(m, k)

    burden = np.linspace(0.02, 0.2, n)
    b_total = burden.sum()
    draws = 40000
    rng_two = np.random.default_rng(20261022)
    rng_direct = np.random.default_rng(20261022)
    incl_two = np.zeros(n)
    incl_dir = np.zeros(n)
    cov_two = np.empty(draws)
    cov_dir = np.empty(draws)
    for d in range(draws):
        insp = rng_two.choice(n, size=m, replace=False)      # stage 1: M-set
        sel = insp[rng_two.choice(m, size=k, replace=False)]  # stage 2: K of M
        direct = rng_direct.choice(n, size=k, replace=False)  # A2 sampler
        incl_two[sel] += 1
        incl_dir[direct] += 1
        cov_two[d] = min(1.0, burden[sel].sum() / b_total)
        cov_dir[d] = min(1.0, burden[direct].sum() / b_total)
    # per-slice inclusion probabilities match (both are k/n = 0.25)
    assert np.max(np.abs(incl_two / draws - incl_dir / draws)) < 0.02
    assert incl_two.sum() == pytest.approx(k * draws)
    # selected-set coverage distributions match
    assert cov_two.mean() == pytest.approx(cov_dir.mean(), abs=0.005)
    assert cov_two.std() == pytest.approx(cov_dir.std(), abs=0.005)
    qs = np.linspace(0.05, 0.95, 19)
    assert np.max(np.abs(np.quantile(cov_two, qs)
                         - np.quantile(cov_dir, qs))) < 0.02


# ============================================ 35. output schema conformance
def test_output_schema_exact_and_constants_echoed(world, tmp_path):
    out = tmp_path / "baselines.json"
    res = compute_baselines(world.traces, world.emb_dir, world.val_csv,
                            world.clf, _n_draws=5, out_path=out)
    assert set(res) == TOP_KEYS
    assert res["baseline_seed"] == 42
    assert res["random_policy_seed"] == 43
    assert res["n_draws"] == 5  # echoes the draws actually used
    assert res["source_traces"] == world.traces.name
    assert res["split"] == "val.csv"
    assert set(res["classifier"]) == {"path", "md5"}
    for rec in res["per_restart"]:
        assert set(rec) == RESTART_KEYS
    for v in res["per_volume"]:
        assert set(v) == VOLUME_KEYS
    assert set(res["cohort"]) == COHORT_KEYS
    assert set(res["random_action_reference"]) == RANDOM_REF_KEYS
    # out_path JSON round-trips exactly (None -> null -> None)
    assert json.loads(out.read_text(encoding="utf-8")) == res


def test_default_n_draws_is_frozen_1000(tmp_path):
    world = _build_micro_world(tmp_path)
    res = compute_baselines(world.traces, world.emb_dir, world.val_csv,
                            world.clf)  # no _n_draws: frozen default applies
    assert res["n_draws"] == 1000 == baselines.N_BASELINE_DRAWS


# ============================ cohort aggregation ordering restart->volume
def test_cohort_aggregation_restart_to_volume_to_cohort(result):
    for v in result["per_volume"]:
        recs = [r for r in result["per_restart"]
                if r["volume_idx"] == v["volume_idx"]]
        ck = [r["random_k_coverage_mean"] for r in recs
              if r["random_k_coverage_mean"] is not None]
        assert v["random_k_coverage_mean"] == \
            (float(np.mean(ck)) if ck else None)
        cm = [r["inspection_coverage_mean"] for r in recs
              if r["inspection_coverage_mean"] is not None]
        assert v["inspection_coverage_mean"] == \
            (float(np.mean(cm)) if cm else None)
    defined_k = [v["random_k_coverage_mean"] for v in result["per_volume"]
                 if v["random_k_coverage_mean"] is not None]
    assert result["cohort"]["random_k_coverage_bar"] == \
        float(np.mean(defined_k))
    defined_m = [v["inspection_coverage_mean"] for v in result["per_volume"]
                 if v["inspection_coverage_mean"] is not None]
    assert result["cohort"]["inspection_coverage_mean"] == \
        float(np.mean(defined_m))


def test_volume_pred_is_argmax_of_volume_probs(result):
    for v in result["per_volume"]:
        probs = v["inspection_matched_volume_probs"]
        if probs is None:
            assert v["inspection_matched_volume_pred"] is None
        else:
            assert v["inspection_matched_volume_pred"] == int(np.argmax(probs))


# ============================================ 12. no M->K two-stage in A3
def test_a3_source_has_no_two_stage_mk_sampling():
    """Source-level pin: A3 draws M from the full volume, never K from M."""
    src = inspect.getsource(baselines._restart_baselines)
    assert src.count("rng.choice(") == 2  # exactly one A2 draw + one A3 draw
    assert "rng.choice(n, size=k, replace=False)" in src
    assert "rng.choice(n, size=m, replace=False)" in src
    # no nested second without-replacement draw of size K from the M-set
    for forbidden in ("choice(m", "choice(sel", "choice(insp", "choice(k"):
        assert forbidden not in src
