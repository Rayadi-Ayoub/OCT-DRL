"""Phase 5C-C7 tests: dedicated TEST matched-baseline path.

Covers ``src/training/test_baselines.py`` against the binding requirements of
``reports/05c_c7_final_test_protocol.md`` (FROZEN 2026-10-23, §§11-13,
18-24): the ``test.csv``-only split guard with pre-read rejection, exact
reproduction of the frozen A2/A3 mathematics of
``reports/05c_b1_addendum_matched_baselines.md`` (constants 42/43/1000),
the §13 random-action reference, classifier MD5 recording, overwrite
protection, and — C7 §20 pre-TEST audit — numerical equivalence with
``src.training.baselines.compute_baselines`` on equivalent synthetic inputs.

Hermetic: every fixture is synthetic — volumes (``.emb.pt``), split CSVs,
trace JSONL, and classifier checkpoints are written under tmp_path.
No real dataset, no real embeddings, no real split files, no training.

TEST-SPLIT SEALING: this file NEVER references, opens, hashes, or lists the
repository's real ``data/splits/test.csv`` (or any other real split file).
The only paths named ``test.csv`` appearing here are synthetic tmp_path
paths (existent or deliberately nonexistent) used to exercise the guard of
the TEST path and the intact VAL-only guard of ``src/training/baselines.py``.

Run from repo root:
    PYTHONPATH=. ../../../tools/tools/python.exe -m pytest tests/test_test_baselines.py -q
"""

import hashlib
import inspect
import json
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
from src.training import test_baselines as tb  # noqa: E402
from src.training.baselines import compute_baselines  # noqa: E402
from src.training.test_baselines import compute_test_baselines  # noqa: E402

EMB_DIM = 512
N_DRAWS = 25  # test-only seam value for the shared fixture run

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


def _split_rows(specs):
    return [{"name": name, "disease": disease, "labeled": True,
             "label": label} for name, disease, label, _, _ in specs]


_SPECS = [
    ("VOLA", "AMD", 0, [0.4, 0.3, 0.2, 0.1, 0, 0, 0, 0], range(1, 9)),
    ("VOLB", "DME", 1, [0.0] * 12, range(1, 13)),
    ("VOLC", "AMD", 0, [0.25] * 4 + [0.0] * 12, range(1, 17)),
]
_KM = {0: [(0, 1), (2, 4), (8, 4)],
       1: [(1, 2), (2, 5), (4, 12)],
       2: [(1, 3), (5, 9), (8, 16)]}


def _build_world(root: Path, split_names=("test.csv",)) -> SimpleNamespace:
    """3 volumes, depths 8/12/16; VOLB has B_v == 0; 3 restarts each.

    Writes every requested split CSV with IDENTICAL synthetic content so the
    same world can drive both the VAL and the TEST baseline implementations
    (C7 §20 numerical-equivalence audit).
    """
    emb_dir = root / "emb"
    emb_dir.mkdir()
    arrays = {}
    for name, disease, label, burdens, f0 in _SPECS:
        arrays[name] = _write_volume(emb_dir, name, burdens, f0)
    splits = {}
    for sname in split_names:
        p = root / sname
        pd.DataFrame(_split_rows(_SPECS)).to_csv(p, index=False)
        splits[sname] = p
    traces = []
    for v, (name, disease, label, burdens, _) in enumerate(_SPECS):
        n = len(burdens)
        for r, (k, m) in enumerate(_KM[v]):
            traces.append(_trace(v, name, label, disease, r, k, m, n,
                                 reset_seed=1000 + 10 * v + r,
                                 start_pos=v + r))
    traces_path = _write_traces(root / "traces_ep0001.jsonl", traces)
    clf = _write_classifier(root / "clf.pt")
    return SimpleNamespace(emb_dir=emb_dir, test_csv=splits.get("test.csv"),
                           val_csv=splits.get("val.csv"), splits=splits,
                           traces=traces_path, clf=clf,
                           traces_list=traces, arrays=arrays)


def _build_micro_world(root: Path) -> SimpleNamespace:
    """1 volume (depth 4, burdens [0.1,0.2,0.3,0.4], B_v=1.0), 2 restarts."""
    emb_dir = root / "emb"
    emb_dir.mkdir()
    arrays = {"MICRO": _write_volume(emb_dir, "MICRO",
                                     [0.1, 0.2, 0.3, 0.4], [1, 2, 3, 4])}
    test_csv = root / "test.csv"
    pd.DataFrame([{"name": "MICRO", "disease": "AMD",
                   "labeled": True, "label": 0}]).to_csv(test_csv, index=False)
    traces = [_trace(0, "MICRO", 0, "AMD", 0, 2, 1, 4, 7, 0),
              _trace(0, "MICRO", 0, "AMD", 1, 2, 1, 4, 8, 1)]
    traces_path = _write_traces(root / "traces_ep0001.jsonl", traces)
    clf = _write_classifier(root / "clf.pt")
    return SimpleNamespace(emb_dir=emb_dir, test_csv=test_csv,
                           traces=traces_path, clf=clf,
                           traces_list=traces, arrays=arrays)


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    return _build_world(tmp_path_factory.mktemp("world"))


@pytest.fixture(scope="module")
def result(world):
    return compute_test_baselines(world.traces, world.emb_dir, world.test_csv,
                                  world.clf, _n_draws=N_DRAWS)


@pytest.fixture(scope="module")
def equiv(tmp_path_factory):
    """Equivalent synthetic cohorts under val.csv and test.csv (C7 §20)."""
    w = _build_world(tmp_path_factory.mktemp("equiv"),
                     split_names=("val.csv", "test.csv"))
    val_res = compute_baselines(w.traces, w.emb_dir, w.val_csv, w.clf,
                                _n_draws=N_DRAWS)
    test_res = compute_test_baselines(w.traces, w.emb_dir, w.test_csv, w.clf,
                                      _n_draws=N_DRAWS)
    return SimpleNamespace(world=w, val=val_res, test=test_res)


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
    """Generator wrapper recording choice()/integers() calls and the seed."""

    def __init__(self, seed, real_default_rng):
        self.seed = seed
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
    res = compute_test_baselines(world.traces, world.emb_dir, world.test_csv,
                                 world.clf, _n_draws=n_draws)
    return res, spies


def _replicate(world, n_draws):
    """Independent re-implementation of the frozen A2/A3 BASELINE_SEED stream.

    Recomputes every draw with np.random.default_rng(BASELINE_SEED) in the
    documented fixed order (volume -> restart -> draw; A2 subset first, then
    A3 subset, unconditionally), plus per-draw coverage, classifier
    probabilities, and pooled classifier inputs, for exact comparison
    against the TEST implementation.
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


def _replay_random_reference(world):
    """Independent §13 replay: seed-43 uniform-action rollout on the schedule."""
    env = OCTNavigationEnv(world.emb_dir, world.test_csv, classifier=None,
                           max_steps=baselines.RANDOM_REFERENCE_MAX_STEPS)
    rng = np.random.default_rng(baselines.RANDOM_POLICY_SEED)
    n_revisits_total, n_steps_total, ratios = 0, 0, []
    for t in sorted(world.traces_list,
                    key=lambda t: (t["volume_idx"], t["restart_id"])):
        env.reset(seed=int(t["reset_seed"]),
                  options={"volume_idx": int(t["volume_idx"]),
                           "start_pos": int(t["start_pos"])})
        while True:
            _, _, terminated, truncated, _ = env.step(int(rng.integers(0, 8)))
            if terminated or truncated:
                break
        n_revisits_total += int(env.n_revisits)
        n_steps_total += int(env.t)
        ratios.append(len(env.unique_visited) / env.n)
    return {"revisit_rate": n_revisits_total / n_steps_total,
            "n_revisits_total": n_revisits_total,
            "n_steps_total": n_steps_total,
            "inspection_ratio_mean": float(np.mean(ratios))}


# ============================================ 1. split guard accepts test.csv
def test_accepts_exact_test_basename(tmp_path):
    # An accepted name is actually READ: empty trace file (no volumes, no emb
    # loads) + a nonexistent synthetic test.csv -> FileNotFoundError from the
    # split read proves the basename passed the guard and reached the read.
    traces = _write_traces(tmp_path / "traces.jsonl", [])
    clf = _write_classifier(tmp_path / "clf.pt")
    missing = tmp_path / "no_such_dir" / "test.csv"
    with pytest.raises(FileNotFoundError) as exc:
        compute_test_baselines(traces, tmp_path / "emb", missing, clf,
                               _n_draws=3)
    assert "test.csv" in str(exc.value)


# ========================== 2/3/4. pre-read rejection of non-test basenames
@pytest.mark.parametrize("name", ["val.csv", "train.csv", "foo.csv"])
def test_rejects_non_test_before_read(tmp_path, name):
    # BOTH the split path and the traces path are nonexistent: a ValueError
    # (not FileNotFoundError) proves rejection happens BEFORE any file read.
    bogus_split = tmp_path / "no_such_dir" / name
    bogus_traces = tmp_path / "no_such_dir" / "traces.jsonl"
    with pytest.raises(ValueError) as exc:
        compute_test_baselines(bogus_traces, tmp_path / "emb", bogus_split,
                               tmp_path / "clf.pt", _n_draws=3)
    assert exc.type is ValueError


def test_rejects_val_before_read(tmp_path):
    bogus_split = tmp_path / "missing" / "val.csv"
    with pytest.raises(ValueError) as exc:
        compute_test_baselines(tmp_path / "missing" / "traces.jsonl",
                               tmp_path / "emb", bogus_split,
                               tmp_path / "clf.pt", _n_draws=3)
    assert exc.type is ValueError
    assert "test.csv" in str(exc.value)


def test_rejects_train_before_read(tmp_path):
    bogus_split = tmp_path / "missing" / "train.csv"
    with pytest.raises(ValueError) as exc:
        compute_test_baselines(tmp_path / "missing" / "traces.jsonl",
                               tmp_path / "emb", bogus_split,
                               tmp_path / "clf.pt", _n_draws=3)
    assert exc.type is ValueError


def test_rejects_arbitrary_before_read(tmp_path):
    for name in ("foo.csv", "validation.csv", "test2.csv", "TEST.csv",
                 "test.CSV"):
        bogus_split = tmp_path / "missing" / name
        with pytest.raises(ValueError) as exc:
            compute_test_baselines(tmp_path / "missing" / "traces.jsonl",
                                   tmp_path / "emb", bogus_split,
                                   tmp_path / "clf.pt", _n_draws=3)
        assert exc.type is ValueError


def test_existing_val_csv_rejected(tmp_path, world):
    # even an EXISTING synthetic val.csv is rejected by the TEST path
    with pytest.raises(ValueError):
        compute_test_baselines(world.traces, world.emb_dir,
                               tmp_path / "val.csv", world.clf, _n_draws=3)


# ============================================ 5. frozen constants (identity)
def test_constants_42_43_1000(result):
    # imported, never redefined: IDENTITY with the baselines module objects
    assert tb.BASELINE_SEED is baselines.BASELINE_SEED
    assert tb.RANDOM_POLICY_SEED is baselines.RANDOM_POLICY_SEED
    assert tb.N_BASELINE_DRAWS is baselines.N_BASELINE_DRAWS
    assert tb.BASELINE_SEED == 42
    assert tb.RANDOM_POLICY_SEED == 43
    assert tb.N_BASELINE_DRAWS == 1000
    assert result["baseline_seed"] == 42
    assert result["random_policy_seed"] == 43
    # frozen default when the _n_draws seam is not used
    src = inspect.getsource(tb.compute_test_baselines)
    assert "N_BASELINE_DRAWS if _n_draws is None" in src


# ==================================================== 6-11. A2 semantics
def test_A2_K_matches_trace_n_selected(world, result):
    exp = {(t["volume_idx"], t["restart_id"]): t for t in world.traces_list}
    assert len(result["per_restart"]) == len(exp) == 9
    for rec in result["per_restart"]:
        assert rec["K_vr"] == exp[(rec["volume_idx"], rec["restart_id"])][
            "n_selected"]


def test_A2_uniform_without_replacement(world, monkeypatch):
    _, spies = _run_with_rng_spy(world, monkeypatch, n_draws=10)
    baseline_spies = [s for s in spies if s.choice_calls]
    assert len(baseline_spies) == 1  # ONE BASELINE_SEED stream for A2+A3
    assert baseline_spies[0].seed == baselines.BASELINE_SEED == 42
    calls = baseline_spies[0].choice_calls
    assert len(calls) == 9 * 10 * 2
    a2_calls = calls[0::2]  # A2 subset drawn first within each draw
    expected_k = [t["n_selected"] for t in world.traces_list
                  for _ in range(10)]
    expected_n = [t["volume_depth"] for t in world.traces_list
                  for _ in range(10)]
    assert [size for _, size, _, _ in a2_calls] == expected_k
    assert [a for a, _, _, _ in a2_calls] == expected_n  # uniform over N_v
    for a, size, replace, out in a2_calls:
        assert replace is False
        assert len(set(int(i) for i in out)) == size  # distinct indices
        if size:
            assert int(out.min()) >= 0 and int(out.max()) < a


def test_A2_K0_Bpositive_is_zero(result):
    rec = next(r for r in result["per_restart"]
               if r["volume_idx"] == 0 and r["restart_id"] == 0)
    assert rec["K_vr"] == 0
    assert rec["random_k_coverage_mean"] is not None
    assert rec["random_k_coverage_mean"] == 0.0  # exactly 0.0, never None


def test_A2_B0_is_none(result):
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


def test_A2_coverage_clamped_to_one(tmp_path, monkeypatch):
    """burdens [0.5, -0.1, 0.5] (B_v=0.9); scripted draw {0,2} sums to 1.0.

    Raw ratio 1.0/0.9 = 1.111... > 1 — the recorded coverage must be the
    min(1, .) clamp, exactly 1.0.
    """
    emb_dir = tmp_path / "emb"
    emb_dir.mkdir()
    _write_volume(emb_dir, "CLAMP", [0.5, -0.1, 0.5], [1, 2, 3])
    test_csv = tmp_path / "test.csv"
    pd.DataFrame([{"name": "CLAMP", "disease": "AMD",
                   "labeled": True, "label": 0}]).to_csv(test_csv, index=False)
    traces = [_trace(0, "CLAMP", 0, "AMD", 0, 2, 1, 3, 5, 0)]
    traces_path = _write_traces(tmp_path / "traces.jsonl", traces)
    clf = _write_classifier(tmp_path / "clf.pt")
    choices = []
    for _ in range(3):   # A2 sel {0,2} -> 1.0/0.9 > 1; A3 insp {0}
        choices += [np.array([0, 2]), np.array([0])]
    monkeypatch.setattr(np.random, "default_rng",
                        lambda *a, **k: _ScriptedRng(choices))
    res = compute_test_baselines(traces_path, emb_dir, test_csv, clf,
                                 _n_draws=3)
    rec = res["per_restart"][0]
    assert (0.5 + 0.5) / 0.9 > 1.0  # unclamped ratio really exceeds one
    assert rec["random_k_coverage_mean"] == 1.0


def test_A2_restart_to_volume_to_cohort_aggregation(result):
    for v in result["per_volume"]:
        recs = [r for r in result["per_restart"]
                if r["volume_idx"] == v["volume_idx"]]
        ck = [r["random_k_coverage_mean"] for r in recs
              if r["random_k_coverage_mean"] is not None]
        assert v["random_k_coverage_mean"] == \
            (float(np.mean(ck)) if ck else None)
    defined = [v["random_k_coverage_mean"] for v in result["per_volume"]
               if v["random_k_coverage_mean"] is not None]
    assert result["cohort"]["random_k_coverage_bar"] == \
        float(np.mean(defined))
    assert result["cohort"]["n_coverage_defined"] == len(defined)


# ==================================================== 12-17. A3 semantics
def test_A3_M_matches_n_unique_visited(world, result):
    exp = {(t["volume_idx"], t["restart_id"]): t for t in world.traces_list}
    for rec in result["per_restart"]:
        assert rec["M_vr"] == exp[(rec["volume_idx"], rec["restart_id"])][
            "n_unique_visited"]
        assert rec["M_vr"] >= 1  # start position is always visited


def test_A3_samples_M_distinct_indices(world, monkeypatch):
    _, spies = _run_with_rng_spy(world, monkeypatch, n_draws=10)
    calls = [s for s in spies if s.choice_calls][0].choice_calls
    a3_calls = calls[1::2]  # A3 subset drawn second within each draw
    expected_m = [t["n_unique_visited"] for t in world.traces_list
                  for _ in range(10)]
    assert [size for _, size, _, _ in a3_calls] == expected_m
    for a, size, replace, out in a3_calls:
        assert replace is False
        assert len(set(int(i) for i in out)) == size  # M distinct indices
        assert a in (8, 12, 16)  # sampled from the FULL volume, not from a K-set
        assert int(out.min()) >= 0 and int(out.max()) < a


def test_A3_pools_all_M_embeddings(world, monkeypatch):
    recorded = []
    orig_load = tb._load_classifier

    class Recorder(torch.nn.Module):
        def __init__(self, clf):
            super().__init__()
            self.clf = clf

        def forward(self, g):
            recorded.append(g.detach().clone())
            return self.clf(g)

    monkeypatch.setattr(tb, "_load_classifier",
                        lambda p: Recorder(orig_load(p)))
    n_draws = 10
    compute_test_baselines(world.traces, world.emb_dir, world.test_csv,
                           world.clf, _n_draws=n_draws)
    captured = list(recorded)  # snapshot before _replicate uses the loader
    reps = _replicate(world, n_draws)
    expected = [g for t in world.traces_list
                for g in reps[(t["volume_idx"], t["restart_id"])]["means"]]
    assert len(captured) == len(expected) == 9 * n_draws
    for got, exp in zip(captured, expected):
        assert got.shape == (1, EMB_DIM)
        assert torch.equal(got, exp)  # exact mean over the M sampled rows


def test_A3_probability_mean_not_majority_vote(world, result):
    """Golden replication of the frozen stream; teeth vs majority vote."""
    reps = _replicate(world, N_DRAWS)
    saw_divergence_from_majority = False
    for rec in result["per_restart"]:
        rep = reps[(rec["volume_idx"], rec["restart_id"])]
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


def test_A3_restart_to_volume_probability_aggregation(result):
    assert len(result["per_volume"]) == 3
    assert len(result["per_restart"]) == 9
    for v in result["per_volume"]:
        recs = [r for r in result["per_restart"]
                if r["volume_idx"] == v["volume_idx"]]
        expected = [float(np.mean([r["inspection_matched_probs_mean"][c]
                                   for r in recs])) for c in (0, 1)]
        assert v["inspection_matched_volume_probs"] == expected
        assert sum(expected) == pytest.approx(1.0)  # ONE probability vector
        # ONE argmax per volume over the mean vector
        assert v["inspection_matched_volume_pred"] == int(np.argmax(expected))


def test_A3_full_volume_denominator(world, result):
    """Fixture preds: VOLA/VOLC -> 0 (correct), VOLB (DME) -> 0 (incorrect).

    FULL denominators: /n_volumes, /n_AMD, /n_DME; an unavailable or wrong
    prediction counts incorrect and is never dropped (A1).
    """
    c = result["cohort"]
    assert c["n_volumes"] == 3
    assert c["inspection_matched_accuracy"] == pytest.approx(2 / 3)     # /3
    assert c["inspection_matched_amd_recall"] == pytest.approx(1.0)     # /2
    assert c["inspection_matched_dme_recall"] == pytest.approx(0.0)     # /1
    # teeth: restart-pooling would give a different number (8/9 or 6/9)
    assert c["inspection_matched_accuracy"] != pytest.approx(8 / 9)
    # A1 rule present in the TEST path source: None pred -> incorrect
    src = inspect.getsource(tb.compute_test_baselines)
    assert "pred is not None and" in src


# ================================= 18. the two coverages stay distinct
def test_inspection_coverage_distinct_from_selected_coverage(result):
    rec = next(r for r in result["per_restart"]
               if r["volume_idx"] == 0 and r["restart_id"] == 2)
    assert rec["K_vr"] == 8 and rec["M_vr"] == 4
    assert rec["random_k_coverage_mean"] == 1.0  # K == N_v selects all burden
    assert 0.0 < rec["inspection_coverage_mean"] < 1.0
    assert rec["inspection_coverage_mean"] != rec["random_k_coverage_mean"]
    # distinct schema names on every record, at every level
    for r in result["per_restart"]:
        assert "random_k_coverage_mean" in r
        assert "inspection_coverage_mean" in r
    assert "inspection_coverage_mean" in result["cohort"]
    assert "random_k_coverage_bar" in result["cohort"]


# ================================ 19. no two-stage M->K sampler (structural)
def test_no_M_to_K_sampler():
    """Source pin: the A3 path draws M from the full volume, never K from M."""
    src = inspect.getsource(baselines._restart_baselines)  # used by tb verbatim
    assert src.count("rng.choice(") == 2  # exactly one A2 draw + one A3 draw
    assert "rng.choice(n, size=k, replace=False)" in src
    assert "rng.choice(n, size=m, replace=False)" in src
    # no nested second without-replacement draw of size K from the M-set
    for forbidden in ("choice(m", "choice(sel", "choice(insp", "choice(k"):
        assert forbidden not in src
    # the TEST module defines NO sampler of its own: it delegates entirely
    tbsrc = inspect.getsource(tb)
    assert "def _restart_baselines" not in tbsrc
    assert tbsrc.count("rng.choice(") == 0


# ============================================ 20/21. RNG discipline
def test_baseline_rng_repeatability(world, result):
    again = compute_test_baselines(world.traces, world.emb_dir, world.test_csv,
                                   world.clf, _n_draws=N_DRAWS)
    assert again == result


def test_random_action_rng_independent(world, result):
    res7 = compute_test_baselines(world.traces, world.emb_dir, world.test_csv,
                                  world.clf, _n_draws=7)
    assert res7["n_draws"] == 7 and result["n_draws"] == N_DRAWS
    assert res7["random_action_reference"] == \
        result["random_action_reference"]
    # teeth: the A2/A3 stream consumption really did change
    assert res7["per_restart"][0]["inspection_matched_probs_mean"] != \
        result["per_restart"][0]["inspection_matched_probs_mean"]


# ============================================ 22-24. §13 random reference
def test_random_action_all_8_actions(world, monkeypatch):
    _, spies = _run_with_rng_spy(world, monkeypatch, n_draws=3)
    policy_spies = [s for s in spies if s.integer_calls]
    assert policy_spies, "random-action reference must draw actions"
    for s in policy_spies:
        # rng.integers(0, 8): uniform over the complete action set {0..7}
        assert all(args == (0, baselines.N_ACTIONS)
                   for args in s.integer_calls)
    assert baselines.N_ACTIONS == 8  # {-32,-8,-1,+1,+8,+32,SELECT,STOP}
    src = inspect.getsource(baselines._random_action_reference)
    assert "rng.integers(0, N_ACTIONS)" in src


def test_random_action_deterministic_seed43(world, result):
    ref = result["random_action_reference"]
    assert result["random_policy_seed"] == 43
    # exact, independent replay of the frozen seed-43 schedule
    replay = _replay_random_reference(world)
    assert ref["n_revisits_total"] == replay["n_revisits_total"]
    assert ref["n_steps_total"] == replay["n_steps_total"]
    assert ref["revisit_rate"] == pytest.approx(replay["revisit_rate"])
    assert ref["inspection_ratio_mean"] == \
        pytest.approx(replay["inspection_ratio_mean"])
    assert ref["n_steps_total"] > 0
    # pooled restart-level denominator, not a mean of per-restart rates
    assert ref["revisit_rate"] == \
        ref["n_revisits_total"] / ref["n_steps_total"]


def test_random_action_reference_separate_from_A2_A3(world, result,
                                                     monkeypatch):
    ref = result["random_action_reference"]
    assert set(ref) == RANDOM_REF_KEYS
    assert not (set(ref) & RESTART_KEYS)  # separate output, separate quantity
    assert result["random_policy_seed"] != result["baseline_seed"]
    # separate RNG STREAMS: distinct generator objects with distinct seeds
    _, spies = _run_with_rng_spy(world, monkeypatch, n_draws=3)
    choice_spies = [s for s in spies if s.choice_calls]
    int_spies = [s for s in spies if s.integer_calls]
    assert len(choice_spies) == 1 and len(int_spies) == 1
    assert choice_spies[0] is not int_spies[0]
    assert choice_spies[0].seed == 42
    assert int_spies[0].seed == 43


# ============================================ 25. classifier recording
def test_classifier_md5_recorded(tmp_path):
    world = _build_micro_world(tmp_path)
    alt = _write_classifier(tmp_path / "clf_alt.pt", bias0=0.5)
    r1 = compute_test_baselines(world.traces, world.emb_dir, world.test_csv,
                                world.clf, _n_draws=3)
    r2 = compute_test_baselines(world.traces, world.emb_dir, world.test_csv,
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
        compute_test_baselines(world.traces, world.emb_dir, world.test_csv,
                               None, _n_draws=3)


# ================================= 26. split metadata + output schema
def test_output_split_metadata_is_test_csv(world, tmp_path):
    out = tmp_path / "test_baselines.json"
    res = compute_test_baselines(world.traces, world.emb_dir, world.test_csv,
                                 world.clf, _n_draws=5, out_path=out)
    assert set(res) == TOP_KEYS
    assert res["split"] == "test.csv"
    assert res["source_traces"] == world.traces.name
    assert res["baseline_seed"] == 42
    assert res["random_policy_seed"] == 43
    assert res["n_draws"] == 5  # echoes the draws actually used
    assert set(res["classifier"]) == {"path", "md5"}
    for rec in res["per_restart"]:
        assert set(rec) == RESTART_KEYS
    for v in res["per_volume"]:
        assert set(v) == VOLUME_KEYS
    assert set(res["cohort"]) == COHORT_KEYS
    assert set(res["random_action_reference"]) == RANDOM_REF_KEYS
    # out_path JSON round-trips exactly (None -> null -> None)
    on_disk = json.loads(out.read_text(encoding="utf-8"))
    assert on_disk == res
    assert on_disk["split"] == "test.csv"


def test_out_path_overwrite_protection(tmp_path):
    world = _build_micro_world(tmp_path)
    out = tmp_path / "baselines.json"
    compute_test_baselines(world.traces, world.emb_dir, world.test_csv,
                           world.clf, _n_draws=3, out_path=out)
    with pytest.raises(FileExistsError):
        compute_test_baselines(world.traces, world.emb_dir, world.test_csv,
                               world.clf, _n_draws=3, out_path=out)
    # explicit test-only override re-enables writing
    res = compute_test_baselines(world.traces, world.emb_dir, world.test_csv,
                                 world.clf, _n_draws=3, out_path=out,
                                 _allow_overwrite=True)
    assert json.loads(out.read_text(encoding="utf-8")) == res


# ================================= 27. no checkpoint selection (structural)
def test_no_checkpoint_selection(world):
    sig = inspect.signature(compute_test_baselines)
    # one explicitly supplied classifier per call; never defaulted, never a list
    assert sig.parameters["classifier_path"].default is inspect.Parameter.empty
    src = inspect.getsource(tb)
    assert "glob(" not in src and "rglob(" not in src
    assert "checkpoints/" not in src and "checkpoints\\" not in src
    # the only torch.load in the module is the frozen helper import
    assert "def _load_classifier" not in src
    # None is rejected: the frozen probe is never selected implicitly
    with pytest.raises(ValueError):
        compute_test_baselines(world.traces, world.emb_dir, world.test_csv,
                               None, _n_draws=3)


# ==================== 28/29. numerical equivalence vs validation (C7 §20)
def test_numerical_equivalence_A2_vs_validation(equiv):
    val_res, test_res = equiv.val, equiv.test
    assert len(val_res["per_restart"]) == len(test_res["per_restart"]) == 9
    for rv, rt in zip(val_res["per_restart"], test_res["per_restart"]):
        assert (rv["volume_idx"], rv["restart_id"]) == \
            (rt["volume_idx"], rt["restart_id"])
        assert rv["K_vr"] == rt["K_vr"]
        # deterministic identical stream -> EXACT equality, no tolerance
        assert rv["random_k_coverage_mean"] == rt["random_k_coverage_mean"]
    for vv, tv in zip(val_res["per_volume"], test_res["per_volume"]):
        assert vv["random_k_coverage_mean"] == tv["random_k_coverage_mean"]
    assert val_res["cohort"]["random_k_coverage_bar"] == \
        test_res["cohort"]["random_k_coverage_bar"]
    assert val_res["cohort"]["n_coverage_defined"] == \
        test_res["cohort"]["n_coverage_defined"]


def test_numerical_equivalence_A3_vs_validation(equiv):
    val_res, test_res = equiv.val, equiv.test
    for rv, rt in zip(val_res["per_restart"], test_res["per_restart"]):
        assert rv["M_vr"] == rt["M_vr"]
        assert rv["inspection_coverage_mean"] == rt["inspection_coverage_mean"]
        assert rv["inspection_matched_probs_mean"] == \
            rt["inspection_matched_probs_mean"]
        assert rv["inspection_matched_pred"] == rt["inspection_matched_pred"]
    for vv, tv in zip(val_res["per_volume"], test_res["per_volume"]):
        assert vv["inspection_coverage_mean"] == tv["inspection_coverage_mean"]
        assert vv["inspection_matched_volume_probs"] == \
            tv["inspection_matched_volume_probs"]
        assert vv["inspection_matched_volume_pred"] == \
            tv["inspection_matched_volume_pred"]
    for key in ("inspection_matched_accuracy", "inspection_matched_amd_recall",
                "inspection_matched_dme_recall", "inspection_coverage_mean",
                "n_volumes"):
        assert val_res["cohort"][key] == test_res["cohort"][key]
    # the §13/§9 random-action reference is schedule-identical too
    assert val_res["random_action_reference"] == \
        test_res["random_action_reference"]
    # apart from the split-name safety label, the FULL outputs are identical
    assert val_res["split"] == "val.csv"
    assert test_res["split"] == "test.csv"
    assert {k: v for k, v in val_res.items() if k != "split"} == \
        {k: v for k, v in test_res.items() if k != "split"}


# ==================== 30. the frozen VAL guard is NOT weakened
def test_validation_baselines_file_unchanged(tmp_path):
    world = _build_world(tmp_path)  # synthetic test.csv under tmp_path only
    # existent synthetic test.csv: still ValueError from the intact VAL guard
    with pytest.raises(ValueError) as exc:
        compute_baselines(world.traces, world.emb_dir, world.test_csv,
                          world.clf, _n_draws=3)
    assert exc.type is ValueError
    # nonexistent synthetic test.csv: ValueError (not FileNotFoundError)
    # proves the VAL guard still rejects BEFORE any read
    with pytest.raises(ValueError) as exc2:
        compute_baselines(tmp_path / "missing" / "traces.jsonl",
                          world.emb_dir, tmp_path / "missing" / "test.csv",
                          world.clf, _n_draws=3)
    assert exc2.type is ValueError
    # guard source intact: val.csv only
    src = inspect.getsource(baselines._check_val_split)
    assert 'EXPECTED_SPLIT_NAME' in src
    assert baselines.EXPECTED_SPLIT_NAME == "val.csv"
