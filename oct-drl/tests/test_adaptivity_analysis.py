"""Phase 5D-A1 tests: controlled identical-start adaptivity analysis.

Covers ``src/evaluation/adaptivity_analysis.py`` against the FROZEN protocol
``reports/05d_a0_adaptivity_protocol.md`` (protocol commit 0bbc550): the
exact-"val.csv" split guard, the six-step pre-read verification order, the
frozen controlled-start schedule (fractions 0.25/0.50/0.75, reset seeds
4501/4502/4503), exact action-sequence equality and the C(18,2)=153 / pooled
459 pair logic, the A1 <= 0.50 inclusive threshold, first-SELECT extraction
and completeness, the lowest-index argmax tie rule, volume-as-statistical-
unit Spearman with the seed-45 1000-draw permutation null and the strict
observed > p95 rule, burden percentile ranks with average ties, unique-K
matched seed-46 1000-draw random baseline, restart -> volume -> cohort
aggregation, the strict B > 0.10 threshold, the per-model and method-level
2-of-3 labels, and output/TEST-closure safety.

Hermetic: every fixture is synthetic. Trace dicts and burden arrays are
fabricated in memory for the pure analysis seam (``analyze_model_traces``
and helpers); env-touching tests use synthetic volumes (``.emb.pt``), a
synthetic split named ``val.csv`` (and deliberately rejected synthetic
``test.csv`` names), a hand-saved classifier checkpoint, and a scripted
Q-network checkpoint written under tmp_path, exercised through the
documented test-only seams (``_model_spec_override``,
``_expected_classifier_md5``, ``_n_permutations``, ``_n_random_draws``).

TEST-SPLIT SEALING: this file NEVER references, opens, hashes, or lists the
repository's real ``data/splits/test.csv``, the real ``data/splits/val.csv``,
any real runs/ checkpoint, or ``results/final_test/``. The only paths named
``test.csv``/``val.csv`` appearing here are synthetic tmp_path fixtures.

Run from repo root:
    PYTHONPATH=. ../../../tools/tools/python.exe -m pytest tests/test_adaptivity_analysis.py -q
"""

import dataclasses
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

from src.evaluation import adaptivity_analysis as aa  # noqa: E402
from src.models.classifier import VolumeClassifier    # noqa: E402
from src.models.dqn import QNet                       # noqa: E402

EMB_DIM = 512
STATE_DIM = 512 + 512 + 1 + 1 + 16    # 1042: z | g | pos | budget | hist
BUDGET_IDX = 512 + 512 + 1            # budget_left position inside the state
A_SELECT, A_STOP = 6, 7
MAX_STEPS = 64                        # frozen C4_ENV_KWARGS max_steps


# ---------------------------------------------------------------------------
# Synthetic trace / cohort factories (pure analysis seam)
# ---------------------------------------------------------------------------
def make_trace(volume_index, restart_id, actions, selected, depth=8,
               volume_id=None):
    """One synthetic controlled-restart trace dict (fabricated, no env)."""
    return {
        "volume_index": int(volume_index),
        "volume_id": str(volume_id if volume_id is not None
                         else f"V{volume_index}"),
        "restart_id": int(restart_id),
        "actual_depth": int(depth),
        "action_sequence": [int(a) for a in actions],
        "selected_indices": [int(i) for i in selected],
    }


def peaked_burden(depth, peak, high=5.0):
    """Strictly increasing base burden with one dominant peak at ``peak``."""
    b = 0.01 * (np.arange(int(depth)) + 1.0)
    b[int(peak)] = float(high)
    return b


def make_cohort(n_volumes, depth, seq_fn, sel_fn, burden_fn):
    """Synthetic cohort: n_volumes x 3 controlled restarts + burden arrays.

    seq_fn(v, r) -> action sequence; sel_fn(v, r) -> selected indices;
    burden_fn(v) -> 1-D burden array of length ``depth``.
    """
    traces = []
    for v in range(int(n_volumes)):
        for r in range(len(aa.START_FRACTIONS)):
            traces.append(make_trace(v, r, seq_fn(v, r), sel_fn(v, r), depth))
    burdens = [np.asarray(burden_fn(v), dtype=float)
               for v in range(int(n_volumes))]
    return traces, burdens


# ---------------------------------------------------------------------------
# Synthetic env-touching world (split files, classifier, scripted checkpoint)
# ---------------------------------------------------------------------------
def _write_volume(emb_dir: Path, name: str, depth: int):
    """Synthetic {name}.emb.pt: per-slice positive burden + features."""
    z = np.zeros((depth, EMB_DIM), dtype=np.float32)
    z[:, 0] = 0.1
    burden = (np.arange(depth, dtype=np.float32) + 1.0) * 0.05
    torch.save({"emb": torch.from_numpy(z),
                "burden": torch.from_numpy(burden)},
               emb_dir / f"{name}.emb.pt")


def _write_classifier(path: Path) -> Path:
    """Default (synthetic) VolumeClassifier checkpoint."""
    torch.save({"classifier": VolumeClassifier().state_dict()}, path)
    return path


def _scripted_q(actions, default: int = A_STOP) -> QNet:
    """QNet whose greedy argmax plays ``actions`` on steps 0..len-1.

    Same triangular-bump-on-budget trick as tests/test_test_evaluation.py:
    the state's budget_left = (max_steps - t)/max_steps is a strictly
    decreasing step counter; scripted step t gets a ReLU bump peaked exactly
    at budget(t) driving its action logit up; off-peak all scripted logits
    are -1 and ``default`` sits at 0, so any unscripted step plays default.
    """
    delta = 0.005               # < half the minimum budget gap (1/64)
    net = QNet(STATE_DIM)
    with torch.no_grad():
        for layer in (net.net[0], net.net[2], net.net[4]):
            layer.weight.zero_()
            layer.bias.zero_()
        l0, l2, l4 = net.net[0], net.net[2], net.net[4]
        for t, a in enumerate(actions):
            v = (MAX_STEPS - t) / MAX_STEPS
            base = 3 * t
            l0.weight[base, BUDGET_IDX] = 1.0
            l0.bias[base] = -(v - delta)
            l0.weight[base + 1, BUDGET_IDX] = 1.0
            l0.bias[base + 1] = -v
            l0.weight[base + 2, BUDGET_IDX] = 1.0
            l0.bias[base + 2] = -(v + delta)
            l2.weight[t, base] = 1.0
            l2.weight[t, base + 1] = -2.0
            l2.weight[t, base + 2] = 1.0
            l4.weight[a, t] = 10.0 / delta
        l4.bias.fill_(-1.0)
        l4.bias[default] = 0.0
    return net


def _build_world(root) -> SimpleNamespace:
    """Synthetic 2-volume cohort + scripted [SELECT, STOP] checkpoint.

    The split file is named ``val.csv`` (synthetic tmp fixture; the sealed
    real splits are never touched).
    """
    root = Path(root)
    emb = root / "emb"
    emb.mkdir(parents=True, exist_ok=True)
    _write_volume(emb, "V0", 8)
    _write_volume(emb, "V1", 8)
    rows = [{"name": "V0", "disease": "AMD", "labeled": True, "label": 0},
            {"name": "V1", "disease": "DME", "labeled": True, "label": 1}]
    val_csv = root / "val.csv"
    pd.DataFrame(rows).to_csv(val_csv, index=False)
    clf = _write_classifier(root / "clf.pt")
    md5 = hashlib.md5(clf.read_bytes()).hexdigest()
    q = _scripted_q([A_SELECT])
    ckpt_rel = "runs/synth/agent_ep0007.pt"
    ckpt = root / ckpt_rel
    ckpt.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"q": q.state_dict(), "eps": 0.0, "steps": 0,
                "episode": 7, "meta": {"synthetic": True}}, ckpt)
    data = ckpt.read_bytes()
    spec = aa.ModelSpec(model_id="SYNTH", training_seed=999,
                        checkpoint_episode=7, checkpoint_path=ckpt_rel,
                        checkpoint_size=len(data),
                        checkpoint_sha256=hashlib.sha256(data).hexdigest())
    return SimpleNamespace(root=root, emb_dir=emb, val_csv=val_csv, clf=clf,
                           md5=md5, spec=spec, ckpt=ckpt)


def _run(world, split_csv=None, **kw) -> dict:
    kw.setdefault("_n_permutations", 20)
    kw.setdefault("_n_random_draws", 20)
    kw.setdefault("_model_spec_override", world.spec)
    kw.setdefault("_expected_classifier_md5", world.md5)
    return aa.run_adaptivity_analysis(
        "SYNTH", world.emb_dir, split_csv or world.val_csv, world.clf,
        repo_root=world.root, **kw)


def _forbid_split_read(monkeypatch):
    def boom(*a, **k):
        raise AssertionError("split read attempted before verification passed")
    monkeypatch.setattr(pd, "read_csv", boom)


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    return _build_world(tmp_path_factory.mktemp("wa"))


@pytest.fixture(scope="module")
def world_result(world):
    out = world.root / "adaptivity_out.json"
    res = _run(world, out_path=out)
    return SimpleNamespace(world=world, result=res, out=out)


# ---------------------------------------------------------------------------
# Minimal env double for the _run_controlled_episode seam
# ---------------------------------------------------------------------------
class _FakeEnv:
    """Records reset kwargs; replays a tiny scripted OCT episode."""

    def __init__(self, n=8):
        self.n = int(n)
        self.reset_calls = []
        self.volume_name = "FAKE"

    def reset(self, seed=None, options=None):
        self.reset_calls.append({
            "seed": seed,
            "options": None if options is None else dict(options)})
        self.pos = int(options["start_pos"])
        self.t = 0
        self.action_history = []
        self.reward_history = []
        self.selected = []
        self.visited_positions = [self.pos]
        self.unique_visited = {self.pos}
        self.n_revisits = 0
        self.termination_type = None
        return np.zeros(4, dtype=np.float32), {}

    def step(self, action):
        action = int(action)
        self.t += 1
        self.action_history.append(action)
        self.reward_history.append({})
        if action in (2, 3):                        # -1 / +1
            new_pos = int(np.clip(self.pos + (-1 if action == 2 else 1),
                                  0, self.n - 1))
            if new_pos in self.unique_visited:
                self.n_revisits += 1
            self.pos = new_pos
            self.visited_positions.append(new_pos)
            self.unique_visited.add(new_pos)
        elif action == A_SELECT:
            if self.pos not in self.selected:       # duplicate never re-enters
                self.selected.append(self.pos)
        terminated = False
        if action == A_STOP and self.selected:
            terminated = True
            self.termination_type = "stop"
        return np.zeros(4, dtype=np.float32), 0.0, terminated, False, {}


class _SelectThenStopQ:
    """Greedy q callable: first call SELECT, every later call STOP."""

    def __init__(self):
        self.calls = 0

    def __call__(self, s):
        self.calls += 1
        v = torch.zeros(1, 8)
        v[0, A_SELECT if self.calls == 1 else A_STOP] = 1.0
        return v


def _entry(volume_idx=0, restart_id=0, start_pos=2, seed=4501, fraction=0.25):
    return {"volume_idx": int(volume_idx), "restart_id": int(restart_id),
            "start_pos": int(start_pos), "reset_seed": int(seed),
            "start_fraction": float(fraction)}


# ---------------------------------------------------------------------------
# Scripted RNG / Spearman doubles
# ---------------------------------------------------------------------------
class _PermSpy:
    """Wraps a real rng, counting permutation() calls."""

    def __init__(self, rng):
        self._rng = rng
        self.n_permutation = 0

    def permutation(self, n):
        self.n_permutation += 1
        return self._rng.permutation(n)


class _ChoiceSpy:
    """Wraps a real rng, recording every choice() call."""

    def __init__(self, rng):
        self._rng = rng
        self.calls = []

    def choice(self, n, size=None, replace=True):
        self.calls.append({"n": n, "size": size, "replace": replace})
        return self._rng.choice(n, size=size, replace=replace)


class _ZeroRng:
    """Scripted rng: every draw is the lowest-percentile indices."""

    def choice(self, n, size=None, replace=True):
        assert replace is False
        return np.zeros(int(size), dtype=int)


def _spy_default_rng(monkeypatch, wrapper_cls):
    real = np.random.default_rng
    spies = []

    def factory(seed):
        s = wrapper_cls(real(seed))
        spies.append(s)
        return s

    monkeypatch.setattr(np.random, "default_rng", factory)
    return spies


def _fake_spearman(monkeypatch, observed, nulls):
    """Script scipy_stats.spearmanr: first call observed, then the nulls."""
    vals = iter([observed] + list(nulls))
    monkeypatch.setattr(
        aa.scipy_stats, "spearmanr",
        lambda x, y: SimpleNamespace(statistic=next(vals)))


_XY8 = (np.linspace(0.1, 0.8, 8), np.linspace(0.1, 0.8, 8) ** 2 + 0.01)


# ============================================================ 1. split guard
def test_split_accepts_exact_val_basename(tmp_path):
    p = aa._check_val_split(tmp_path / "nested" / "deeper" / "val.csv")
    assert p.name == "val.csv"
    # near-misses are rejected by the pure string check (no filesystem use)
    for bad in ("VAL.csv", "val.csv.bak", "xval.csv", "val2.csv"):
        with pytest.raises(ValueError):
            aa._check_val_split(tmp_path / bad)


def test_rejects_test_split_before_read(world, tmp_path, monkeypatch):
    _forbid_split_read(monkeypatch)
    # deliberately NONEXISTENT path: ValueError (not FileNotFoundError)
    # proves rejection happens before any read is attempted
    with pytest.raises(ValueError):
        _run(world, split_csv=tmp_path / "splits" / "test.csv")
    # an existing synthetic file named test.csv is still rejected by name
    p = tmp_path / "test.csv"
    p.write_text("name,disease,labeled,label\nX,AMD,True,0\n",
                 encoding="utf-8")
    with pytest.raises(ValueError):
        _run(world, split_csv=p)


def test_rejects_train_before_read(world, tmp_path, monkeypatch):
    _forbid_split_read(monkeypatch)
    with pytest.raises(ValueError):
        _run(world, split_csv=tmp_path / "splits" / "train.csv")


def test_rejects_arbitrary_split_before_read(world, tmp_path, monkeypatch):
    _forbid_split_read(monkeypatch)
    for name in ("foo.csv", "validation.csv", "val2.csv", "VAL.csv"):
        with pytest.raises(ValueError):
            _run(world, split_csv=tmp_path / "splits" / name)


# ===================================== 2. model identity verification order
def test_invalid_model_id_rejected(world, tmp_path, monkeypatch):
    _forbid_split_read(monkeypatch)
    with pytest.raises(ValueError) as exc:
        aa.run_adaptivity_analysis("C4-S9", world.emb_dir,
                                   tmp_path / "val.csv", world.clf,
                                   repo_root=world.root)
    for known in ("C4-S1", "C4-S2", "C4-S3"):
        assert known in str(exc.value)


def test_checkpoint_missing_rejected_before_split_read(world, monkeypatch):
    _forbid_split_read(monkeypatch)
    spec = dataclasses.replace(world.spec,
                               checkpoint_path="runs/synth/agent_ep9999.pt")
    with pytest.raises(FileNotFoundError):
        _run(world, _model_spec_override=spec)


def test_checkpoint_size_mismatch_before_split_read(world, monkeypatch):
    _forbid_split_read(monkeypatch)
    spec = dataclasses.replace(
        world.spec, checkpoint_size=world.spec.checkpoint_size + 1)
    with pytest.raises(RuntimeError, match="size mismatch"):
        _run(world, _model_spec_override=spec)


def test_checkpoint_sha256_mismatch_before_split_read(world, monkeypatch):
    _forbid_split_read(monkeypatch)
    spec = dataclasses.replace(world.spec, checkpoint_sha256="0" * 64)
    with pytest.raises(RuntimeError, match="SHA-256"):
        _run(world, _model_spec_override=spec)


def test_classifier_md5_mismatch_before_split_read(world, monkeypatch):
    _forbid_split_read(monkeypatch)
    with pytest.raises(RuntimeError, match="MD5"):
        _run(world, _expected_classifier_md5="0" * 32)


def test_correct_model_identity_allows_later_split_read(world, monkeypatch):
    """All six checks pass -> the split read IS attempted afterwards.

    With pd.read_csv rigged to raise a sentinel, the sentinel (not a guard
    error) proves the read happens only after full identity verification.
    """
    _forbid_split_read(monkeypatch)
    with pytest.raises(AssertionError, match="split read attempted"):
        _run(world)


def test_classifier_path_required(world):
    with pytest.raises(ValueError, match="classifier_path"):
        aa.run_adaptivity_analysis("SYNTH", world.emb_dir, world.val_csv,
                                   None, repo_root=world.root,
                                   _model_spec_override=world.spec)


# ================================================= 3. controlled schedule
def test_controlled_start_512_exact():
    assert aa.compute_start_pos(0.25, 512) == 128
    assert aa.compute_start_pos(0.50, 512) == 256
    assert aa.compute_start_pos(0.75, 512) == 384


def test_controlled_start_odd_depth():
    # N = 511: floor(f * N), clipped at N - 1
    assert aa.compute_start_pos(0.25, 511) == 127
    assert aa.compute_start_pos(0.50, 511) == 255
    assert aa.compute_start_pos(0.75, 511) == 383
    # N = 9
    assert aa.compute_start_pos(0.25, 9) == 2
    assert aa.compute_start_pos(0.50, 9) == 4
    assert aa.compute_start_pos(0.75, 9) == 6


def test_controlled_start_small_depth():
    # N = 1: every fraction clips to index 0
    for f in aa.START_FRACTIONS:
        assert aa.compute_start_pos(f, 1) == 0
    # N = 2
    assert aa.compute_start_pos(0.25, 2) == 0
    assert aa.compute_start_pos(0.50, 2) == 1
    assert aa.compute_start_pos(0.75, 2) == 1
    # N = 8 (unit-test depth): exact floor values
    assert aa.compute_start_pos(0.25, 8) == 2
    assert aa.compute_start_pos(0.50, 8) == 4
    assert aa.compute_start_pos(0.75, 8) == 6
    # degenerate inputs rejected
    with pytest.raises(ValueError):
        aa.compute_start_pos(0.5, 0)
    with pytest.raises(ValueError):
        aa.compute_start_pos(1.5, 8)


def test_same_start_fraction_across_volumes():
    schedule = aa.build_controlled_schedule([8, 16, 512])
    for r, fraction in enumerate(aa.START_FRACTIONS):
        entries = [e for e in schedule if e["restart_id"] == r]
        assert len(entries) == 3                       # one per volume
        assert {e["start_fraction"] for e in entries} == {fraction}
        # the SAME reset seed per stratum across all volumes
        assert {e["reset_seed"] for e in entries} == \
            {aa.CONTROLLED_RESET_SEEDS[r]}
        # start_pos follows start_pos(f, N) per volume depth
        for e, depth in zip(entries, (8, 16, 512)):
            assert e["start_pos"] == aa.compute_start_pos(fraction, depth)


def test_reset_seed_mapping_exact():
    schedule = aa.build_controlled_schedule([512])
    assert len(schedule) == 3
    expected = [(0.25, 128, 4501), (0.50, 256, 4502), (0.75, 384, 4503)]
    for e, (fraction, pos, seed) in zip(schedule, expected):
        assert e["restart_id"] == expected.index((fraction, pos, seed))
        assert e["start_fraction"] == fraction
        assert e["start_pos"] == pos
        assert e["reset_seed"] == seed


def test_reset_seed_does_not_select_volume(monkeypatch):
    """Every reset passes BOTH the explicit volume index AND start_pos.

    The reset seed is a recorded formality: the same per-stratum seed is
    used for every volume, so it cannot be what selects the volume.
    """
    env = _FakeEnv(n=16)
    depths = [8, 16]
    schedule = aa.build_controlled_schedule(depths)
    it = iter([A_SELECT, A_STOP] * len(schedule))
    monkeypatch.setattr(aa, "_greedy_action", lambda actor, state: next(it))
    for entry in schedule:
        aa._run_controlled_episode(env, None, entry, "SYNTH")
    assert len(env.reset_calls) == len(schedule)
    for entry, call in zip(schedule, env.reset_calls):
        assert call["options"]["volume_idx"] == entry["volume_idx"]
        assert call["options"]["start_pos"] == entry["start_pos"]
        assert call["seed"] == entry["reset_seed"]
    for r, seed in enumerate(aa.CONTROLLED_RESET_SEEDS):
        calls_r = [c for e, c in zip(schedule, env.reset_calls)
                   if e["restart_id"] == r]
        # same seed across volumes within the stratum...
        assert {c["seed"] for c in calls_r} == {seed}
        # ...but each reset still targeted its explicit volume
        assert {c["options"]["volume_idx"] for c in calls_r} == {0, 1}


# ============================================================ 4. criterion A1
def test_full_action_sequence_preserved(monkeypatch):
    """Invalid attempts and duplicate SELECTs stay in the recorded sequence."""
    env = _FakeEnv(n=8)
    script = [3, 6, 6, 7]        # +1, SELECT, duplicate SELECT, STOP
    monkeypatch.setattr(aa, "_greedy_action",
                        lambda actor, state: script.pop(0))
    trace = aa._run_controlled_episode(env, None, _entry(start_pos=2), "SYNTH")
    # exact chronological record: no padding, no truncation, nothing ignored
    assert trace["action_sequence"] == [3, 6, 6, 7]
    assert trace["action_names"] == ["+1", "SELECT", "SELECT", "STOP"]
    assert trace["n_steps"] == 4
    assert trace["selected_indices"] == [3]      # duplicate never re-enters
    assert trace["first_select_index"] == 3
    assert trace["first_select_norm"] == pytest.approx(3 / 7)
    assert trace["termination_type"] == "stop"


def test_exact_sequence_equality():
    assert aa.sequences_identical([3, 6, 6, 7], [3, 6, 6, 7]) is True
    # no padding: different lengths are never identical
    assert aa.sequences_identical([6, 7], [6, 7, 0, 0]) is False
    assert aa.sequences_identical([3, 6, 7], [3, 6]) is False
    # no reordering
    assert aa.sequences_identical([6, 7], [7, 6]) is False
    # invalid/duplicate attempts are significant
    assert aa.sequences_identical([3, 3, 7], [3, 7]) is False
    assert aa.sequences_identical([], []) is True


def _a1_traces(strata_seqs):
    """Traces for compute_a1: {restart_id: [sequence per volume]}."""
    traces = []
    for r, seqs in strata_seqs.items():
        for v, s in enumerate(seqs):
            traces.append(make_trace(v, r, s, selected=[0]))
    return traces


def test_unordered_pair_count_18_is_153():
    traces = _a1_traces({0: [[i, 7] for i in range(18)]})
    res = aa.compute_a1(traces)
    assert len(res["per_stratum"]) == 1
    stratum = res["per_stratum"][0]
    assert stratum["restart_id"] == 0
    assert stratum["n_pairs"] == 153              # C(18, 2)
    assert stratum["n_identical"] == 0
    assert stratum["identical_fraction"] == 0.0
    assert res["a1_pass"] is True


def test_pooled_pair_count_is_459():
    traces = _a1_traces({r: [[i, r, 7] for i in range(18)]
                         for r in range(3)})
    res = aa.compute_a1(traces)
    assert [s["n_pairs"] for s in res["per_stratum"]] == [153, 153, 153]
    assert res["pooled"]["n_pairs"] == 459        # 153 x 3 strata
    assert res["pooled"]["n_identical"] == 0
    assert res["pooled"]["identical_fraction"] == 0.0


def test_A1_per_stratum_fraction():
    # 4 volumes -> 6 pairs per stratum
    traces = _a1_traces({
        0: [[6, 7]] * 4,                          # all identical -> 6/6
        1: [[1, 7], [1, 7], [2, 7], [2, 7]],      # two pairs -> 2/6
        2: [[0, 7], [1, 7], [2, 7], [3, 7]],      # all distinct -> 0/6
    })
    res = aa.compute_a1(traces)
    fr = [s["identical_fraction"] for s in res["per_stratum"]]
    assert fr[0] == 1.0
    assert fr[1] == pytest.approx(2 / 6)
    assert fr[2] == 0.0
    assert [s["n_pairs"] for s in res["per_stratum"]] == [6, 6, 6]
    assert res["pooled"]["n_identical"] == 8
    assert res["pooled"]["identical_fraction"] == pytest.approx(8 / 18)


def test_A1_threshold_inclusive_boundary_passes():
    # 9 of 18 pooled pairs identical -> exactly 0.50 -> PASS (inclusive)
    traces = _a1_traces({
        0: [[6, 7]] * 4,                          # 6 identical
        1: [[1, 7], [1, 7], [1, 7], [2, 7]],      # C(3,2) = 3 identical
        2: [[0, 7], [1, 7], [2, 7], [3, 7]],      # 0 identical
    })
    res = aa.compute_a1(traces)
    assert res["pooled"]["identical_fraction"] == 0.50
    assert res["threshold"] == 0.50
    assert res["a1_pass"] is True


def test_A1_above_threshold_fails():
    # 10 of 18 pooled pairs identical -> 0.555... > 0.50 -> FAIL
    traces = _a1_traces({
        0: [[6, 7]] * 4,                          # 6 identical
        1: [[1, 7], [1, 7], [1, 7], [2, 7]],      # 3 identical
        2: [[0, 7], [0, 7], [2, 7], [3, 7]],      # 1 identical
    })
    res = aa.compute_a1(traces)
    assert res["pooled"]["identical_fraction"] == pytest.approx(10 / 18)
    assert res["a1_pass"] is False


# ============================================ 5. first SELECT / A2 pair build
def test_first_successful_select_detected():
    trace = make_trace(0, 0, [3, 6, 7], [4])
    assert aa.extract_first_select_index(trace) == 4


def test_duplicate_select_does_not_replace_first_success():
    trace = make_trace(0, 0, [6, 6, 6, 7], [4, 4, 2])
    assert aa.extract_first_select_index(trace) == 4
    assert aa.unique_selected_indices(trace) == [4, 2]   # first-success order


def test_stop_does_not_imply_select():
    # a STOP (or an invalid SELECT) without a successful SELECT -> None
    assert aa.extract_first_select_index(
        make_trace(0, 0, [3, 7], [])) is None
    assert aa.extract_first_select_index(
        make_trace(0, 0, [6, 7], [])) is None


def test_missing_select_makes_A2_not_evaluable():
    def sel(v, r):
        return [] if (v, r) == (1, 2) else [2]
    traces, burdens = make_cohort(3, 8, lambda v, r: [v, 6, 7], sel,
                                  lambda v: peaked_burden(8, 2 + v))
    res = aa.compute_a2(traces, burdens, n_permutations=20)
    assert res["evaluable"] is False
    assert res["a2_pass"] is False                # conservative FAIL
    assert res["observed_rho"] is None
    assert res["null_p95"] is None
    assert res["p_empirical"] is None
    # the affected trajectory is reported by identity; nothing dropped
    assert res["missing_first_select"] == [
        {"volume_index": 1, "volume_id": "V1", "restart_id": 2}]
    assert res["n_volumes"] == 3
    assert res["n_trajectories"] == 9
    # no imputation: the volume's mean stays None
    pair1 = [p for p in res["volume_pairs"] if p["volume_index"] == 1][0]
    assert pair1["mean_first_select_norm"] is None


def test_first_select_normalization_correct():
    assert aa.normalize_index(4, 9) == 0.5        # index / (N - 1)
    assert aa.normalize_index(0, 8) == 0.0
    assert aa.normalize_index(7, 8) == 1.0
    with pytest.raises(ValueError):
        aa.normalize_index(0, 1)                  # N > 1 required


def test_first_select_averaged_within_volume():
    traces, burdens = make_cohort(
        2, 8,
        lambda v, r: [v, 6, 7],
        lambda v, r: [1 + r] if v == 0 else [4 + r],
        lambda v: peaked_burden(8, 1 if v == 0 else 5))
    res = aa.compute_a2(traces, burdens, n_permutations=20)
    pairs = {p["volume_index"]: p for p in res["volume_pairs"]}
    # volume 0: mean of the 3 restart first_select_norm values
    assert pairs[0]["mean_first_select_norm"] == \
        pytest.approx((1 / 7 + 2 / 7 + 3 / 7) / 3)
    assert pairs[1]["mean_first_select_norm"] == \
        pytest.approx((4 / 7 + 5 / 7 + 6 / 7) / 3)


# ================================================== 6. lesion-burden anchor
def test_burden_total_positive_required():
    traces, burdens = make_cohort(2, 8, lambda v, r: [v, 6, 7],
                                  lambda v, r: [2],
                                  lambda v: peaked_burden(8, 2 + v))
    bad_variants = [
        [np.zeros(8), burdens[1]],                # B_v == 0
        [-np.ones(8), burdens[1]],                # B_v < 0
        [None, burdens[1]],                       # missing burden
        [burdens[0]],                             # wrong burden count
        [burdens[0][:4], burdens[1]],             # length != actual depth
    ]
    for bad in bad_variants:
        with pytest.raises(RuntimeError,
                           match="PROTOCOL CLARIFICATION REQUIRED"):
            aa.analyze_model_traces(traces, bad,
                                    _n_permutations=10, _n_random_draws=5)


def test_max_burden_lowest_index_tie_rule():
    assert aa.max_burden_index([0.1, 0.9, 0.9, 0.2]) == 1
    assert aa.max_burden_index([0.5, 0.5]) == 0
    assert aa.max_burden_index([0.0, 0.0, 3.0]) == 2


def test_max_burden_normalization_correct():
    burden = [0.1, 0.2, 0.9, 0.2]                 # max at index 2, N = 4
    idx = aa.max_burden_index(burden)
    assert idx == 2
    assert aa.normalize_index(idx, 4) == pytest.approx(2 / 3)
    # and through compute_a2's per-volume pair records
    traces, burdens = make_cohort(
        2, 8, lambda v, r: [v, 6, 7], lambda v, r: [1],
        lambda v: peaked_burden(8, 1 if v == 0 else 5))
    res = aa.compute_a2(traces, burdens, n_permutations=20)
    pairs = {p["volume_index"]: p for p in res["volume_pairs"]}
    assert pairs[1]["max_burden_index"] == 5
    assert pairs[1]["max_burden_norm"] == pytest.approx(5 / 7)


# ==================================== 7. Spearman + frozen permutation null
def test_spearman_uses_volume_unit(monkeypatch):
    """54 restart rows are never fed to Spearman; exactly n_volumes pairs."""
    traces, burdens = make_cohort(18, 8, lambda v, r: [v, 6, 7],
                                  lambda v, r: [v % 8],
                                  lambda v: peaked_burden(8, v % 8))
    captured = {}
    real = aa.spearman_permutation_null

    def spy(x, y, **kw):
        captured["nx"] = len(x)
        captured["ny"] = len(y)
        return real(x, y, **kw)

    monkeypatch.setattr(aa, "spearman_permutation_null", spy)
    res = aa.compute_a2(traces, burdens, n_permutations=20)
    assert res["n_trajectories"] == 54            # 18 volumes x 3 restarts
    assert res["n_volumes"] == 18
    assert len(res["volume_pairs"]) == 18
    assert captured == {"nx": 18, "ny": 18}       # volume is the unit


def test_spearman_positive_example():
    x = [0.1, 0.2, 0.3, 0.4, 0.5]
    y = [0.2, 0.3, 0.4, 0.5, 0.6]                 # perfectly co-monotone
    res = aa.spearman_permutation_null(x, y, n_permutations=200)
    assert res["evaluable"] is True
    assert res["observed_rho"] == pytest.approx(1.0)
    assert res["passed"] is True                  # 1.0 > null_p95 (seed 45)


def test_spearman_constant_vector_not_evaluable():
    res = aa.spearman_permutation_null([0.5] * 5, [0.1, 0.2, 0.3, 0.4, 0.5])
    assert res["evaluable"] is False
    assert res["passed"] is False                 # conservative FAIL
    assert res["observed_rho"] is None
    assert res["null_p95"] is None
    assert res["p_empirical"] is None
    assert "constant" in res["reason"]
    # non-finite vectors are equally not evaluable
    res_nan = aa.spearman_permutation_null(
        [0.1, np.nan, 0.3], [0.1, 0.2, 0.3])
    assert res_nan["evaluable"] is False
    assert res_nan["passed"] is False


def test_permutation_count_exactly_1000(monkeypatch):
    """Frozen default: exactly 1000 unconditional permutation draws."""
    spies = _spy_default_rng(monkeypatch, _PermSpy)
    x, y = _XY8
    res = aa.spearman_permutation_null(x, y)      # frozen defaults, seed 45
    assert res["n_permutations"] == 1000
    assert res["permutation_seed"] == 45
    assert len(spies) == 1                        # one FRESH stream
    assert spies[0].n_permutation == 1000


def test_permutation_seed45_repeatable():
    x, y = _XY8
    res1 = aa.spearman_permutation_null(x, y)
    res2 = aa.spearman_permutation_null(x, y)
    # a FRESH default_rng(45) per call -> bit-identical decision inputs
    assert res1["observed_rho"] == res2["observed_rho"]
    assert res1["null_p95"] == res2["null_p95"]
    assert res1["p_empirical"] == res2["p_empirical"]
    assert res1["passed"] == res2["passed"]
    assert res1["evaluable"] is True


def test_null_p95_percentile_linear_exact(monkeypatch):
    """null_p95 = np.percentile(nulls, 95, method='linear'), hand-computed."""
    nulls = [i / 1000 for i in range(1000)]       # 0.000 .. 0.999
    _fake_spearman(monkeypatch, observed=2.0, nulls=nulls)
    x, y = _XY8
    res = aa.spearman_permutation_null(x, y)
    # linear method: position 0.95 * 999 = 949.05 -> 0.949 + 0.05 * 0.001
    assert res["null_p95"] == pytest.approx(0.94905, abs=1e-12)
    assert res["p_empirical"] == pytest.approx(1 / 1001)


def test_A2_strict_greater_than_p95_passes(monkeypatch):
    _fake_spearman(monkeypatch, observed=0.5 + 1e-9, nulls=[0.5] * 1000)
    x, y = _XY8
    res = aa.spearman_permutation_null(x, y)
    assert res["null_p95"] == 0.5
    assert res["passed"] is True                  # strictly greater


def test_A2_equal_p95_fails(monkeypatch):
    _fake_spearman(monkeypatch, observed=0.5, nulls=[0.5] * 1000)
    x, y = _XY8
    res = aa.spearman_permutation_null(x, y)
    assert res["observed_rho"] == 0.5
    assert res["null_p95"] == 0.5
    assert res["passed"] is False                 # equality is NOT a pass
    assert res["p_empirical"] == pytest.approx(1001 / 1001)


def test_empirical_p_formula_correct(monkeypatch):
    # nulls 0.000..0.999; observed 0.5 -> count(null >= observed) = 500
    nulls = [i / 1000 for i in range(1000)]
    _fake_spearman(monkeypatch, observed=0.5, nulls=nulls)
    x, y = _XY8
    res = aa.spearman_permutation_null(x, y)
    assert res["p_empirical"] == pytest.approx((1 + 500) / 1001)


# ================================================== 8. burden percentiles
def test_burden_percentile_range():
    pct = aa.burden_percentiles([0.3, 0.1, 0.2, 0.5, 0.4])
    # ranks [3, 1, 2, 5, 4] -> (rank - 1) / (N - 1)
    assert list(pct) == pytest.approx([0.5, 0.0, 0.25, 1.0, 0.75])
    assert np.all(pct >= 0.0) and np.all(pct <= 1.0)


def test_burden_percentile_average_ties():
    # average ranks for ties: [1, 1, 2] -> ranks [1.5, 1.5, 3]
    pct = aa.burden_percentiles([1.0, 1.0, 2.0])
    assert list(pct) == pytest.approx([0.25, 0.25, 1.0])
    # all-tied: every rank is the average rank 2 -> 0.5 everywhere
    pct_tied = aa.burden_percentiles([2.0, 2.0, 2.0])
    assert list(pct_tied) == pytest.approx([0.5, 0.5, 0.5])


def test_burden_percentile_max_is_one():
    pct = aa.burden_percentiles([0.7, 0.1, 0.9, 0.2, 0.4, 0.3])
    assert float(np.max(pct)) == 1.0              # highest rank -> 1
    assert float(np.min(pct)) == 0.0              # lowest rank -> 0
    with pytest.raises(ValueError):
        aa.burden_percentiles([0.5])              # N > 1 required


# ============================================================ 9. criterion B
def test_duplicate_selected_indices_deduplicated():
    trace = make_trace(0, 0, [6, 6, 6, 7], [3, 3, 5, 1, 5, 3])
    assert aa.unique_selected_indices(trace) == [3, 5, 1]


def test_K_is_unique_successful_selection_count():
    traces, burdens = make_cohort(1, 8, lambda v, r: [6, 7],
                                  lambda v, r: [2, 2, 4],
                                  lambda v: peaked_burden(8, 6))
    res = aa.compute_b(traces, burdens, n_draws=10)
    assert len(res["per_restart"]) == 3
    pct = aa.burden_percentiles(burdens[0])
    for rec in res["per_restart"]:
        assert rec["K_unique_selected"] == 2      # [2, 2, 4] -> {2, 4}
        assert rec["agent_selected_percentile"] == \
            pytest.approx(float(np.mean(pct[[2, 4]])))


def test_zero_K_makes_B_not_evaluable(monkeypatch):
    def sel(v, r):
        return [] if r == 2 else [2]
    traces, burdens = make_cohort(1, 8, lambda v, r: [6, 7], sel,
                                  lambda v: peaked_burden(8, 6))
    spies = _spy_default_rng(monkeypatch, _ChoiceSpy)
    res = aa.compute_b(traces, burdens, n_draws=10)
    assert res["evaluable"] is False
    assert res["b_pass"] is False                 # conservative FAIL
    assert "K = 0" in res["reason"]
    assert res["zero_selection_trajectories"] == [
        {"volume_index": 0, "volume_id": "V0", "restart_id": 2}]
    # no imputation anywhere downstream
    assert res["agent_cohort_selected_percentile"] is None
    assert res["random_cohort_selected_percentile"] is None
    assert res["selected_relevance_advantage"] is None
    # but the random stream consumption stayed UNCONDITIONAL (size-0 draw)
    sizes = [c["size"] for c in spies[0].calls]
    assert sizes == [1] * 20 + [0] * 10


def test_random_seed46_repeatable():
    traces, burdens = make_cohort(2, 8, lambda v, r: [v, 6, 7],
                                  lambda v, r: [2 + v],
                                  lambda v: peaked_burden(8, 2 + v))
    res1 = aa.compute_b(traces, burdens, n_draws=50)
    res2 = aa.compute_b(traces, burdens, n_draws=50)
    # a FRESH default_rng(46) per call -> bit-identical baseline
    assert res1["random_seed"] == 46
    got1 = [r["random_selected_percentile"] for r in res1["per_restart"]]
    got2 = [r["random_selected_percentile"] for r in res2["per_restart"]]
    assert got1 == got2
    assert res1["random_cohort_selected_percentile"] == \
        res2["random_cohort_selected_percentile"]


def test_random_sampling_without_replacement(monkeypatch):
    traces, burdens = make_cohort(1, 8, lambda v, r: [6, 7],
                                  lambda v, r: [3, 4],
                                  lambda v: peaked_burden(8, 6))
    spies = _spy_default_rng(monkeypatch, _ChoiceSpy)
    aa.compute_b(traces, burdens, n_draws=10)
    calls = spies[0].calls
    assert len(calls) == 30                       # 3 restarts x 10 draws
    for c in calls:
        assert c["replace"] is False              # without replacement
        assert c["size"] == 2                     # K-matched
        assert c["n"] == 8                        # from the same volume


def test_random_draw_count_exactly_1000(monkeypatch):
    """Frozen default: exactly 1000 unconditional draws per restart."""
    traces, burdens = make_cohort(1, 8, lambda v, r: [6, 7],
                                  lambda v, r: [3],
                                  lambda v: peaked_burden(8, 6))
    spies = _spy_default_rng(monkeypatch, _ChoiceSpy)
    res = aa.compute_b(traces, burdens)           # frozen defaults, seed 46
    assert res["n_random_draws"] == 1000
    assert res["random_seed"] == 46
    assert len(spies) == 1                        # one FRESH stream
    assert len(spies[0].calls) == 3 * 1000        # 3 restarts x 1000 draws


def test_random_K_matches_each_trajectory(monkeypatch):
    """Consumption order: volume -> R1 -> R2 -> R3 -> draws 1..1000, K per
    trajectory (unique successful selected count of THAT restart)."""
    selected = {0: [3], 1: [3, 4], 2: [3, 4, 5]}
    traces, burdens = make_cohort(1, 8, lambda v, r: [6, 7],
                                  lambda v, r: selected[r],
                                  lambda v: peaked_burden(8, 7))
    spies = _spy_default_rng(monkeypatch, _ChoiceSpy)
    aa.compute_b(traces, burdens)                 # frozen 1000 draws
    sizes = [c["size"] for c in spies[0].calls]
    assert sizes == [1] * 1000 + [2] * 1000 + [3] * 1000


def test_restart_to_volume_to_cohort_aggregation():
    records = [
        {"volume_index": 0, "v": 1.0},
        {"volume_index": 1, "v": 0.0},
        {"volume_index": 1, "v": 0.0},
        {"volume_index": 1, "v": 0.0},
    ]
    res = aa.aggregate_restart_volume_cohort(records, "v")
    means = {p["volume_index"]: p["v_mean"] for p in res["per_volume"]}
    assert means == {0: 1.0, 1: 0.0}
    # cohort = mean of VOLUME means (0.5), NOT pooled restart mean (0.25)
    assert res["cohort"] == pytest.approx(0.5)
    # None anywhere propagates: nothing is imputed or dropped
    records_none = records + [{"volume_index": 1, "v": None}]
    res_none = aa.aggregate_restart_volume_cohort(records_none, "v")
    means_none = {p["volume_index"]: p["v_mean"]
                  for p in res_none["per_volume"]}
    assert means_none[1] is None
    assert res_none["cohort"] is None


def test_B_advantage_computation():
    traces, burdens = make_cohort(2, 8, lambda v, r: [v, 6, 7],
                                  lambda v, r: [6, 7] if v == 0 else [0, 1],
                                  lambda v: peaked_burden(8, 6 + v))
    res = aa.compute_b(traces, burdens, n_draws=50)
    agent = res["agent_cohort_selected_percentile"]
    random = res["random_cohort_selected_percentile"]
    assert res["selected_relevance_advantage"] == \
        pytest.approx(agent - random)
    assert res["b_pass"] == bool(agent - random > 0.10)
    # restart -> volume -> cohort for the agent side as well
    pv = {p["volume_index"]: p["agent_selected_percentile_mean"]
          for p in res["per_volume_agent"]}
    assert agent == pytest.approx(float(np.mean(list(pv.values()))))


def test_B_strict_above_threshold_passes(monkeypatch):
    """advantage exactly 0.2 > 0.10 -> PASS (scripted zero-baseline)."""
    monkeypatch.setattr(np.random, "default_rng", lambda seed: _ZeroRng())
    traces, burdens = make_cohort(
        1, 11, lambda v, r: [6, 7], lambda v, r: [2],
        lambda v: 0.1 * (np.arange(11) + 1.0))    # pct[i] = i / 10
    res = aa.compute_b(traces, burdens, n_draws=10)
    assert res["random_cohort_selected_percentile"] == 0.0
    assert res["agent_cohort_selected_percentile"] == pytest.approx(0.2)
    assert res["selected_relevance_advantage"] == pytest.approx(0.2)
    assert res["b_pass"] is True


def test_B_equal_threshold_fails(monkeypatch):
    """advantage == threshold is NOT a pass: the comparison is strict >.

    An advantage of exactly float(0.10) cannot arise from the frozen
    restart -> volume -> cohort mean pipeline (no double d has d/3 ==
    float(0.1)), so the equality boundary is probed directly: the exact
    computed advantage fed back as the threshold must FAIL, and one ulp
    below it must PASS. The frozen threshold itself is 0.10 (test 53 and
    the end-to-end fixtures exercise the pass/fail direction against it).
    """
    monkeypatch.setattr(np.random, "default_rng", lambda seed: _ZeroRng())
    traces, burdens = make_cohort(
        1, 11, lambda v, r: [6, 7], lambda v, r: [2],
        lambda v: 0.1 * (np.arange(11) + 1.0))
    res = aa.compute_b(traces, burdens, n_draws=10)
    assert res["threshold"] == 0.10               # the frozen threshold
    adv = res["selected_relevance_advantage"]
    assert adv == pytest.approx(0.2) and res["b_pass"] is True
    # equality with the threshold is NOT a pass
    res_eq = aa.compute_b(traces, burdens, n_draws=10, threshold=adv)
    assert res_eq["selected_relevance_advantage"] == adv
    assert res_eq["b_pass"] is False
    # one ulp below the advantage passes: the rule is strictly greater
    res_below = aa.compute_b(traces, burdens, n_draws=10,
                             threshold=float(np.nextafter(adv, -np.inf)))
    assert res_below["b_pass"] is True


# ================================================= 10. labels, method level
def test_A_requires_A1_and_A2():
    # A1 PASS + A2 FAIL (constant first selects -> not evaluable)
    traces, burdens = make_cohort(6, 8, lambda v, r: [v, 6, 7],
                                  lambda v, r: [0],
                                  lambda v: peaked_burden(8, v))
    res = aa.analyze_model_traces(traces, burdens,
                                  _n_permutations=50, _n_random_draws=20)
    assert res["A1"]["a1_pass"] is True
    assert res["A2"]["a2_pass"] is False
    assert res["a_pass"] is False
    # A1 FAIL + A2 PASS
    traces2, burdens2 = make_cohort(6, 8, lambda v, r: [6, 7],
                                    lambda v, r: [v],
                                    lambda v: peaked_burden(8, v))
    res2 = aa.analyze_model_traces(traces2, burdens2,
                                   _n_permutations=50, _n_random_draws=20)
    assert res2["A1"]["a1_pass"] is False
    assert res2["A2"]["a2_pass"] is True
    assert res2["a_pass"] is False


def test_label_AplusB():
    assert aa.classify_model_label(True, True) == \
        "ADAPTIVE_ACQUISITION_POLICY"


def test_label_B_only():
    assert aa.classify_model_label(False, True) == \
        "CONTENT_SENSITIVE_SELECTION"


def test_label_A_only():
    assert aa.classify_model_label(True, False) == \
        "STATE_DEPENDENT_POLICY_WITHOUT_DEMONSTRATED_RELEVANCE"


def test_label_neither():
    assert aa.classify_model_label(False, False) == \
        "NO_DEMONSTRATED_ADAPTIVITY_OR_CONTENT_SENSITIVE_SELECTION"


def _flags(pairs):
    return [{"model_id": m, "a_pass": a, "b_pass": b}
            for m, (a, b) in zip(("C4-S1", "C4-S2", "C4-S3"), pairs)]


def test_method_level_2_of_3_AplusB():
    res = aa.classify_method_level(_flags([(True, True), (True, True),
                                           (False, False)]))
    assert res["method_label"] == "ADAPTIVE_ACQUISITION_STABLE_ACROSS_SEEDS"
    assert res["required_for_stable"] == 2
    assert res["n_a_and_b_pass"] == 2
    # 3/3 qualifies as well
    res3 = aa.classify_method_level(_flags([(True, True)] * 3))
    assert res3["method_label"] == "ADAPTIVE_ACQUISITION_STABLE_ACROSS_SEEDS"


def test_method_level_2_of_3_B_only():
    res = aa.classify_method_level(_flags([(False, True), (False, True),
                                           (False, False)]))
    assert res["method_label"] == \
        "CONTENT_SENSITIVE_SELECTION_STABLE_ACROSS_SEEDS"
    assert res["n_b_pass"] == 2
    assert res["n_a_and_b_pass"] == 0


def test_method_level_2_of_3_A_only():
    res = aa.classify_method_level(_flags([(True, False), (True, False),
                                           (False, False)]))
    assert res["method_label"] == (
        "STATE_DEPENDENT_NAVIGATION_STABLE_WITHOUT_DEMONSTRATED_RELEVANCE")
    assert res["n_a_pass"] == 2
    assert res["n_b_pass"] == 0


def test_method_level_unstable():
    # one A-only, one B-only, one neither: nothing stable in >= 2/3
    res = aa.classify_method_level(_flags([(True, False), (False, True),
                                           (False, False)]))
    assert res["method_label"] == "ADAPTIVITY_EVIDENCE_UNSTABLE_ACROSS_SEEDS"
    # all-neither is unstable too
    res_none = aa.classify_method_level(_flags([(False, False)] * 3))
    assert res_none["method_label"] == \
        "ADAPTIVITY_EVIDENCE_UNSTABLE_ACROSS_SEEDS"


def test_no_seed_dropping():
    """All three models are always present in the method-level result."""
    res = aa.classify_method_level(_flags([(True, True), (False, False),
                                           (False, True)]))
    assert res["n_models"] == 3
    assert len(res["per_model"]) == 3
    assert [m["model_id"] for m in res["per_model"]] == \
        ["C4-S1", "C4-S2", "C4-S3"]
    # failing models are recorded with their exact flags, never dropped
    assert res["per_model"][1] == {"model_id": "C4-S2", "a_pass": False,
                                   "b_pass": False}
    with pytest.raises(ValueError):
        aa.classify_method_level([])


# ======================================= 11. production-run discipline (env)
def test_production_device_cpu(world, monkeypatch):
    sig = inspect.signature(aa.run_adaptivity_analysis)
    assert sig.parameters["device"].default == "cpu"
    captured = {}
    real_env = aa.OCTNavigationEnv

    def spy_env(*args, **kwargs):
        captured["device"] = kwargs.get("device")
        return real_env(*args, **kwargs)

    monkeypatch.setattr(aa, "OCTNavigationEnv", spy_env)
    res = _run(world)
    assert captured["device"] == "cpu"            # env pinned to CPU
    assert res["metadata"]["device"] == "cpu"
    # frozen evidence_noise = 0.0 in the duplicated C4 env config
    assert res["metadata"]["env_config"]["evidence_noise"] == 0.0


def test_greedy_no_epsilon_mutation():
    """The greedy actor exposes no epsilon surface at all."""
    actor = aa._GreedyActor(_SelectThenStopQ(), "cpu")
    assert not hasattr(actor, "epsilon")
    assert not hasattr(actor, "eps")
    with pytest.raises(AttributeError):           # __slots__ forbids mutation
        actor.eps = 0.5
    with pytest.raises(AttributeError):
        actor.epsilon = 0.5
    # the greedy episode path runs start to finish without any epsilon
    env = _FakeEnv(n=8)
    trace = aa._run_controlled_episode(env, actor, _entry(), "SYNTH")
    assert trace["termination_type"] == "stop"
    assert trace["action_sequence"] == [A_SELECT, A_STOP]
    assert not hasattr(actor, "epsilon") and not hasattr(actor, "eps")


def test_no_training_path(world, monkeypatch):
    """No optimizer/replay/loss machinery: grad disabled, params frozen."""
    # any backward/optimizer-step during the run would raise
    monkeypatch.setattr(torch.autograd, "backward",
                        lambda *a, **k: (_ for _ in ()).throw(
                            AssertionError("backward called during §14A")))
    nets = []
    real_load = aa._load_q_network

    def spy_load(state_dict, state_dim, device):
        net = real_load(state_dict, state_dim, device)
        nets.append(net)
        return net

    monkeypatch.setattr(aa, "_load_q_network", spy_load)
    grad_states = []
    real_greedy = aa._greedy_action

    def spy_greedy(actor, state):
        grad_states.append(torch.is_grad_enabled())
        return real_greedy(actor, state)

    monkeypatch.setattr(aa, "_greedy_action", spy_greedy)
    _run(world)
    assert nets, "q-network was never built"
    for net in nets:
        assert not net.training                   # eval() mode
        assert all(not p.requires_grad for p in net.parameters())
    assert grad_states and not any(grad_states)   # torch.no_grad throughout
    # the module contains no optimizer / backward / replay machinery
    src = inspect.getsource(aa)
    assert "torch.optim" not in src
    assert ".backward(" not in src
    assert "ReplayBuffer" not in src


def test_writer_refuses_overwrite(tmp_path):
    out = tmp_path / "result.json"
    p = aa.write_result({"a": 1}, out)
    assert p == out
    assert json.loads(out.read_text(encoding="utf-8"))["a"] == 1
    with pytest.raises(FileExistsError):
        aa.write_result({"a": 2}, out)            # never silent overwrite
    aa.write_result({"a": 2}, out, allow_overwrite=True)
    assert json.loads(out.read_text(encoding="utf-8"))["a"] == 2
    # an explicit out_path is REQUIRED (no default location exists)
    with pytest.raises(ValueError):
        aa.write_result({"a": 1}, None)
    # the writer never mkdirs: the parent must already exist
    with pytest.raises(FileNotFoundError):
        aa.write_result({"a": 1}, tmp_path / "nope" / "x.json")


def test_run_refuses_overwrite_integration(world_result):
    assert world_result.out.is_file()
    with pytest.raises(FileExistsError):
        _run(world_result.world, out_path=world_result.out)
    res = _run(world_result.world, out_path=world_result.out,
               _allow_overwrite=True)
    assert res["metadata"]["model_id"] == "SYNTH"


def test_no_final_test_directory_reference(tmp_path):
    # the writer refuses any path under results/final_test outright
    for p in (tmp_path / "results" / "final_test" / "x.json",
              tmp_path / "a" / "results" / "final_test" / "deep" / "x.json"):
        with pytest.raises(ValueError, match="final_test"):
            aa.write_result({"a": 1}, p)
    # the production entry has NO default output location at all
    sig = inspect.signature(aa.run_adaptivity_analysis)
    assert sig.parameters["out_path"].default is None


def test_test_split_never_read(world, monkeypatch):
    """Across all guard paths, nothing but val.csv ever reaches the reader."""
    read_names = []
    real_read_csv = pd.read_csv

    def spy_read_csv(path, *a, **k):
        read_names.append(Path(str(path)).name)
        return real_read_csv(path, *a, **k)

    monkeypatch.setattr(pd, "read_csv", spy_read_csv)
    _run(world)                                   # full production path
    assert read_names and set(read_names) == {"val.csv"}
    # the guard paths reject before the reader is ever invoked
    _forbid_split_read(monkeypatch)
    for bad in ("test.csv", "train.csv", "foo.csv"):
        with pytest.raises(ValueError):
            _run(world, split_csv=world.root / "splits" / bad)


def test_final_test_artifacts_never_accessed(world_result):
    # the completed production result references no final_test path anywhere
    blob = json.dumps(world_result.result, default=str)
    assert "final_test" not in blob
    # only the writer's refusal logic may even mention results/final_test
    for name in ("run_adaptivity_analysis", "analyze_model_traces",
                 "compute_a1", "compute_a2", "compute_b",
                 "build_controlled_schedule", "spearman_permutation_null",
                 "aggregate_restart_volume_cohort", "classify_model_label",
                 "classify_method_level"):
        assert "final_test" not in inspect.getsource(getattr(aa, name)), name
    assert "final_test" in inspect.getsource(aa.write_result)   # the refusal


# ============================================= 12. production result shape
def test_metadata_records_frozen_constants(world_result):
    md = world_result.result["metadata"]
    assert md["protocol_commit"] == aa.PROTOCOL_COMMIT == "0bbc550"
    assert md["split_basename"] == "val.csv"
    assert md["start_fractions"] == [0.25, 0.50, 0.75]
    assert md["controlled_reset_seeds"] == [4501, 4502, 4503]
    assert md["adaptivity_permutation_seed"] == 45
    assert md["adaptivity_random_seed"] == 46
    assert md["a1_threshold"] == 0.50
    assert md["b_threshold"] == 0.10
    assert md["checkpoint_size"] == world_result.world.spec.checkpoint_size
    assert md["checkpoint_sha256"] == \
        world_result.world.spec.checkpoint_sha256
    assert md["classifier_md5"] == world_result.world.md5


def test_production_schedule_and_trace_fields(world_result):
    res = world_result.result
    assert len(res["schedule"]) == 2 * 3          # 2 volumes x 3 restarts
    for e in res["schedule"]:
        assert e["reset_seed"] == aa.CONTROLLED_RESET_SEEDS[e["restart_id"]]
        assert e["start_fraction"] == aa.START_FRACTIONS[e["restart_id"]]
        assert e["start_pos"] == aa.compute_start_pos(e["start_fraction"], 8)
    assert len(res["per_trajectory"]) == 6
    assert {(t["volume_index"], t["restart_id"])
            for t in res["per_trajectory"]} == \
        {(v, r) for v in (0, 1) for r in (0, 1, 2)}
    for t in res["per_trajectory"]:
        # scripted policy: SELECT at the controlled start, then STOP
        assert t["action_sequence"] == [A_SELECT, A_STOP]
        assert t["selected_indices"] == [t["start_pos"]]
        assert t["first_select_index"] == t["start_pos"]
        assert t["first_select_norm"] == pytest.approx(t["start_pos"] / 7)
        assert t["reset_seed"] == \
            aa.CONTROLLED_RESET_SEEDS[t["restart_id"]]


# ==================================================== 13. frozen constants
def test_frozen_constants_exact():
    assert aa.EXPECTED_SPLIT_NAME == "val.csv"
    assert aa.PROTOCOL_COMMIT == "0bbc550"
    assert aa.START_FRACTIONS == (0.25, 0.50, 0.75)
    assert aa.CONTROLLED_RESET_SEEDS == (4501, 4502, 4503)
    assert aa.ADAPTIVITY_PERMUTATION_SEED == 45
    assert aa.N_PERMUTATIONS == 1000
    assert aa.ADAPTIVITY_RANDOM_SEED == 46
    assert aa.N_RANDOM_DRAWS == 1000
    assert aa.A1_IDENTICAL_FRACTION_THRESHOLD == 0.50
    assert aa.B_ADVANTAGE_THRESHOLD == 0.10
    assert aa.CLASSIFIER_MD5 == "76b468f6c7690f2669bb39de64f77fcd"


def test_new_seeds_distinct_from_prior_frozen_seeds():
    prior = {0, 1, 2, 3, 42, 43, 44}              # previously frozen seeds
    new = {aa.ADAPTIVITY_PERMUTATION_SEED, aa.ADAPTIVITY_RANDOM_SEED,
           *aa.CONTROLLED_RESET_SEEDS}
    assert not (prior & new)


def test_model_registry_matches_frozen_protocol():
    assert set(aa.MODEL_REGISTRY) == {"C4-S1", "C4-S2", "C4-S3"}
    s1 = aa.MODEL_REGISTRY["C4-S1"]
    assert (s1.training_seed, s1.checkpoint_episode) == (1, 3000)
    assert s1.checkpoint_path == (
        "runs/5c_level6/C4_step_high/seed1/checkpoints/agent_ep3000.pt")
    assert s1.checkpoint_size == 5376401
    assert s1.checkpoint_sha256 == (
        "7dd9c56958226430500f59d3efbb5c7498146a22a3754097f4b883ef9f5b7609")
    s2 = aa.MODEL_REGISTRY["C4-S2"]
    assert (s2.training_seed, s2.checkpoint_episode) == (2, 4500)
    assert s2.checkpoint_path == (
        "runs/5c_level6/C4_step_high/seed2/checkpoints/agent_ep4500.pt")
    assert s2.checkpoint_size == 5376401
    assert s2.checkpoint_sha256 == (
        "cdd7844517dbfaf9603e8dc8745a347a86cc059af2d05305ce32c0bb70c28d00")
    s3 = aa.MODEL_REGISTRY["C4-S3"]
    assert (s3.training_seed, s3.checkpoint_episode) == (3, 4000)
    assert s3.checkpoint_path == (
        "runs/5c_level6/C4_step_high/seed3/checkpoints/agent_ep4000.pt")
    assert s3.checkpoint_size == 5376401
    assert s3.checkpoint_sha256 == (
        "b4bc1724324a4f9e29519eb201d156763c291d2d705193223e8203677e0479ef")
    # the registry and its specs are immutable
    with pytest.raises(TypeError):
        aa.MODEL_REGISTRY["C4-S9"] = s1
    with pytest.raises(dataclasses.FrozenInstanceError):
        s1.checkpoint_size = 0


# ============================= 14. synthetic end-to-end (protocol section S)
def _fixture_a_plus_b():
    """A1 PASS + A2 PASS + B PASS: sequences differ across volumes, first
    SELECT tracks the burden peak exactly, and only the peak is selected."""
    return make_cohort(
        6, 8,
        lambda v, r: [v, 6, 7],                   # distinct per volume
        lambda v, r: [v],                         # first select = peak index
        lambda v: peaked_burden(8, v))            # peak at index v


def _fixture_b_only():
    """A1 FAIL (identical sequences) + B PASS (peak selected)."""
    return make_cohort(
        6, 8,
        lambda v, r: [6, 7],                      # identical across volumes
        lambda v, r: [v],
        lambda v: peaked_burden(8, v))


def _fixture_a_only():
    """A1 PASS + A2 PASS + B FAIL: first SELECT tracks the peak, but the
    remaining selections are low-burden slices, dragging the mean selected
    percentile below the matched-random baseline."""
    return make_cohort(
        6, 8,
        lambda v, r: [v, 6, 6, 6, 7],             # distinct per volume
        lambda v, r: [2 + v, 0, 1],               # first = peak, then low
        lambda v: peaked_burden(8, 2 + v))        # peaks at indices 2..7


def _fixture_neither():
    """A1 FAIL + A2 FAIL (constant first selects) + B FAIL (lowest slice)."""
    return make_cohort(
        6, 8,
        lambda v, r: [6, 7],
        lambda v, r: [0],                         # lowest-burden slice
        lambda v: peaked_burden(8, v))


def test_end_to_end_full_counts_adaptive_acquisition_policy():
    """Full frozen 1000 permutations / 1000 random draws (no reduced seam)."""
    traces, burdens = _fixture_a_plus_b()
    res = aa.analyze_model_traces(traces, burdens, model_id="C4-S1")
    assert res["A2"]["n_permutations"] == 1000
    assert res["A2"]["permutation_seed"] == 45
    assert res["B"]["n_random_draws"] == 1000
    assert res["B"]["random_seed"] == 46
    # A1: all pairs distinct within every stratum
    assert res["A1"]["pooled"]["n_pairs"] == 3 * 15      # C(6,2) x 3
    assert res["A1"]["pooled"]["identical_fraction"] == 0.0
    assert res["A1"]["a1_pass"] is True
    # A2: first SELECT == burden peak -> rho exactly 1 > null_p95
    assert res["A2"]["evaluable"] is True
    assert res["A2"]["observed_rho"] == pytest.approx(1.0)
    assert res["A2"]["a2_pass"] is True
    # B: only the max-burden slice selected -> advantage ~ +0.5
    assert res["B"]["evaluable"] is True
    assert res["B"]["selected_relevance_advantage"] > 0.10
    assert res["B"]["b_pass"] is True
    assert res["a_pass"] is True
    assert res["b_pass"] is True
    assert res["label"] == "ADAPTIVE_ACQUISITION_POLICY"
    assert len(res["per_volume"]) == 6


def test_end_to_end_label_content_sensitive_selection():
    traces, burdens = _fixture_b_only()
    res = aa.analyze_model_traces(traces, burdens,
                                  _n_permutations=100, _n_random_draws=50)
    assert res["A1"]["pooled"]["identical_fraction"] == 1.0
    assert res["A1"]["a1_pass"] is False
    assert res["a_pass"] is False                 # A requires A1 AND A2
    assert res["b_pass"] is True
    assert res["label"] == "CONTENT_SENSITIVE_SELECTION"


def test_end_to_end_label_state_dependent_without_relevance():
    traces, burdens = _fixture_a_only()
    res = aa.analyze_model_traces(traces, burdens,
                                  _n_permutations=100, _n_random_draws=50)
    assert res["A1"]["a1_pass"] is True
    assert res["A2"]["a2_pass"] is True
    assert res["a_pass"] is True
    # agent mean percentile (1 + 0 + 1/7) / 3 ~ 0.381 < random ~ 0.5
    assert res["B"]["selected_relevance_advantage"] < 0.10
    assert res["b_pass"] is False
    assert res["label"] == \
        "STATE_DEPENDENT_POLICY_WITHOUT_DEMONSTRATED_RELEVANCE"


def test_end_to_end_label_neither():
    traces, burdens = _fixture_neither()
    res = aa.analyze_model_traces(traces, burdens,
                                  _n_permutations=100, _n_random_draws=50)
    assert res["A1"]["a1_pass"] is False
    assert res["A2"]["evaluable"] is False        # constant first selects
    assert res["A2"]["a2_pass"] is False
    assert res["a_pass"] is False
    assert res["B"]["evaluable"] is True
    assert res["B"]["b_pass"] is False            # advantage ~ -0.5
    assert res["label"] == \
        "NO_DEMONSTRATED_ADAPTIVITY_OR_CONTENT_SENSITIVE_SELECTION"
