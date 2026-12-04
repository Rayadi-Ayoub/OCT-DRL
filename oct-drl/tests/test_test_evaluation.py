"""Phase 5C-C7 tests: dedicated TEST trajectory evaluator (pre-TEST).

Covers ``src/training/test_evaluation.py`` against the FROZEN protocol
``reports/05c_c7_final_test_protocol.md`` (commit d97dae3, sections 3A,
5-9, 9A, 10, 14): the exact-"test.csv" split guard, the frozen
three-model registry and the six-step pre-read verification order, the
validation-identical deterministic 3-restart schedule, greedy no-epsilon
semantics, the zero-select invariant, volume-as-statistical-unit
aggregation, the section 8/9 diagnostic/efficiency reporting, the
Central-1 N//2 rule, the seed-44 volume bootstrap, and output safety.

Hermetic: every fixture is synthetic — volumes (``.emb.pt``), split CSVs
named ``test.csv``/``val.csv``, hand-set classifier checkpoints, and
scripted Q-network checkpoints are written under tmp_path and exercised
through the documented test-only seams (``_model_spec_override``,
``repo_root``, ``_expected_classifier_md5``, ``_n_bootstrap``).

TEST-SPLIT SEALING: this file NEVER references, opens, hashes, or lists
the repository's real ``data/splits/test.csv`` (or any other real split
or runs/ checkpoint). The only paths named ``test.csv`` appearing here
are synthetic tmp_path paths (existent or deliberately nonexistent).

Run from repo root:
    PYTHONPATH=. ../../../tools/tools/python.exe -m pytest tests/test_test_evaluation.py -q
"""

import dataclasses
import hashlib
import inspect
import json
import math
import sys
from inspect import signature
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.models.classifier import VolumeClassifier  # noqa: E402
from src.models.dqn import QNet  # noqa: E402
from src.training import baselines  # noqa: E402
from src.training import test_evaluation as te  # noqa: E402
from src.training import validation  # noqa: E402

EMB_DIM = 512
STATE_DIM = 1042                # 512 z | 512 g | 1 pos | 1 budget | 16 hist
BUDGET_IDX = 512 + 512 + 1      # budget_left position inside the state
A_SELECT, A_STOP = 6, 7
A_MINUS1, A_PLUS1 = 2, 3
MAX_STEPS = 64                  # frozen C4_ENV_KWARGS max_steps
F0_HI = 1.0 + math.log(9.0)     # with classifier bias0=-1 -> p0 = 0.9 exactly
N_BOOT = 200                    # test-only reduced bootstrap seam

# label convention (never redefined): 0 = AMD, 1 = DME
SPECS_A = [("T0", "AMD", 0, 5, F0_HI),    # pred 0 correct
           ("T1", "DME", 1, 7, 0.0),      # pred 1 correct
           ("T2", "AMD", 0, 9, F0_HI),    # pred 0 correct
           ("T3", "DME", 1, 11, F0_HI)]   # pred 0 WRONG
DEPTHS_A = [5, 7, 9, 11]


# ---------------------------------------------------------------- builders
def _write_volume(emb_dir: Path, name: str, burdens, f0):
    """Synthetic {name}.emb.pt: per-slice burden list + feature-0 values."""
    burdens = np.asarray(burdens, dtype=np.float32)
    f0 = np.asarray(list(f0), dtype=np.float32)
    assert len(burdens) == len(f0)
    z = np.zeros((len(burdens), EMB_DIM), dtype=np.float32)
    z[:, 0] = f0
    torch.save({"emb": torch.from_numpy(z), "burden": torch.from_numpy(burdens)},
               emb_dir / f"{name}.emb.pt")


def _write_classifier(path, bias0: float = -1.0) -> Path:
    """Hand-set VolumeClassifier: logit0 = relu(mean_f0) + bias0, logit1 = 0.

    With non-negative feature-0 embeddings p0 = sigmoid(mean_f0 + bias0);
    with bias0 = -1: f0 = F0_HI -> p0 = 0.9 (pred 0), f0 = 0 -> p0 < 0.5
    (pred 1). eval() mode makes the dropout an identity.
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


def _scripted_q(actions, default: int = A_STOP) -> QNet:
    """QNet whose greedy argmax plays ``actions`` on steps 0..len-1.

    The state carries budget_left = (max_steps - t) / max_steps at index
    BUDGET_IDX, a strictly decreasing step counter. Each scripted step t
    gets a triangular ReLU bump peaked exactly at budget(t) = (64-t)/64
    (all dyadic rationals, exact in float32) driving its action's logit to
    +9; off-peak all scripted logits are -1 and ``default`` sits at 0, so
    any unscripted step plays ``default``.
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


def _write_checkpoint(repo_root: Path, rel_path: str, q: QNet,
                      spec_episode: int, stored_episode: int | None = None):
    """Synthetic agent checkpoint (schema of DQNAgent.save) + matching spec."""
    p = Path(repo_root) / rel_path
    p.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"q": q.state_dict(), "eps": 0.05, "steps": 100,
                "episode": int(spec_episode if stored_episode is None
                               else stored_episode),
                "meta": {"synthetic": True}}, p)
    data = p.read_bytes()
    spec = te.ModelSpec(model_id="SYNTH", training_seed=999,
                        checkpoint_episode=int(spec_episode),
                        checkpoint_path=rel_path,
                        checkpoint_size=len(data),
                        checkpoint_sha256=hashlib.sha256(data).hexdigest())
    return p, spec


def _build_world(root: Path, specs, actions, episode: int = 123,
                 stored_episode: int | None = None, bias0: float = -1.0,
                 burden: float = 0.2) -> SimpleNamespace:
    """Synthetic cohort + scripted checkpoint + hand-set classifier.

    specs: (name, disease, label, depth, f0_value) with constant per-slice
    feature-0, so the classifier output is schedule-independent.
    """
    root = Path(root)
    emb = root / "emb"
    emb.mkdir()
    rows = []
    for name, disease, label, depth, f0v in specs:
        _write_volume(emb, name, [burden] * depth, [f0v] * depth)
        rows.append({"name": name, "disease": disease,
                     "labeled": True, "label": label})
    test_csv = root / "test.csv"            # synthetic tmp fixture (sealed real one untouched)
    pd.DataFrame(rows).to_csv(test_csv, index=False)
    val_csv = root / "val.csv"              # identical synthetic metadata copy
    pd.DataFrame(rows).to_csv(val_csv, index=False)
    q = _scripted_q(list(actions))
    ckpt, spec = _write_checkpoint(root, f"runs/synth/agent_ep{episode:04d}.pt",
                                   q, episode, stored_episode)
    clf = _write_classifier(root / "clf.pt", bias0=bias0)
    md5 = hashlib.md5(clf.read_bytes()).hexdigest()
    return SimpleNamespace(root=root, emb_dir=emb, test_csv=test_csv,
                           val_csv=val_csv, ckpt=ckpt, spec=spec, clf=clf,
                           md5=md5, actions=list(actions),
                           depths=[s[3] for s in specs])


def _run(world, split_csv=None, **kw) -> dict:
    kw.setdefault("_n_bootstrap", N_BOOT)
    kw.setdefault("_model_spec_override", world.spec)
    kw.setdefault("_expected_classifier_md5", world.md5)
    return te.evaluate_test_model(
        "SYNTH", world.emb_dir, split_csv or world.test_csv, world.clf,
        repo_root=world.root, **kw)


def _forbid_split_read(monkeypatch):
    def boom(*a, **k):
        raise AssertionError("split read attempted before verification passed")
    monkeypatch.setattr(pd, "read_csv", boom)


@pytest.fixture(scope="module")
def world_a(tmp_path_factory):
    """4 volumes (2 AMD / 2 DME), SELECT-then-STOP policy, one wrong DME."""
    w = _build_world(tmp_path_factory.mktemp("wa"), SPECS_A, [A_SELECT])
    w.result = _run(w)
    return w


@pytest.fixture(scope="module")
def world_b(tmp_path_factory):
    """2 volumes, scripted all-STOP policy: zero-select invariant world."""
    w = _build_world(tmp_path_factory.mktemp("wb"),
                     [("S0", "AMD", 0, 4, F0_HI), ("S1", "DME", 1, 6, 0.0)],
                     [])
    w.result = _run(w)
    return w


@pytest.fixture(scope="module")
def world_c(tmp_path_factory):
    """2 volumes, scripted +1 / -1 / SELECT / STOP policy: genuine revisits."""
    w = _build_world(tmp_path_factory.mktemp("wc"),
                     [("R0", "AMD", 0, 8, F0_HI), ("R1", "DME", 1, 12, 0.0)],
                     [A_PLUS1, A_MINUS1, A_SELECT])
    w.result = _run(w)
    return w


@pytest.fixture(scope="module")
def world_d(tmp_path_factory):
    """Single-class (AMD-only) cohort: ROC-AUC must be undefined."""
    w = _build_world(tmp_path_factory.mktemp("wd"),
                     [("M0", "AMD", 0, 5, F0_HI), ("M1", "AMD", 0, 7, F0_HI)],
                     [A_SELECT])
    w.result = _run(w)
    return w


@pytest.fixture(scope="module")
def central(tmp_path_factory):
    """Central-1 fixture: ODD depth 7 (central 3), EVEN depth 8 (central 4).

    Only the true central slice disagrees with the rest of the volume, so a
    wrong index flips the prediction (teeth against off-by-one).
    """
    root = tmp_path_factory.mktemp("central")
    emb = root / "emb"
    emb.mkdir()
    f0_odd = [0.0] * 7
    f0_odd[3] = F0_HI                        # only slice 7//2 = 3 is AMD-like
    _write_volume(emb, "ODD", [0.2] * 7, f0_odd)
    f0_even = [F0_HI] * 8
    f0_even[4] = 0.0                         # only slice 8//2 = 4 is DME-like
    _write_volume(emb, "EVEN", [0.2] * 8, f0_even)
    rows = [{"name": "ODD", "disease": "AMD", "labeled": True, "label": 0},
            {"name": "EVEN", "disease": "DME", "labeled": True, "label": 1}]
    test_csv = root / "test.csv"
    pd.DataFrame(rows).to_csv(test_csv, index=False)
    clf = _write_classifier(root / "clf.pt", bias0=-1.0)
    md5 = hashlib.md5(clf.read_bytes()).hexdigest()
    res = te.evaluate_central1(emb, test_csv, clf,
                               _expected_classifier_md5=md5, _n_bootstrap=50)
    return SimpleNamespace(root=root, emb_dir=emb, test_csv=test_csv,
                           clf=clf, md5=md5, result=res)


def _ext(res) -> dict:
    return res["summary"]["diagnostic_full_denominator"]


# ================================================== 1. split basename guard
def test_split_accepts_exact_test_basename(tmp_path):
    p = te._check_test_split(tmp_path / "nested" / "deeper" / "test.csv")
    assert p.name == "test.csv"
    # near-misses are rejected by the pure string check (no filesystem use)
    for bad in ("TEST.csv", "test.csv.bak", "xtest.csv", "test2.csv"):
        with pytest.raises(ValueError):
            te._check_test_split(tmp_path / bad)


def test_rejects_val_before_read(world_a, tmp_path):
    # deliberately NONEXISTENT path: ValueError (not FileNotFoundError)
    # proves rejection happens before any read is attempted
    with pytest.raises(ValueError):
        _run(world_a, split_csv=tmp_path / "nope" / "val.csv")


def test_rejects_train_before_read(world_a, tmp_path):
    with pytest.raises(ValueError):
        _run(world_a, split_csv=tmp_path / "nope" / "train.csv")


def test_rejects_arbitrary_split_before_read(world_a, tmp_path):
    for name in ("foo.csv", "validation.csv", "test2.csv", "TEST.csv"):
        with pytest.raises(ValueError):
            _run(world_a, split_csv=tmp_path / "nope" / name)


# ====================================== 2. model identity verification order
def test_invalid_model_id_rejected(world_a, tmp_path, monkeypatch):
    _forbid_split_read(monkeypatch)
    with pytest.raises(ValueError) as exc:
        te.evaluate_test_model("C4-S9", world_a.emb_dir,
                               tmp_path / "test.csv", world_a.clf,
                               repo_root=world_a.root)
    for known in ("C4-S1", "C4-S2", "C4-S3"):
        assert known in str(exc.value)


def test_checkpoint_missing_rejected_before_split_read(world_a, monkeypatch):
    _forbid_split_read(monkeypatch)
    spec = dataclasses.replace(world_a.spec,
                               checkpoint_path="runs/synth/agent_ep9999.pt")
    with pytest.raises(FileNotFoundError):
        _run(world_a, _model_spec_override=spec)


def test_checkpoint_size_mismatch_before_split_read(world_a, monkeypatch):
    _forbid_split_read(monkeypatch)
    spec = dataclasses.replace(
        world_a.spec, checkpoint_size=world_a.spec.checkpoint_size + 1)
    with pytest.raises(RuntimeError):
        _run(world_a, _model_spec_override=spec)


def test_checkpoint_sha256_mismatch_before_split_read(world_a, monkeypatch):
    _forbid_split_read(monkeypatch)
    spec = dataclasses.replace(world_a.spec, checkpoint_sha256="0" * 64)
    with pytest.raises(RuntimeError):
        _run(world_a, _model_spec_override=spec)


def test_checkpoint_episode_mismatch_rejected_before_split_read(
        tmp_path, monkeypatch):
    """Stored checkpoint episode inconsistent with the spec -> RuntimeError."""
    world = _build_world(tmp_path, [("E0", "AMD", 0, 4, F0_HI)], [A_SELECT],
                         episode=123, stored_episode=999)
    _forbid_split_read(monkeypatch)
    with pytest.raises(RuntimeError):
        _run(world)


def test_classifier_md5_mismatch_before_split_read(world_a, monkeypatch):
    _forbid_split_read(monkeypatch)
    with pytest.raises(RuntimeError):
        _run(world_a, _expected_classifier_md5="0" * 32)


def test_valid_model_identity_allows_later_split_read(world_a, tmp_path,
                                                      monkeypatch):
    """All six checks pass -> the split read IS attempted afterwards.

    With pd.read_csv rigged to raise a sentinel, the sentinel (not a guard
    error) proves the read happens only after full identity verification.
    """
    _forbid_split_read(monkeypatch)
    with pytest.raises(AssertionError, match="split read attempted"):
        _run(world_a, split_csv=tmp_path / "test.csv")


# ================================================== 3. schedule semantics
def test_deterministic_three_restart_schedule(world_a):
    res = world_a.result
    again = _run(world_a)
    assert again == res                       # whole artifact is reproducible
    expected = validation.build_val_schedule(DEPTHS_A, val_seed=0, restarts=3)
    assert res["schedule"] == expected
    assert len(res["schedule"]) == 3 * len(DEPTHS_A)
    for i, depth in enumerate(DEPTHS_A):
        entries = [e for e in res["schedule"] if e["volume_idx"] == i]
        assert len(entries) == 3
        assert sorted(e["restart_id"] for e in entries) == [0, 1, 2]
        assert all(0 <= e["start_pos"] < depth for e in entries)


def test_schedule_equivalent_to_validation_logic_on_synthetic_metadata(world_a):
    """Same volumes under val.csv and test.csv, same seed 0 -> identical runs.

    The TEST evaluator's schedule AND per-restart traces must be exactly
    what the frozen validation harness produces on the equivalent val.csv.
    """
    agent = SimpleNamespace(q=_scripted_q(world_a.actions), device="cpu",
                            eps=0.5)
    val_res = validation.validate_agent(
        agent, world_a.emb_dir, world_a.val_csv,
        classifier=baselines._load_classifier(world_a.clf),
        val_seed=0, restarts=3, env_kwargs=dict(te.C4_ENV_KWARGS))
    test_res = world_a.result
    # same volume order, restart IDs, reset seeds, start positions
    assert test_res["schedule"] == val_res["schedule"]
    assert [(t["volume_idx"], t["restart_id"], t["reset_seed"],
             t["start_pos"]) for t in test_res["traces"]] == \
        [(t["volume_idx"], t["restart_id"], t["reset_seed"],
          t["start_pos"]) for t in val_res["traces"]]
    # identical episode semantics end-to-end
    assert test_res["traces"] == val_res["traces"]
    # validation-parity diagnostic block is mirrored exactly
    assert test_res["summary"]["diagnostic"] == \
        val_res["summary"]["diagnostic"]
    assert agent.eps == 0.5                   # validation side untouched too


def test_greedy_policy_does_not_mutate_epsilon(world_a):
    actor = te._GreedyActor(_scripted_q([]), "cpu")
    assert te._GreedyActor.__slots__ == ("q", "device")
    assert not hasattr(actor, "eps")          # no epsilon exists to mutate
    src = inspect.getsource(te.evaluate_test_model)
    assert ".eps" not in src
    # evaluation never writes back to the checkpoint file
    digest = hashlib.sha256(world_a.ckpt.read_bytes()).hexdigest()
    assert digest == world_a.spec.checkpoint_sha256
    assert world_a.ckpt.stat().st_size == world_a.spec.checkpoint_size


# ================================== 4. restart -> volume aggregation (sec 6)
def test_exactly_three_restarts_per_volume(world_a):
    res = world_a.result
    assert res["metadata"]["n_restarts"] == 3 == te.RESTARTS_PER_VOLUME
    for i, v in enumerate(res["volumes"]):
        traces = [t for t in res["traces"] if t["volume_idx"] == i]
        assert len(traces) == 3
        assert sorted(t["restart_id"] for t in traces) == [0, 1, 2]
        assert v["n_restarts"] == 3


def test_restart_probs_mean_to_one_volume_prediction(world_a):
    for v in world_a.result["volumes"]:
        traces = [t for t in world_a.result["traces"]
                  if t["volume_idx"] == v["volume_idx"]]
        probs = [t["terminal_probs"] for t in traces]
        assert all(p is not None for p in probs)
        expected = [float(np.mean([p[c] for p in probs])) for c in (0, 1)]
        assert v["mean_terminal_probs"] == pytest.approx(expected)
        assert sum(v["mean_terminal_probs"]) == pytest.approx(1.0)
        assert v["volume_pred"] == int(np.argmax(expected))
        assert v["n_valid_diagnostic_restarts"] == 3


def test_zero_select_produces_no_prediction(world_b):
    res = world_b.result
    for t in res["traces"]:
        assert t["n_selected"] == 0
        assert t["selected_indices"] == []
        assert t["termination_type"] == "truncated"   # invalid-STOP backstop
        assert t["terminal_probs"] is None
        assert t["terminal_pred"] is None             # no fabricated diagnosis
        assert t["invalid_stop_count"] == t["n_steps"] == MAX_STEPS
    for v in res["volumes"]:
        assert v["n_valid_diagnostic_restarts"] == 0
        assert v["mean_terminal_probs"] is None
        assert v["volume_pred"] is None
    diag = res["summary"]["diagnostic"]
    assert diag["diagnostic_complete"] is False
    assert diag["accuracy"] is None                   # never invented
    assert diag["accuracy_denominator"] == 0
    ext = _ext(res)
    # A1 convention: missing predictions count as INCORRECT, never dropped
    assert ext["accuracy_full_denominator"] == 0.0
    assert ext["roc_auc"] is None and ext["roc_auc_n_scored"] == 0
    assert ext["confusion_matrix"]["matrix"] == [[0, 0], [0, 0]]
    assert ext["confusion_matrix"]["n_unevaluable"] == 2
    rates = res["summary"]["protocol_rates"]
    assert rates["invalid_stop_rate"] == pytest.approx(1.0)
    assert rates["truncation_rate"] == pytest.approx(1.0)
    assert rates["stop_fraction"] == pytest.approx(0.0)


def test_volume_is_diagnostic_unit(world_a):
    res = world_a.result
    n = len(DEPTHS_A)
    assert res["metadata"]["n_volumes"] == n
    assert len(res["volumes"]) == n
    assert len(res["traces"]) == 3 * n != n
    preds = [v["volume_pred"] for v in res["volumes"]]
    assert len(preds) == n                      # ONE prediction per volume
    assert all(p in (0, 1) for p in preds)
    assert res["summary"]["diagnostic"]["n_volumes"] == n
    # bootstrap unit is the volume, not the restart
    assert res["bootstrap"]["accuracy"]["n_volumes"] == n
    assert res["bootstrap"]["resampling_unit"] == "oct_volume"


def test_diagnostic_complete_behavior(world_a, world_b):
    da = world_a.result["summary"]["diagnostic"]
    assert da["diagnostic_complete"] is True
    assert da["n_evaluable_volumes"] == da["n_volumes"] == 4
    assert da["accuracy_denominator"] == 4
    db = world_b.result["summary"]["diagnostic"]
    assert db["diagnostic_complete"] is False
    assert db["n_evaluable_volumes"] == db["accuracy_denominator"] == 0


# ==================== 5. section 8 diagnostic reporting (hand-computed)
# world A: y_true = [0,1,0,1], y_pred = [0,1,0,0]
def test_balanced_accuracy_correct(world_a):
    ext = _ext(world_a.result)
    # (amd_recall 2/2 + dme_recall 1/2) / 2
    assert ext["balanced_accuracy"] == pytest.approx(0.75)
    assert ext["accuracy_full_denominator"] == pytest.approx(0.75)


def test_AMD_DME_recalls_correct(world_a):
    """Label convention 0 = AMD, 1 = DME is preserved, never redefined."""
    vols = world_a.result["volumes"]
    assert [(v["true_label"], v["disease"]) for v in vols] == \
        [(0, "AMD"), (1, "DME"), (0, "AMD"), (1, "DME")]
    assert [v["volume_pred"] for v in vols] == [0, 1, 0, 0]
    diag = world_a.result["summary"]["diagnostic"]
    assert diag["amd_recall"] == pytest.approx(1.0)      # T0, T2 / 2
    assert diag["dme_recall"] == pytest.approx(0.5)      # T1 / {T1, T3}
    assert diag["pred_amd_count"] == 3
    assert diag["pred_dme_count"] == 1
    ext = _ext(world_a.result)
    assert ext["amd_recall_full"] == pytest.approx(1.0)
    assert ext["dme_recall_full"] == pytest.approx(0.5)


def test_specificity_correct(world_a):
    ext = _ext(world_a.result)
    # binary setting, positive = DME (1): specificity = TNR over true AMD
    assert ext["specificity"] == pytest.approx(1.0)      # 2/2 true AMD as 0
    assert ext["specificity"] == ext["amd_recall_full"]


def test_macro_f1_correct(world_a):
    ext = _ext(world_a.result)
    # AMD: tp=2 fp=1(T3) fn=0 -> 4/5; DME: tp=1 fp=0 fn=1(T3) -> 2/3
    assert ext["f1_amd"] == pytest.approx(0.8)
    assert ext["f1_dme"] == pytest.approx(2 / 3)
    assert ext["macro_f1"] == pytest.approx((0.8 + 2 / 3) / 2)


def test_roc_auc_defined_for_two_classes(world_a):
    ext = _ext(world_a.result)
    # scores p1: [0.1, sigmoid(1), 0.1, 0.1]; 2 wins + 2 ties -> 3/4
    assert ext["roc_auc"] == pytest.approx(0.75)
    assert ext["roc_auc_n_scored"] == 4


def test_roc_auc_undefined_for_one_class(world_d):
    ext = _ext(world_d.result)
    assert ext["roc_auc_n_scored"] == 2        # volumes scored, one class
    assert ext["roc_auc"] is None              # undefined -> None, no error
    assert ext["amd_recall_full"] == pytest.approx(1.0)
    assert ext["dme_recall_full"] is None      # no DME volumes: undefined


def test_confusion_matrix_correct(world_a):
    cm = _ext(world_a.result)["confusion_matrix"]
    assert cm["matrix"] == [[2, 0], [1, 1]]    # rows true, cols pred
    assert cm["n_evaluable"] == 4
    assert cm["n_unevaluable"] == 0


# ==================== 6. section 9 efficiency reporting (hand-computed)
def test_inspection_ratio_correct(world_a):
    res = world_a.result
    for t in res["traces"]:
        assert t["n_unique_visited"] == 1      # SELECT+STOP: start pos only
        assert t["inspection_ratio"] == pytest.approx(1 / DEPTHS_A[t["volume_idx"]])
    for v, d in zip(res["volumes"], DEPTHS_A):
        assert v["restart_means"]["inspection_ratio"] == pytest.approx(1 / d)
    acq = res["summary"]["acquisition"]
    expected = [1 / d for d in DEPTHS_A]
    assert acq["inspection_ratio_mean"] == pytest.approx(float(np.mean(expected)))
    assert acq["inspection_ratio_median"] == pytest.approx(float(np.median(expected)))


def test_selection_ratio_correct(world_a):
    res = world_a.result
    for t in res["traces"]:
        assert t["n_selected"] == 1
        assert t["selection_ratio"] == pytest.approx(1 / DEPTHS_A[t["volume_idx"]])
        assert t["n_steps"] == 1               # valid STOP consumes no step
        assert t["termination_type"] == "stop"
    for v, d in zip(res["volumes"], DEPTHS_A):
        assert v["restart_means"]["selection_ratio"] == pytest.approx(1 / d)
    acq = res["summary"]["acquisition"]
    expected = [1 / d for d in DEPTHS_A]
    assert acq["selection_ratio_mean"] == pytest.approx(float(np.mean(expected)))
    assert acq["selection_ratio_median"] == pytest.approx(float(np.median(expected)))
    assert res["summary"]["protocol_rates"]["stop_fraction"] == pytest.approx(1.0)


def test_revisit_fraction_correct(world_c):
    """Scripted +1 then -1: a genuine revisit iff start_pos < depth - 1."""
    res = world_c.result
    depths = dict(zip((0, 1), (8, 12)))
    exp_rev = {}
    for t in res["traces"]:
        d = depths[t["volume_idx"]]
        rev = 1 if t["start_pos"] < d - 1 else 0   # boundary clip: no revisit
        exp_rev[(t["volume_idx"], t["restart_id"])] = rev
        assert t["n_revisits"] == rev
        assert t["n_steps"] == 3               # +1, -1, SELECT; STOP free
        assert t["n_unique_visited"] == 2
        assert t["inspection_ratio"] == pytest.approx(2 / d)
        assert t["n_selected"] == 1
    assert sum(exp_rev.values()) >= 1          # fixture exercises a revisit
    # volume-level mean of per-restart fractions (n_steps = 3 each)
    for v in res["volumes"]:
        fr = [exp_rev[(v["volume_idx"], r)] / 3 for r in range(3)]
        assert v["revisit_fraction_mean"] == pytest.approx(float(np.mean(fr)))
    # pooled restart-level denominator (frozen section 9 convention)
    rates = res["summary"]["protocol_rates"]
    assert rates["revisit_rate"] == pytest.approx(
        sum(exp_rev.values()) / (3 * len(res["traces"])))
    acq = res["summary"]["acquisition"]
    vol_means = [v["revisit_fraction_mean"] for v in res["volumes"]]
    assert acq["revisit_fraction_mean_cohort_mean"] == \
        pytest.approx(float(np.mean(vol_means)))


# ================================================== 7. Central-1 (sec 10)
def test_central1_uses_N_floor_div_2_odd(central):
    v = central.result["volumes"][0]
    assert v["volume_id"] == "ODD" and v["volume_depth"] == 7
    assert v["central_index"] == 3 == 7 // 2
    # only slice 3 is AMD-like: a wrong index would predict DME
    assert v["volume_pred"] == 0
    assert v["mean_terminal_probs"][0] == pytest.approx(0.9, abs=1e-5)


def test_central1_uses_N_floor_div_2_even(central):
    v = central.result["volumes"][1]
    assert v["volume_id"] == "EVEN" and v["volume_depth"] == 8
    assert v["central_index"] == 4 == 8 // 2
    # only slice 4 is DME-like: a wrong index would predict AMD
    assert v["volume_pred"] == 1
    assert v["mean_terminal_probs"][0] == pytest.approx(
        1 / (1 + math.e), rel=1e-5)          # sigmoid(-1)
    assert central.result["metadata"]["central_index_rule"].startswith("N//2")
    diag = central.result["summary"]["diagnostic"]
    assert diag["diagnostic_complete"] is True
    assert diag["accuracy"] == pytest.approx(1.0)


# ================================================== 8. bootstrap (sec 9A)
def test_bootstrap_is_deterministic_seed44():
    assert te.BOOTSTRAP_SEED == 44
    assert te.N_BOOTSTRAP == 10000
    params = signature(te.bootstrap_volume_ci).parameters
    assert params["seed"].default == 44
    assert params["n_bootstrap"].default == 10000
    vals = [0.0, 1.0, 1.0, 0.0, 1.0, 0.0, 1.0]
    r1 = te.bootstrap_volume_ci(vals, n_bootstrap=N_BOOT)
    r2 = te.bootstrap_volume_ci(vals, n_bootstrap=N_BOOT)
    assert r1 == r2                            # fully deterministic
    assert r1["seed"] == 44 and r1["n_bootstrap"] == N_BOOT
    assert r1["resampling_unit"] == "oct_volume"
    assert r1["descriptive_only"] is True
    assert r1["ci95"][0] <= r1["estimate"] <= r1["ci95"][1]
    # undefined (NaN) resamples are excluded and counted, never invented
    rows = [[0, 0], [0, 0], [0, 0], [1, 1]]    # 1/4 class-1: NaN resamples
    out = te.bootstrap_volume_ci(rows, statistic=te._balanced_accuracy_statistic,
                                 n_bootstrap=N_BOOT)
    assert out["n_defined_resamples"] < out["n_bootstrap"]
    assert out["ci95"] is not None


def test_bootstrap_resamples_volumes_not_restarts(world_a):
    boot = world_a.result["bootstrap"]
    assert boot["bootstrap_seed"] == 44
    assert boot["resampling_unit"] == "oct_volume"
    for key in ("accuracy", "balanced_accuracy", "inspection_ratio",
                "selection_ratio"):
        assert boot[key]["n_volumes"] == 4     # NOT 3 * 4 restarts
        assert boot[key]["resampling_unit"] == "oct_volume"
        assert boot[key]["seed"] == 44
    # golden replication of the frozen stream: volume-index resampling
    vals = np.array([0.0, 1.0, 0.0, 1.0, 1.0])
    out = te.bootstrap_volume_ci(vals, n_bootstrap=50)
    rng = np.random.default_rng(44)
    idx = rng.integers(0, 5, size=(50, 5))
    stats = np.array([vals[i].mean() for i in idx])
    assert out["estimate"] == pytest.approx(float(vals.mean()))
    assert out["ci95"] == pytest.approx([float(np.percentile(stats, 2.5)),
                                         float(np.percentile(stats, 97.5))])


def test_paired_bootstrap_preserves_pairs():
    b = np.array([0.5, 0.7, 0.2, 0.9, 0.1, 0.4])
    a = b + 0.3
    out = te.bootstrap_paired_ci(a, b, n_bootstrap=500,
                                 volume_ids_a=list("ABCDEF"),
                                 volume_ids_b=list("ABCDEF"))
    # ONE shared index set: every resample difference is exactly 0.3
    assert out["estimate"] == pytest.approx(0.3)
    assert out["ci95"] == pytest.approx([0.3, 0.3])
    assert out["statistic_difference"] is True
    assert te.bootstrap_paired_ci(a, b, n_bootstrap=500) == \
        te.bootstrap_paired_ci(a, b, n_bootstrap=500)     # deterministic
    with pytest.raises(ValueError):
        te.bootstrap_paired_ci(a, b[:-1], n_bootstrap=10)  # shape mismatch
    with pytest.raises(ValueError):
        te.bootstrap_paired_ci(a, b, n_bootstrap=10,
                               volume_ids_a=list("ABCDEF"))  # one-sided IDs
    with pytest.raises(ValueError):
        te.bootstrap_paired_ci(a, b, n_bootstrap=10,       # ID mismatch
                               volume_ids_a=list("ABCDEF"),
                               volume_ids_b=list("ABCXEF"))


# ================================================== 9. output safety
def test_output_refuses_silent_overwrite(tmp_path):
    world = _build_world(tmp_path, [("O0", "AMD", 0, 5, F0_HI),
                                    ("O1", "DME", 1, 7, 0.0)], [A_SELECT])
    out = tmp_path / "result.json"
    res = _run(world, out_path=out)
    assert json.loads(out.read_text(encoding="utf-8")) == res
    with pytest.raises(FileExistsError):
        _run(world, out_path=out)              # never silently overwritten
    res2 = _run(world, out_path=out, _allow_overwrite=True)
    assert json.loads(out.read_text(encoding="utf-8")) == res2
    # the module never creates directories: missing parent -> FileNotFoundError
    with pytest.raises(FileNotFoundError):
        _run(world, out_path=tmp_path / "no_such_dir" / "result.json")
    # and it can never create results/final_test/ during the pre-TEST phase
    assert not (world.root / "results" / "final_test").exists()
    src = inspect.getsource(te)
    assert "mkdir(" not in src and "makedirs" not in src


# ============================ 10. no TEST checkpoint selection (sec 3A/7)
def test_evaluator_never_scans_for_best_checkpoint():
    # the frozen registry contains exactly the three protocol identities
    assert set(te.MODEL_REGISTRY) == {"C4-S1", "C4-S2", "C4-S3"}
    expected = {
        "C4-S1": (1, 3000,
                  "runs/5c_level6/C4_step_high/seed1/checkpoints/agent_ep3000.pt",
                  5376401,
                  "7dd9c56958226430500f59d3efbb5c7498146a22a3754097f4b883ef9f5b7609"),
        "C4-S2": (2, 4500,
                  "runs/5c_level6/C4_step_high/seed2/checkpoints/agent_ep4500.pt",
                  5376401,
                  "cdd7844517dbfaf9603e8dc8745a347a86cc059af2d05305ce32c0bb70c28d00"),
        "C4-S3": (3, 4000,
                  "runs/5c_level6/C4_step_high/seed3/checkpoints/agent_ep4000.pt",
                  5376401,
                  "b4bc1724324a4f9e29519eb201d156763c291d2d705193223e8203677e0479ef"),
    }
    for mid, (seed, ep, path, size, sha) in expected.items():
        spec = te.MODEL_REGISTRY[mid]
        assert (spec.training_seed, spec.checkpoint_episode,
                spec.checkpoint_path, spec.checkpoint_size,
                spec.checkpoint_sha256) == (seed, ep, path, size, sha)
    # registry and specs are immutable
    with pytest.raises(TypeError):
        te.MODEL_REGISTRY["C4-S4"] = te.MODEL_REGISTRY["C4-S1"]
    with pytest.raises(dataclasses.FrozenInstanceError):
        te.MODEL_REGISTRY["C4-S1"].training_seed = 99
    with pytest.raises(KeyError):
        te.MODEL_REGISTRY["C4-S4"]
    # the public API takes ONLY a model ID: no arbitrary-checkpoint path
    params = signature(te.evaluate_test_model).parameters
    assert "model_id" in params
    assert "checkpoint_path" not in params
    assert "checkpoint" not in params
    # no globbing / latest-checkpoint logic in the evaluator code body
    src = inspect.getsource(te.evaluate_test_model)
    body = src.split('"""', 2)[-1]             # strip the docstring
    code = "\n".join(l for l in body.splitlines()
                     if not l.strip().startswith("#"))
    assert "glob" not in code and "latest" not in code


# ================================================== 11. frozen constants
def test_official_test_eval_seed_default_is_zero(world_a):
    params = signature(te.evaluate_test_model).parameters
    assert params["test_eval_seed"].default == 0 == te.TEST_EVAL_SEED
    assert params["restarts"].default == 3 == te.RESTARTS_PER_VOLUME
    meta = world_a.result["metadata"]
    assert meta["test_eval_seed"] == 0
    assert meta["n_restarts"] == 3
    assert meta["split_basename"] == "test.csv"
    assert meta["env_config"] == dict(te.C4_ENV_KWARGS)
    assert world_a.result["schedule"] == \
        validation.build_val_schedule(DEPTHS_A, val_seed=0, restarts=3)
