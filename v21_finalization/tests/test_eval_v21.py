"""Tests for the V2.1 evaluation harness (src/eval_v21.py).

Hand-computed metric fixtures, frozen baseline index conventions, seed
reproducibility, trace schema conformance (frozen V2 fields + V2.1 mask
fields), unit-of-analysis discipline (Wilson n == n_volumes),
greedy-evidence-K correctness on a toy probe, matched-K draw discipline,
and the predeclared moves-only A->B->A cycle detector.
"""

# COPIED from v21_research/tests/test_eval_v21.py @ a046f819b279d83eddf74c3cdcf9c0a8e424888f into v21_finalization
# for the bounded M4 experiment (sealed pre-registration
# reports/V21_FINALIZATION_PREREGISTRATION.md section 9). The
# v21_research original is READ-ONLY; edit only this copy.
import numpy as np
import pytest
import torch

from src.agents.masked_dqn_v21 import MaskedDQNAgent
from src.eval_v21 import (
    BASELINE_SEED, RESTARTS, VAL_SEED, brier_full, brier_pred,
    build_val_schedule, central_idx, clustered_boot_ci,
    count_aba_cycles_moves_only, coverage_matched_random_k, coverage_of,
    diagnostic_metrics, ece, episode_metrics, eval_greedy_evidence_k,
    eval_matched_k_random, eval_random_k, navigation_block, per_scan_evidence,
    pooled_probs, pooled_probs_batch, run_episode_trace, run_fold_traces,
    uniform_idx, volume_predictions, wilson_ci)

# ------------------------------------------------------------ metric fixtures

def test_wilson_hand_computed():
    lo, hi = wilson_ci(3, 10)
    assert lo == pytest.approx(0.10779126740630099, abs=1e-12)
    assert hi == pytest.approx(0.6032218525388546, abs=1e-12)
    lo, hi = wilson_ci(8, 16)
    assert lo == pytest.approx(0.27999563610326017, abs=1e-12)
    assert hi == pytest.approx(0.7200043638967398, abs=1e-12)
    # k=0 edge: lower bound exactly 0
    lo, hi = wilson_ci(0, 5)
    assert lo == 0.0
    assert hi == pytest.approx(0.43448246478317476, abs=1e-12)
    # empty input -> NaN (never fabricate)
    assert np.isnan(wilson_ci(0, 0)[0])


def test_ece_hand_computed():
    # bins [0.5,0.6): |1-.55|/3; [0.6,0.7): |0-.65|/3; [0.9,1.0]: |1-.95|/3
    assert ece([0.55, 0.65, 0.95], [1, 0, 1]) == pytest.approx(
        0.45 / 3 + 0.65 / 3 + 0.05 / 3, abs=1e-12)
    # rightmost bin closed at 1.0
    assert ece([1.0], [1]) == pytest.approx(0.0, abs=1e-12)
    assert np.isnan(ece([], []))


def test_brier_hand_computed():
    assert brier_full([[0.8, 0.2]], [0]) == pytest.approx(0.08, abs=1e-12)
    assert brier_full([[0.8, 0.2]], [1]) == pytest.approx(1.28, abs=1e-12)
    assert brier_pred([0.8], [1]) == pytest.approx(0.04, abs=1e-12)
    assert brier_pred([0.8], [0]) == pytest.approx(0.64, abs=1e-12)


def test_clustered_boot_ci_seed_reproducibility():
    rng = np.random.default_rng(7)
    values = rng.random(30)
    keys = [f"v{i}" for i in range(30)]
    a = clustered_boot_ci(values, keys)
    b = clustered_boot_ci(values, keys)
    assert a == b  # fresh default_rng(44) per call -> deterministic
    # degenerate: constant statistic -> degenerate interval
    assert clustered_boot_ci([0.5, 0.5], ["a", "b"]) == [0.5, 0.5]
    # one cluster for two volumes: resampling unit is the cluster, so the
    # pair (0,1) always moves together -> constant mean 0.5
    assert clustered_boot_ci([0.0, 1.0], ["eye", "eye"]) == [0.5, 0.5]
    # two clusters: interval is non-degenerate
    lo, hi = clustered_boot_ci([0.0, 1.0], ["eye1", "eye2"])
    assert lo < 0.5 < hi


def test_paired_boot_diff_ci():
    from src.eval_v21 import paired_boot_diff_ci
    keys = [f"v{i}" for i in range(6)]
    a = [0.8, 0.6, 0.9, 0.7, 1.0, 0.5]
    b = [0.3, 0.6, 0.4, 0.7, 0.5, 0.5]
    out = paired_boot_diff_ci(a, b, keys, n_boot=200, seed=44)
    diffs = np.array(a) - np.array(b)
    assert out["mean_diff"] == pytest.approx(float(diffs.mean()))
    assert out["ci95"] == clustered_boot_ci(diffs, keys, n_boot=200, seed=44)
    assert out["n_volumes"] == 6
    assert out["ci_excludes_zero"] is True  # all diffs >= 0, most > 0
    # misaligned inputs rejected
    with pytest.raises(ValueError):
        paired_boot_diff_ci([1.0], [1.0, 2.0], ["v0"])


def test_unit_of_analysis_wilson_n_equals_n_volumes():
    # 5 volumes, 3 correct: the CI in diagnostic_metrics must be computed
    # with n = n_volumes (never n_episodes or n_bscans)
    y = [0, 0, 1, 1, 0]
    pred = [0, 1, 1, 1, 0]
    p_amd = [0.9, 0.4, 0.3, 0.2, 0.8]
    d = diagnostic_metrics(y, pred, p_amd, keys=[f"v{i}" for i in range(5)])
    assert d["n_volumes"] == 5
    assert d["n_correct"] == 4
    assert d["accuracy_wilson_ci95"] == wilson_ci(4, 5)
    assert d["unit_of_analysis"] == "volume"
    # AMD-positive convention checks
    assert d["sensitivity_amd_recall"] == pytest.approx(2 / 3)
    assert d["specificity_dme_recall"] == pytest.approx(1.0)
    assert d["confusion_matrix_labels_0amd_1dme"] == [[2, 1], [0, 2]]


# ------------------------------------------------------- baseline conventions

def test_baseline_index_conventions_hand_computed():
    assert uniform_idx(16, 1) == [8] == central_idx(16, 1)
    assert uniform_idx(16, 2) == [5, 10]   # round(linspace(0,15,4)[1:-1])
    assert central_idx(16, 2) == [7, 8]    # block centered at N//2
    assert uniform_idx(16, 4) == [3, 6, 9, 12]
    assert uniform_idx(17, 1) == [8] == central_idx(17, 1)
    assert uniform_idx(17, 2) == [5, 11]   # round([5.333, 10.667])
    assert central_idx(512, 1) == [256]    # frozen Central-1 at N=512


def test_build_val_schedule_reproducibility_and_frozen_construction():
    depths = [16, 305, 512]
    a = build_val_schedule(depths, val_seed=0, restarts=3)
    b = build_val_schedule(depths, val_seed=0, restarts=3)
    assert a == b
    # frozen construction: ONE default_rng(val_seed), reset_seed then
    # start_pos per (volume, restart), volumes outer, restarts inner
    rng = np.random.default_rng(0)
    expected = []
    for vi, d in enumerate(depths):
        for ri in range(3):
            expected.append({"volume_idx": vi, "restart_id": ri,
                             "reset_seed": int(rng.integers(0, 2**31 - 1)),
                             "start_pos": int(rng.integers(0, d))})
    assert a == expected


# ------------------------------------------------------------- trace schema
FROZEN_TRACE_FIELDS = [
    "volume_id", "true_label", "disease", "volume_idx", "volume_depth",
    "restart_id", "reset_seed", "start_pos", "action_sequence",
    "visited_indices", "selected_indices", "first_select_position",
    "stop_step", "termination_type", "terminated", "truncated",
    "truncation_forced_classification", "diagnostic_source",
    "terminal_probs", "terminal_pred", "n_steps", "n_unique_visited",
    "n_selected", "n_revisits", "inspection_ratio", "selection_ratio",
    "n_selected_per_max_steps", "invalid_stop_count", "n_mask_blocked_steps",
    "reward_component_totals", "lesion_coverage", "reward_version",
]
V21_MASK_FIELDS = ["full_mask", "action_space", "move_jumps_at_native_depth",
                   "fractional_aliases", "steps"]


def test_trace_schema_frozen_plus_mask_fields(tmpdata, probe):
    from tests.conftest import make_env
    emb_dir, csv, _ = tmpdata
    env = make_env(emb_dir, csv, cls=probe)
    agent = MaskedDQNAgent(seed=0)
    entry = {"volume_idx": 0, "restart_id": 0, "reset_seed": 123,
             "start_pos": 3}
    t = run_episode_trace(env, agent, entry,
                          meta={"config": "X", "seed": 0, "fold": 0})
    for f in FROZEN_TRACE_FIELDS + V21_MASK_FIELDS:
        assert f in t, f"missing trace field {f}"
    assert t["config"] == "X" and t["seed"] == 0 and t["fold"] == 0
    # per-step mask fields: one mask per executed action, taken BEFORE it
    assert len(t["steps"]) == len(t["action_sequence"])
    for s, a in zip(t["steps"], t["action_sequence"]):
        assert len(s["action_mask"]) == 8
        assert all(isinstance(b, bool) for b in s["action_mask"])
        # enforced masking: the executed action was allowed
        assert s["action_mask"][a] is True
        assert s["pos"] == int(s["pos"])
    # terminated episode ends in STOP; probs present (STOP or forced)
    assert t["terminal_probs"] is not None
    assert len(t["terminal_probs"]) == 2
    assert abs(sum(t["terminal_probs"]) - 1.0) < 1e-6
    # reward component totals reconcile with the per-step rewards
    total_from_steps = sum(s["reward"] for s in t["steps"])
    total_from_comps = sum(t["reward_component_totals"].values())
    assert total_from_steps == pytest.approx(total_from_comps, abs=1e-6)
    # V2.1 action semantics fields
    assert t["action_space"] == "fractional_v21"
    assert t["full_mask"] is True
    assert len(t["move_jumps_at_native_depth"]) == 6


def test_run_fold_traces_schedule_and_determinism(tmpdata, probe):
    from tests.conftest import make_env
    emb_dir, csv, _ = tmpdata
    env = make_env(emb_dir, csv, cls=probe)
    agent = MaskedDQNAgent(seed=0)
    traces = run_fold_traces(env, agent, val_seed=VAL_SEED,
                             restarts=RESTARTS)
    assert len(traces) == 2 * RESTARTS  # 2 labeled volumes in tmpdata
    assert [(t["volume_idx"], t["restart_id"]) for t in traces] == \
        sorted((t["volume_idx"], t["restart_id"]) for t in traces)
    # full-mask structural zeros on the raw traces
    assert all(t["invalid_stop_count"] == 0 for t in traces)
    for t in traces:
        n_sel_actions = sum(1 for a in t["action_sequence"] if a == 6)
        assert n_sel_actions == t["n_selected"]  # zero executed duplicates


def test_traces_deterministic_given_checkpoint(tmpdata, probe, tmp_path):
    """Greedy masked evaluation is fully determined by (checkpoint weights,
    schedule): two agents loading the same checkpoint produce identical
    traces."""
    from tests.conftest import make_env
    emb_dir, csv, _ = tmpdata
    torch.manual_seed(0)
    agent = MaskedDQNAgent(seed=0)
    ckpt = tmp_path / "agent.pt"
    agent.save(str(ckpt), episode=0, meta={"synthetic": True})

    def run():
        env = make_env(emb_dir, csv, cls=probe)
        a = MaskedDQNAgent(seed=1)  # seed must NOT matter post-load
        a.load(str(ckpt))
        return run_fold_traces(env, a, val_seed=0, restarts=2)

    t1, t2 = run(), run()
    for a, b in zip(t1, t2):
        assert a["action_sequence"] == b["action_sequence"]
        assert a["terminal_probs"] == pytest.approx(b["terminal_probs"])
        assert a["visited_indices"] == b["visited_indices"]


# -------------------------------------------------- volume/episode conventions

def _fake_trace(volume_idx, restart_id, probs, label=0, vid="V"):
    return {"volume_idx": volume_idx, "restart_id": restart_id,
            "volume_id": vid, "disease": "AMD", "true_label": label,
            "volume_depth": 16, "terminal_probs": probs,
            "terminal_pred": int(np.argmax(probs)),
            "lesion_coverage": 0.5, "n_selected": 2, "n_unique_visited": 5,
            "termination_type": "stop"}


def test_volume_predictions_restart_meaned_argmax():
    traces = [_fake_trace(0, 0, [0.8, 0.2]), _fake_trace(0, 1, [0.6, 0.4]),
              _fake_trace(0, 2, [0.4, 0.6])]
    vols = volume_predictions(traces)
    assert len(vols) == 1
    v = vols[0]
    assert v["mean_terminal_probs"] == pytest.approx([0.6, 0.4])
    assert v["volume_pred"] == 0           # restart-MEANED argmax (headline)
    assert v["correct"] is True
    ep = episode_metrics(traces)
    assert ep["accuracy_episodes"] == pytest.approx(2 / 3)  # C5 secondary
    assert ep["n_episodes"] == 3


# ----------------------------------------------------------- A->B->A detector

def test_aba_detector_hand_computed():
    A_MOVE0, A_MOVE1, A_SELECT, A_STOP = 0, 1, 6, 7
    # plain 2-move reversal x->y->x
    assert count_aba_cycles_moves_only(
        [A_MOVE0, A_MOVE1], [9, 5], 5) == 1
    # SELECT between the moves does not break the moves-only stream
    assert count_aba_cycles_moves_only(
        [A_MOVE0, A_SELECT, A_MOVE1], [9, 9, 5], 5) == 1
    # legacy no-op move inside a reversal still counts (collapse dups,
    # window of 3 movement actions)
    assert count_aba_cycles_moves_only(
        [A_MOVE0, A_MOVE0, A_MOVE1], [9, 9, 5], 5) == 1
    # A->B->C->A is NOT an A->B->A cycle
    assert count_aba_cycles_moves_only(
        [A_MOVE0, A_MOVE0, A_MOVE1], [9, 2, 5], 5) == 0
    # no movement -> no cycles
    assert count_aba_cycles_moves_only([A_SELECT, A_STOP], [5, 5], 5) == 0
    # two disjoint reversals count twice
    assert count_aba_cycles_moves_only(
        [A_MOVE0, A_MOVE1, A_MOVE0, A_MOVE1], [9, 5, 9, 5], 5) == 3


# --------------------------------------------------- structural zero checks

def _nav_trace(dup_select=False, invalid_stop=0):
    acts = [0, 6, 6, 7] if dup_select else [0, 6, 7]
    sel = [9]
    steps = [{"pos": p} for p in ([9, 9, 9, 9] if dup_select else [9, 9, 9])]
    return {"volume_id": "V", "true_label": 0, "terminal_pred": 0,
            "volume_depth": 16, "n_selected": len(sel),
            "selected_indices": sel, "action_sequence": acts,
            "steps": steps, "start_pos": 5, "n_steps": len(acts),
            "n_unique_visited": 2, "n_revisits": 0,
            "termination_type": "stop", "truncated": False, "stop_step": 3,
            "invalid_stop_count": invalid_stop, "n_mask_blocked_steps": 0,
            "lesion_coverage": 0.5}


def test_navigation_structural_zero_enforcement():
    import numpy as _np
    embs = {"V": {"emb": _np.zeros((16, 512)), "burden": _np.ones(16),
                  "n": 16, "b_total": 16.0, "label": 0, "env_idx": 0}}
    # masked config, clean trace: verified flags set
    nav = navigation_block([_nav_trace()], embs, masked_config=True)
    sc = nav["structural_zero_checks"]
    assert sc["duplicate_select_structurally_zero_verified"] is True
    assert sc["invalid_stop_structurally_zero_verified"] is True
    # masked config with a duplicate SELECT = implementation failure
    with pytest.raises(AssertionError, match="IMPLEMENTATION FAILURE"):
        navigation_block([_nav_trace(dup_select=True)], embs,
                         masked_config=True)
    with pytest.raises(AssertionError, match="IMPLEMENTATION FAILURE"):
        navigation_block([_nav_trace(invalid_stop=1)], embs,
                         masked_config=True)
    # legacy arm: measured, not raised
    nav = navigation_block([_nav_trace(dup_select=True)], embs,
                           masked_config=False)
    assert nav["structural_zero_checks"]["duplicate_select_total"] == 1


# -------------------------------------------------------- greedy-evidence-K

def test_per_scan_evidence_hand_computed(probe):
    # AxisProbe: logits [s, -s], s = z[:, 0]; label 0
    z = np.zeros((4, 512), dtype=np.float32)
    z[:, 0] = [0.5, -1.0, 2.0, 0.1]
    ev = per_scan_evidence(probe, z, true_label=0)
    expected = [0.37988549, -1.43378083, 0.67499725, 0.09500831]
    assert ev == pytest.approx(expected, abs=1e-6)
    assert list(np.argsort(-ev, kind="stable")) == [2, 0, 3, 1]


def test_greedy_evidence_k_toy_correctness(probe):
    # volume label 0, z0 = [0.5, -1.0, 2.0, 0.1]; DRL arm selected K=2 in
    # both restarts -> evidence top-2 = scans [2, 0]; pooled s = 1.25 ->
    # p_AMD = 1/(1+e^-2.5) = 0.9241418
    emb = np.zeros((4, 512), dtype=np.float32)
    emb[:, 0] = [0.5, -1.0, 2.0, 0.1]
    burden = np.zeros(4, dtype=np.float32)
    vols_by_id = {"V": {"emb": emb, "burden": burden, "n": 4,
                        "b_total": 0.0, "label": 0, "env_idx": 0}}
    traces = [{"volume_idx": 0, "restart_id": r, "volume_id": "V",
               "n_selected": 2} for r in range(3)]
    rows = eval_greedy_evidence_k(probe, vols_by_id, traces, fold=0)
    assert len(rows) == 1
    r = rows[0]
    assert r["score_p_amd"] == pytest.approx(0.9241418199787566, abs=1e-6)
    assert r["pred"] == 0 and r["correct"] == 1.0
    assert r["n_selected"] == 2.0
    assert np.isnan(r["coverage"])  # B_v == 0 -> undefined, never fabricated


# ------------------------------------------------------- matched-K discipline

def _mk_traces(n=5, k=2, m=3):
    return [{"volume_idx": 0, "restart_id": 0, "volume_id": "V",
             "volume_depth": n, "n_selected": k, "n_unique_visited": m,
             "selected_indices": [0, 1]}]


def test_matched_k_random_draw_stream_discipline(probe):
    # Replicate the documented stream: fresh default_rng(42), per restart the
    # K-draw (1000x) then NOTHING else consumed (accuracy evaluator; the
    # coverage evaluator separately keeps the A2+A3 discipline).
    emb = np.zeros((5, 512), dtype=np.float32)
    emb[:, 0] = [1.0, 0.5, -0.5, 0.2, -1.0]
    vols_by_id = {"V": {"emb": emb, "burden": np.zeros(5),
                        "n": 5, "b_total": 0.0, "label": 0,
                        "env_idx": 0}}
    rows = eval_matched_k_random(probe, vols_by_id, _mk_traces(), fold=0)
    rng = np.random.default_rng(BASELINE_SEED)
    expected_draws = np.stack([rng.choice(5, size=2, replace=False)
                               for _ in range(1000)])
    pooled = emb[expected_draws].mean(axis=1)[:, 0]   # AxisProbe reads dim 0
    p0 = 1.0 / (1.0 + np.exp(-2.0 * pooled))
    assert rows[0]["score_p_amd"] == pytest.approx(float(p0.mean()),
                                                   abs=1e-9)
    assert rows[0]["correct"] == pytest.approx(
        float((p0 >= 0.5).astype(float).mean()), abs=1e-9)
    # reproducible: fresh run gives identical numbers
    rows2 = eval_matched_k_random(probe, vols_by_id, _mk_traces(), fold=0)
    assert rows2[0]["score_p_amd"] == rows[0]["score_p_amd"]


def test_coverage_matched_random_k_a2_a3_stream():
    # frozen stream discipline: A2 draw (K=n_selected) then A3 draw
    # (M=n_unique_visited) CONSUMED AND DISCARDED, per restart, one rng(42).
    burden = np.array([1.0, 0.0, 1.0, 0.0, 0.0])
    embs = {"V": {"emb": np.zeros((5, 512)), "burden": burden, "n": 5,
                  "b_total": 2.0, "label": 0, "env_idx": 0}}
    traces = _mk_traces(n=5, k=2, m=3)
    out = coverage_matched_random_k(traces, embs, seed=42, draws=4)
    # hand-replicate the stream
    rng = np.random.default_rng(42)
    draws = np.stack([rng.choice(5, size=2, replace=False) for _ in range(4)])
    for _ in range(4):
        rng.choice(5, size=3, replace=False)  # A3 discard
    expected = np.minimum(1.0, burden[draws].sum(axis=1) / 2.0).mean()
    v = out["per_volume"][0]
    assert v["random_k_coverage_mean"] == pytest.approx(expected, abs=1e-12)
    # DRL coverage: selected [0,1] -> burden 1.0 of 2.0 -> 0.5
    assert v["coverage_mean"] == pytest.approx(0.5)
    assert v["paired_diff"] == pytest.approx(0.5 - expected)
    # after one volume x one restart x 4 draws the stream position must be
    # exactly 4*A2 + 4*A3 draws in; the next A2 of a second volume differs
    # from a fresh-stream first draw (stream not reset)
    traces2 = traces + [{"volume_idx": 1, "restart_id": 0, "volume_id": "W",
                         "volume_depth": 5, "n_selected": 2,
                         "n_unique_visited": 3, "selected_indices": [2, 3]}]
    embs["W"] = {"emb": np.zeros((5, 512)), "burden": burden, "n": 5,
                 "b_total": 2.0, "label": 0, "env_idx": 1}
    out2 = coverage_matched_random_k(traces2, embs, seed=42, draws=4)
    assert out2["per_volume"][1]["random_k_coverage_mean"] != \
        pytest.approx(expected, abs=1e-12)  # stream advanced, not reset


def test_coverage_of_conventions():
    burden = np.array([1.0, 2.0, 0.0])
    assert np.isnan(coverage_of(burden, 0.0, [0]))     # B_v==0 undefined
    assert coverage_of(burden, 3.0, []) == 0.0         # empty selection
    assert coverage_of(burden, 3.0, [0, 1]) == 1.0
    assert coverage_of(burden, 3.0, [0]) == pytest.approx(1 / 3)


# ---------------------------------------------------------------- random-K

def test_random_k_frozen_stream_and_draw_expectation(probe):
    emb = np.zeros((4, 512), dtype=np.float32)
    emb[:, 0] = [1.0, -1.0, 0.5, -0.5]
    vols = [{"volume_id": "V", "emb": {"emb": emb, "burden": np.zeros(4),
                                       "n": 4, "b_total": 0.0, "label": 0,
                                       "env_idx": 0}}]
    rows = eval_random_k(probe, vols, fold=0, ks=(1, 2), seed=42, draws=10)
    rng = np.random.default_rng(42)
    d1 = np.stack([rng.choice(4, size=1, replace=False) for _ in range(10)])
    d2 = np.stack([rng.choice(4, size=2, replace=False) for _ in range(10)])
    p1 = 1.0 / (1.0 + np.exp(-2.0 * emb[d1].mean(axis=1)[:, 0]))
    p2 = 1.0 / (1.0 + np.exp(-2.0 * emb[d2].mean(axis=1)[:, 0]))
    assert rows[0]["score_p_amd"] == pytest.approx(float(p1.mean()), abs=1e-9)
    assert rows[1]["score_p_amd"] == pytest.approx(float(p2.mean()), abs=1e-9)
    # correct = per-draw argmax correctness mean (frozen convention)
    assert rows[0]["correct"] == pytest.approx(
        float((p1 >= 0.5).astype(float).mean()), abs=1e-9)


# ------------------------------------------------------------- pooled probs

def test_pooled_probs_matches_env_terminal_path(tmpdata, probe):
    emb_dir, _, z = tmpdata
    # AxisProbe on mean-pooled coord 0 of scans [8] (s=1.0)
    probs = pooled_probs(probe, z, [8])
    assert probs[0] == pytest.approx(1.0 / (1.0 + np.exp(-2.0)), abs=1e-6)
    assert pooled_probs(probe, z, []) is None
    # batch path == row-wise path
    pooled = np.stack([z[[8]].mean(0), z[[9]].mean(0)])
    batch = pooled_probs_batch(probe, pooled)
    assert batch[0, 0] == pytest.approx(probs[0], abs=1e-6)
    assert batch.shape == (2, 2)
