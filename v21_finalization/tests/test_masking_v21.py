"""V2.1 full validity masking tests (protocol G1, F2).

Mask rules (full_mask=True, enforced): SELECT masked iff current position
already selected; STOP masked iff k == 0; movement masked iff its clipped
landing equals the current position (covers boundary no-ops and fractional
zero-rounding). Executed duplicate SELECTs and invalid STOPs are
STRUCTURALLY IMPOSSIBLE — step() raises MaskedActionError — verified over
200 random masked rollouts across native depths.
"""

# COPIED from v21_research/tests/test_masking_v21.py @ a046f819b279d83eddf74c3cdcf9c0a8e424888f into v21_finalization
# for the bounded M4 experiment (sealed pre-registration
# reports/V21_FINALIZATION_PREREGISTRATION.md section 9). The
# v21_research original is READ-ONLY; edit only this copy.
import numpy as np
import pytest

from src.env.oct_navigation_env_v21 import (
    MaskedActionError, OCTNavigationEnvV21)

from conftest import A_SELECT, A_STOP, make_env, write_split, write_volume


def test_stop_masked_iff_no_selections(tmpdata):
    emb_dir, csv, z = tmpdata
    env = make_env(emb_dir, csv)
    assert not env.action_mask()[A_STOP]          # k == 0 -> STOP masked
    env.step(A_SELECT)
    assert env.action_mask()[A_STOP]              # k == 1 -> available


def test_select_masked_iff_already_selected(tmpdata):
    emb_dir, csv, z = tmpdata
    env = make_env(emb_dir, csv)
    assert env.action_mask()[A_SELECT]
    env.step(A_SELECT)
    assert not env.action_mask()[A_SELECT]        # duplicate -> masked
    env.step(1)                                   # +1/16 -> new position
    assert env.action_mask()[A_SELECT]


def test_masked_actions_raise_not_penalize(tmpdata):
    """Enforcement: the R12.1 env has NO duplicate-SELECT / invalid-STOP
    penalty branches — masked actions are refused by raising."""
    emb_dir, csv, z = tmpdata
    env = make_env(emb_dir, csv)
    with pytest.raises(MaskedActionError):
        env.step(A_STOP)                          # invalid STOP (k == 0)
    env.step(A_SELECT)
    with pytest.raises(MaskedActionError):
        env.step(A_SELECT)                        # duplicate SELECT
    # the refused actions left no trace: no budget consumed, no trace entry
    assert env.t == 1
    assert len(env.reward_history) == 1
    # a boundary no-op move raises too (pos 8, n 16: move to boundary first)
    env.pos = 0
    with pytest.raises(MaskedActionError):
        env.step(4)                               # -1 clips to 0 == pos


def test_mask_is_enforced_identically_in_info_and_reset(tmpdata):
    emb_dir, csv, z = tmpdata
    env = make_env(emb_dir, csv)
    _, info = env.reset(seed=0, options={"volume_idx": 0})
    assert np.array_equal(info["action_mask"], env.action_mask())
    _, _, _, _, info = env.step(A_SELECT)
    assert np.array_equal(info["action_mask"], env.action_mask())
    assert not info["action_mask"][A_SELECT]


def _rollout_env(tmp_path, depths):
    emb_dir = tmp_path / "rollout_emb"
    emb_dir.mkdir()
    specs = []
    for i, n in enumerate(depths):
        name = f"VOL{i:02d}"
        burden = np.zeros(n, dtype=np.float32)
        burden[:: max(1, n // 4)] = 0.5           # some burden everywhere
        write_volume(emb_dir, name, burden=burden, seed=i, n_slices=n)
        specs.append((name, "AMD" if i % 2 == 0 else "DME", i % 2))
    csv = write_split(tmp_path / "rollout_split.csv", specs)
    return OCTNavigationEnvV21(emb_dir, csv, random_start=True)


def test_no_duplicate_select_or_invalid_stop_in_200_masked_rollouts(tmp_path):
    """G1 hard structural property: 200 random masked-policy episodes across
    native depths {17,25,61,305,350,512} -> zero executed duplicate SELECTs,
    zero invalid STOPs, every executed action unmasked at execution time."""
    depths = [17, 25, 61, 305, 350, 512]
    env = _rollout_env(tmp_path, depths)
    rng = np.random.default_rng(20261026)
    n_episodes = 200
    n_stop = n_trunc = 0
    seen_depths = set()
    for ep in range(n_episodes):
        _, info = env.reset(seed=int(rng.integers(0, 2**31 - 1)))
        seen_depths.add(env.n)
        while True:
            mask = env.action_mask()
            allowed = np.flatnonzero(mask)
            assert len(allowed) > 0               # never dead-ended
            a = int(allowed[rng.integers(len(allowed))])
            assert mask[a]                        # executed action unmasked
            _, _, term, trunc, _ = env.step(a)    # must not raise
            if term or trunc:
                break
        log = env.episode_log()
        assert not any(s.get("note") == "duplicate_select"
                       for s in log["steps"])
        assert not any(s.get("note") == "invalid_stop_empty_selection"
                       for s in log["steps"])
        assert not any(s.get("note") == "boundary_clip"
                       for s in log["steps"])
        # selected positions are unique by construction
        assert len(set(log["selected_indices"])) == len(log["selected_indices"])
        assert log["terminated"] != log["truncated"]
        n_stop += log["terminated"]
        n_trunc += log["truncated"]
    assert seen_depths == set(depths)             # all depths exercised
    assert n_stop + n_trunc == n_episodes
    assert n_stop > 0                             # STOP path exercised
    # (truncation is near-impossible under a random masked policy — STOP is
    # allowed as soon as k>=1 — so the truncation path is pinned
    # deterministically in test_reward_v21.py instead)


def test_legacy_mode_penalties_reachable_and_mask_advisory(tmpdata):
    """M0 reference (full_mask=False, legacy_penalties=True): the V2 penalty
    branches stay reachable and the reversal-only mask is advisory (step
    executes masked actions), exactly the frozen V2 semantics."""
    emb_dir, csv, z = tmpdata
    env = make_env(emb_dir, csv, full_mask=False, state_sel=False,
                   legacy_penalties=True, phi_terminal_zero=False)
    # invalid STOP: penalized, not refused, does not terminate
    _, r, term, trunc, info = env.step(A_STOP)
    assert not term and not trunc and info["invalid_stop"]
    assert r == pytest.approx(-(env.invalid_pen + env.step_cost))
    # duplicate SELECT: flat V1/V2 penalty branch
    env.step(A_SELECT)
    _, r, term, _, _ = env.step(A_SELECT)
    assert not term
    assert r == pytest.approx(-(env.revisit_pen + env.step_cost))
    assert env.reward_history[-1]["note"] == "duplicate_select"
    # reversal-only mask: only immediate-reversal movements are masked.
    # At N=16, -1/16 and -1 alias (both land on prev_pos) -> both masked.
    env.step(1)                                   # +1/16 -> pos+1 (n=16)
    mask = env.action_mask()
    assert not mask[0] and not mask[4]            # both land on prev_pos
    assert mask.sum() == 6                        # SELECT/STOP never masked
    # advisory: a masked action still executes (V2 semantics)
    p0 = env.pos
    _, r, *_ = env.step(0)                        # ignored mask: still runs
    assert env.pos == p0 - 1


def test_legacy_requires_penalties(tmpdata):
    emb_dir, csv, z = tmpdata
    with pytest.raises(ValueError):
        OCTNavigationEnvV21(emb_dir, csv, full_mask=False,
                            legacy_penalties=False)
