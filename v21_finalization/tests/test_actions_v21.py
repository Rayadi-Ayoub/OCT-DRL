"""V2.1 fractional action space tests (protocol G1/G2, F1).

Pins: the N=512 jump identity {-32,+32,-8,+8,-1,+1}; the full jump
conversion table at N in {17,19,25,31,61,73,305,350,512}; zero-rounding
masks at short N; boundary clipping; alias detection (aliasing is ALLOWED
but must be reported).

The expected table below is computed with round-half-away-from-zero of
frac*(N-1), independently re-derived in test_jump_conversion_table.
"""

# COPIED from v21_research/tests/test_actions_v21.py @ a046f819b279d83eddf74c3cdcf9c0a8e424888f into v21_finalization
# for the bounded M4 experiment (sealed pre-registration
# reports/V21_FINALIZATION_PREREGISTRATION.md section 9). The
# v21_research original is READ-ONLY; edit only this copy.
import math

import numpy as np
import pytest

from src.env.oct_navigation_env_v21 import (
    FRAC_ACTIONS, OCTNavigationEnvV21, frac_jump)

from conftest import write_split, write_volume

# (N, [jumps for -1/16, +1/16, -1/64, +1/64, -1, +1]) — pinned expectations
JUMP_TABLE = {
    17: [-1, 1, 0, 0, -1, 1],
    19: [-1, 1, 0, 0, -1, 1],
    25: [-2, 2, 0, 0, -1, 1],
    31: [-2, 2, 0, 0, -1, 1],
    61: [-4, 4, -1, 1, -1, 1],
    73: [-5, 5, -1, 1, -1, 1],
    305: [-19, 19, -5, 5, -1, 1],
    350: [-22, 22, -5, 5, -1, 1],
    512: [-32, 32, -8, 8, -1, 1],
}


def independent_jump(frac: float, n: int) -> int:
    """Independent re-derivation: round half away from zero of frac*(N-1)."""
    x = frac * (n - 1)
    return int(math.copysign(math.floor(abs(x) + 0.5), x)) if x else 0


def env_at_depth(tmp_path, n: int, pos: int = 0, **kw):
    emb_dir = tmp_path / f"emb{n}"
    emb_dir.mkdir(exist_ok=True)
    write_volume(emb_dir, "VOL", n_slices=n)
    csv = write_split(tmp_path / f"split{n}.csv", [("VOL", "AMD", 0)])
    env = OCTNavigationEnvV21(emb_dir, csv, random_start=False, **kw)
    env.reset(seed=0, options={"volume_idx": 0, "start_pos": pos})
    assert env.n == n
    return env


def test_jump_identity_n512(tmp_path):
    """G1: at N=512 the jump set equals {-32,+32,-8,+8,-1,+1} EXACTLY."""
    env = env_at_depth(tmp_path, 512)
    jumps = env.move_jumps()
    assert jumps == [-32, 32, -8, 8, -1, 1]          # order pinned
    assert set(jumps) == {-32, +32, -8, +8, -1, +1}  # set identity
    assert len(set(jumps)) == 6                      # no aliasing at N=512


@pytest.mark.parametrize("n", sorted(JUMP_TABLE))
def test_jump_conversion_table(tmp_path, n):
    """Pinned conversion table at N in {17,19,25,31,61,73,305,350,512}."""
    env = env_at_depth(tmp_path, n)
    assert env.move_jumps() == JUMP_TABLE[n]
    # and each entry matches the independent re-derivation
    for i, frac in enumerate(FRAC_ACTIONS):
        assert env._jump(i) == independent_jump(frac, n)
        assert frac_jump(frac, n) == independent_jump(frac, n)


def test_zero_rounding_masked_at_short_n(tmp_path):
    """Fractional jumps rounding to 0 are MASKED at that N (never clamped
    to magnitude 1): +-1/64 rounds to 0 for all N <= 33 (e.g. N=17)."""
    env = env_at_depth(tmp_path, 17, pos=8)
    assert env._jump(2) == 0 and env._jump(3) == 0   # -1/64, +1/64
    mask = env.action_mask()
    assert not mask[2] and not mask[3]
    # +-1/16 (jump +-1) and absolute +-1 remain available
    assert mask[0] and mask[1] and mask[4] and mask[5]
    # N=61: +-1/64 rounds to +-1 -> available again
    env61 = env_at_depth(tmp_path, 61, pos=30)
    assert env61.action_mask()[2] and env61.action_mask()[3]


def test_boundary_clipping_masks_noops(tmp_path):
    """Movement whose clipped landing equals the current position is masked
    (boundary no-ops); landings stay inside [0, N-1]."""
    env = env_at_depth(tmp_path, 512, pos=0)
    mask = env.action_mask()
    # at pos 0 every negative move clips to 0 == pos -> masked
    assert not mask[0] and not mask[2] and not mask[4]
    assert mask[1] and mask[3] and mask[5]           # positive moves fine
    env = env_at_depth(tmp_path, 512, pos=511)
    mask = env.action_mask()
    assert not mask[1] and not mask[3] and not mask[5]
    assert mask[0] and mask[2] and mask[4]
    # landing is always clipped into [0, N-1]
    for pos in (0, 1, 510, 511):
        env = env_at_depth(tmp_path, 512, pos=pos)
        for a in range(6):
            assert 0 <= env._landing(a) < 512


def test_alias_detection_reported_allowed(tmp_path):
    """Aliasing (two movement actions mapping to the same jump) is ALLOWED
    per protocol but must be reported via fractional_aliases()."""
    # N=17: -1/16 -> -1 aliases with absolute -1; +1/16 -> +1 with +1;
    # the zero-rounded +-1/64 pair aliases at jump 0.
    env = env_at_depth(tmp_path, 17, pos=8)
    aliases = env.fractional_aliases()
    assert aliases == {-1: [0, 4], 1: [1, 5], 0: [2, 3]}
    # N=512: no aliases
    assert env_at_depth(tmp_path, 512).fractional_aliases() == {}
    # N=61: +-1/64 -> +-1 alias with absolute +-1
    env61 = env_at_depth(tmp_path, 61, pos=30)
    assert env61.fractional_aliases() == {-1: [2, 4], 1: [3, 5]}


def test_legacy_mode_absolute_actions(tmp_path):
    """M0 reference: fractional=False reproduces the V2 absolute action
    table {-32,-8,-1,+1,+8,+32} in the frozen V2 order."""
    env = env_at_depth(tmp_path, 512, fractional=False, full_mask=False,
                       state_sel=False, legacy_penalties=True,
                       phi_terminal_zero=False)
    assert env.move_jumps() == [-32, -8, -1, 1, 8, 32]
    assert env.action_names == ("-32", "-8", "-1", "+1", "+8", "+32",
                                "SELECT", "STOP")
