"""Protected-path write guard (protocol: frozen repo, neh_external_validation,
v21_planning and v21_research are READ-ONLY).

The session-scoped autouse fixture in conftest.py snapshots (size, mtime) of
every file under the protected trees at session start; this test (named to
sort last) re-snapshots and asserts byte-for-byte stat equality — nothing
the suite ran wrote outside v21_finalization. A direct spot check that the
v21 modules' path guards refuse protected writes is included.
"""

# COPIED from v21_research/tests/test_z_protected_paths.py @ a046f819b279d83eddf74c3cdcf9c0a8e424888f into v21_finalization
# for the bounded M4 experiment (sealed pre-registration
# reports/V21_FINALIZATION_PREREGISTRATION.md section 9). The
# v21_research original is READ-ONLY; edit only this copy.
from pathlib import Path

import pytest

import conftest
from conftest import (PROTECTED_TREES, snapshot_tree)


def test_protected_trees_unmodified():
    snap0 = conftest.PROTECTED_SNAPSHOT
    assert snap0, "session snapshot missing"
    for root_str, snap in snap0.items():
        now = snapshot_tree(Path(root_str))
        assert now == snap, f"protected tree modified: {root_str}: " + \
            str({k: (snap.get(k), now.get(k))
                 for k in set(snap) | set(now) if snap.get(k) != now.get(k)})


def test_fold_probe_output_guard_refuses_protected_paths():
    from src.probes.fold_probe import _guard_out
    from conftest import V21_ROOT
    for tree in PROTECTED_TREES:
        with pytest.raises(ValueError):
            _guard_out(tree / "evil.pt", V21_ROOT)


def test_env_writes_nothing(tmpdata):
    """The env itself performs no filesystem writes at all."""
    import os
    from conftest import make_env, A_SELECT, A_STOP
    emb_dir, csv, z = tmpdata
    before = {str(p): p.stat().st_mtime_ns for p in emb_dir.iterdir()}
    env = make_env(emb_dir, csv)
    env.step(A_SELECT)
    env.step(A_STOP)
    env.episode_log()
    after = {str(p): p.stat().st_mtime_ns for p in emb_dir.iterdir()}
    assert before == after
