"""Shared pytest fixtures for the V2.1 suite (protocol gates G1/G2).

Synthetic embeddings + seeded stub probes, deterministic, hermetic, fast —
mirrors the frozen repo's tests/test_env_v2.py style. Also snapshots the
protected trees (frozen oct-drl repo, neh_external_validation, v21_planning,
v21_research) at session start so test_z_protected_paths.py can assert no
test wrote outside v21_finalization.

v21_finalization adaptation: v21_research is added to PROTECTED_TREES (the
M4 workspace rules declare it read-only; Phase-1 data inputs are read from
it via absolute paths, never written).
"""

# COPIED from v21_research/tests/conftest.py @ a046f819b279d83eddf74c3cdcf9c0a8e424888f into v21_finalization
# for the bounded M4 experiment (sealed pre-registration
# reports/V21_FINALIZATION_PREREGISTRATION.md section 9). The
# v21_research original is READ-ONLY; edit only this copy.
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

V21_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(V21_ROOT))

EMB_DIM = 512
A_SELECT, A_STOP = 6, 7

# Protected read-only trees (relative to the Drlkimi desktop root)
DRLKIMI_ROOT = V21_ROOT.parent
PROTECTED_TREES = [
    DRLKIMI_ROOT / "workspace" / "workspace" / "oct-drl",
    DRLKIMI_ROOT / "neh_external_validation",
    DRLKIMI_ROOT / "v21_planning",
    DRLKIMI_ROOT / "v21_research",   # read-only data source for M4
]


def snapshot_tree(root: Path) -> dict:
    """{relative_path: (size, mtime_ns)} for every file under root."""
    snap = {}
    for p in sorted(root.rglob("*")):
        if p.is_file() and ".git" not in p.parts[len(root.parts):]:
            st = p.stat()
            snap[str(p.relative_to(root))] = (st.st_size, st.st_mtime_ns)
    return snap


PROTECTED_SNAPSHOT: dict = {}


@pytest.fixture(scope="session", autouse=True)
def protected_snapshot():
    """Snapshot protected trees at session start for the write guard."""
    global PROTECTED_SNAPSHOT
    PROTECTED_SNAPSHOT = {str(r): snapshot_tree(r)
                          for r in PROTECTED_TREES if r.exists()}
    yield


def write_volume(emb_dir: Path, name: str, burden=0.0, seed: int = 0,
                 n_slices: int = 16, z: np.ndarray | None = None):
    if z is None:
        rng = np.random.default_rng(seed)
        z = rng.normal(size=(n_slices, EMB_DIM)).astype(np.float32)
    if np.isscalar(burden):
        burden = np.full(n_slices, burden, dtype=np.float32)
    burden = np.asarray(burden, dtype=np.float32)
    torch.save({"emb": torch.from_numpy(z), "burden": torch.from_numpy(burden)},
               emb_dir / f"{name}.emb.pt")
    return z


class AxisProbe(torch.nn.Module):
    """Synthetic frozen probe: 2-class logits [s, -s] where s is coordinate 0
    of the pooled evidence vector. P(true=0) rises with s."""

    def forward(self, z):  # z: (1, 512) probe features
        s = z.reshape(-1, EMB_DIM)[:, 0]
        return torch.stack([s, -s], dim=-1).squeeze(0)  # (2,)

    @staticmethod
    def logp_true(s: float) -> float:
        """log_softmax([s,-s])[0], computed independently of the env."""
        return float(s - np.log(np.exp(s) + np.exp(-s)))


@pytest.fixture()
def probe():
    cls = AxisProbe().eval()
    for p in cls.parameters():
        p.requires_grad_(False)
    return cls


def write_split(csv_path: Path, specs):
    """specs: list of (name, disease, label)."""
    pd.DataFrame(
        [{"name": n, "disease": d, "labeled": True, "label": l}
         for n, d, l in specs]).to_csv(csv_path, index=False)
    return csv_path


@pytest.fixture()
def tmpdata(tmp_path):
    """Two N=16 synthetic volumes mirroring the frozen test fixture.

    VOL01 (label 0): z[8,0]=+1 (good scan), z[9,0]=-3 (misleading);
    burden 0.1/0.3 on slices 8/9 (B_v = 0.4). VOL02 (label 1): B_v == 0.
    """
    emb_dir = tmp_path / "emb"
    emb_dir.mkdir()
    n = 16
    z = np.zeros((n, EMB_DIM), dtype=np.float32)
    z[8, 0] = 1.0
    z[9, 0] = -3.0
    burden = np.zeros(n, dtype=np.float32)
    burden[8], burden[9] = 0.1, 0.3
    write_volume(emb_dir, "VOL01", burden=burden, z=z)
    write_volume(emb_dir, "VOL02", burden=0.0, seed=1)
    csv = write_split(tmp_path / "split.csv",
                      [("VOL01", "AMD", 0), ("VOL02", "DME", 1)])
    return emb_dir, csv, z


def make_env(emb_dir, csv, cls=None, **kw):
    from src.env.oct_navigation_env_v21 import OCTNavigationEnvV21
    kw.setdefault("max_steps", 64)
    kw.setdefault("random_start", False)
    env = OCTNavigationEnvV21(emb_dir, csv, classifier=cls, **kw)
    env.reset(seed=0, options={"volume_idx": 0})
    return env
