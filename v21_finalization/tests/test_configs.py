"""Config conformance tests (protocol G2): every M-config instantiates its
env with matching state_dim and expected semantics flags."""

# COPIED from v21_research/tests/test_configs.py @ a046f819b279d83eddf74c3cdcf9c0a8e424888f into v21_finalization
# for the bounded M4 experiment (sealed pre-registration
# reports/V21_FINALIZATION_PREREGISTRATION.md section 9). The
# v21_research original is READ-ONLY; edit only this copy.
import json
from pathlib import Path

import pytest

from src.env.oct_navigation_env_v21 import OCTNavigationEnvV21

from conftest import V21_ROOT

CONFIGS = sorted((V21_ROOT / "configs").glob("m*.json"))


@pytest.mark.parametrize("cfg_path", CONFIGS, ids=lambda p: p.stem)
def test_config_instantiates_env(tmpdata, cfg_path):
    emb_dir, csv, z = tmpdata
    cfg = json.loads(cfg_path.read_text())
    env = OCTNavigationEnvV21(emb_dir, csv, max_steps=cfg["max_steps"],
                              **cfg["env"])
    s, _ = env.reset(seed=0, options={"volume_idx": 0})
    assert s.shape == (cfg["agent"]["state_dim"],)
    assert env.observation_space.shape == (cfg["agent"]["state_dim"],)


def test_m0_m2_m3_state_dims(tmpdata):
    emb_dir, csv, z = tmpdata
    dims = {}
    for cfg_path in CONFIGS:
        cfg = json.loads(cfg_path.read_text())
        env = OCTNavigationEnvV21(emb_dir, csv, **cfg["env"])
        dims[cfg["name"]] = env.observation_space.shape[0]
    assert dims["M0_reference"] == 1042
    assert dims["M1_fractional"] == 1042
    assert dims["M2_mask_state"] == 1059
    assert dims["M3_reward"] == 1059
