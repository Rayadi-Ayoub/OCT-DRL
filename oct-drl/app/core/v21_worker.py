"""Standalone V2.1 ("M1") episode worker — child-process entry point.

This script is run as a CHILD PROCESS by ``app/core/v21_client.py``:

    <python> -u app/core/v21_worker.py

with ``PYTHONPATH=<v21_root>`` and ``cwd=<v21_root>`` (the frozen
``v21_finalization`` tree). The oct-drl repo is NEVER imported here: both
trees ship a top-level ``src`` package and cannot coexist in one process.
Module-level imports are stdlib-only so the parent test-suite may import
this module for its pinned constants; all heavy/scientific imports happen
inside ``_Session``.

Protocol — JSON lines on stdin/stdout:

    {"cmd": "init"}                                  -> {"type": "ready", ...}
    {"cmd": "run_episode", "model_id": "V21-S0",
     "volume": "AMD0803", "start_pos": null}         -> {"type": "step", ...}*
                                                        {"type": "done", ...}
    {"cmd": "shutdown"}                              -> (process exits)
    any failure                                      -> {"type": "error",
                                                         "message": ...}

Inference recipe (verified against scripts/eval_neh_final.py:212-235 and
src/eval_v21.py:437-450 of v21_finalization): probe classifier from
``ckpt["classifier"]``; ``OCTNavigationEnvV21(EMB_DIR, split_csv,
classifier=clf, max_steps=cfg["max_steps"], **cfg["env"])``;
``MaskedDQNAgent(seed=..., **cfg["agent"])``; ``agent.load(ckpt_best.pt)``;
``agent.q.eval()``; per step ``mask = env.action_mask()`` and
``action = agent.greedy_action(state, mask)`` — masked greedy is MANDATORY.
On truncation the env's forced classification (``env.trunc_forced``) is
reported with ``forced_at_truncation=True``; a zero-select episode yields
probs None — a diagnosis is never fabricated.

Every artifact is verified (size + SHA-256) before EVERY load. The pinned
values below must match ``app/core/models.py`` exactly (asserted by the
test-suite).
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

# Pinned frozen artifacts (v21_finalization reports/FINAL_ARTIFACT_HASHES.md;
# sha256 verified against the files at integration time). MUST equal the
# values in app/core/models.py.
V21_CHECKPOINTS = {
    "V21-S0": {
        "seed": 0, "episode": 4100,
        "path": "results/final_model/seed0/ckpt_best.pt",
        "size": 5374535,
        "sha256": "e0490b642a01720a26f7baf010d6861e8126556072b5b9221f0843"
                  "ec27ac9ffe",
    },
    "V21-S1": {
        "seed": 1, "episode": 3000,
        "path": "results/final_model/seed1/ckpt_best.pt",
        "size": 5374535,
        "sha256": "84c488a251712c416a0664a07e0fdc53ef02f2c7cd9d5b42e1b63e"
                  "f888e45543",
    },
    "V21-S2": {
        "seed": 2, "episode": 3700,
        "path": "results/final_model/seed2/ckpt_best.pt",
        "size": 5374535,
        "sha256": "b10006c0f7789726a42c4669a5ec6b563989a2b74d61dd83bbbddb"
                  "32afa78c0f",
    },
}
V21_PROBE = {
    "path": "data/probes/final/classifier.pt",
    "size": 45024205,
    "sha256": "f9bb35b1f3eda1573ab87b8b6066fcbb97a8ddb0df467bad308a76ae99"
              "ca6498",
}
CONFIG_PATH = "configs/m1_fractional.json"
EMB_DIR = "data/embeddings_final"
# Both pool CSVs are the full 160-volume pool (fold_probe.py); the env is
# built on final_train.csv and final_val.csv is asserted identical.
POOL_CSV = "data/folds/final_train.csv"
POOL_CSV_CROSSCHECK = "data/folds/final_val.csv"

_A_MOVEMENT_MAX = 5  # action indices 0..5 are movements; 6 SELECT; 7 STOP
_NO_MOVE_NOTES = ("boundary_clip", "zero_rounding_noop")


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _verify(path: Path, size: int, sha256: str, what: str) -> None:
    """Verify size + SHA-256 of a frozen artifact; raise on any mismatch."""
    if not path.is_file():
        raise RuntimeError(f"{what} not found: {path}")
    actual_size = path.stat().st_size
    if actual_size != size:
        raise RuntimeError(
            f"{what} size mismatch: expected {size} bytes, found "
            f"{actual_size} — the frozen artifact is not intact ({path})")
    actual_sha = _sha256(path)
    if actual_sha != sha256:
        raise RuntimeError(
            f"{what} SHA-256 mismatch: expected {sha256}, found "
            f"{actual_sha} — refusing to load an unverified checkpoint "
            f"({path})")


def _emit(obj: dict) -> None:
    sys.stdout.write(json.dumps(obj) + "\n")
    sys.stdout.flush()


class _Session:
    """Lazy scientific session: probe + env at init, agents on first use."""

    def __init__(self, root: Path) -> None:
        self._root = root
        self._env = None
        self._cfg = None
        self._agents = {}

    # ------------------------------------------------------------------ init
    def init(self) -> dict:
        import pandas as pd  # noqa: PLC0415  (heavy imports stay in-process)
        import torch  # noqa: PLC0415

        from src.env.oct_navigation_env_v21 import (  # noqa: PLC0415
            OCTNavigationEnvV21)
        from src.models.classifier import VolumeClassifier  # noqa: PLC0415

        with open(self._root / CONFIG_PATH, encoding="utf-8") as f:
            self._cfg = json.load(f)

        # Integrity: the two pool CSVs must enumerate the same labeled pool.
        train = pd.read_csv(self._root / POOL_CSV)
        val = pd.read_csv(self._root / POOL_CSV_CROSSCHECK)
        names_a = list(train[train.labeled]["name"])
        names_b = list(val[val.labeled]["name"])
        if names_a != names_b:
            raise RuntimeError(
                f"pool CSV mismatch: {POOL_CSV} and {POOL_CSV_CROSSCHECK} "
                "list different labeled volumes — refusing to run")

        probe_path = self._root / V21_PROBE["path"]
        _verify(probe_path, V21_PROBE["size"], V21_PROBE["sha256"],
                "V2.1 frozen probe")
        ckpt = torch.load(probe_path, weights_only=True)
        clf = VolumeClassifier()
        clf.load_state_dict(ckpt["classifier"])
        clf.eval()
        for p in clf.parameters():
            p.requires_grad_(False)

        self._env = OCTNavigationEnvV21(
            self._root / EMB_DIR, self._root / POOL_CSV,
            classifier=clf, max_steps=self._cfg["max_steps"],
            **self._cfg["env"])
        return {
            "n_volumes": int(len(self._env.df)),
            "state_dim": int(self._env.observation_space.shape[0]),
            "action_names": list(self._env.action_names),
            "reward_version": self._env.reward_version,
            "config": self._cfg["name"],
            "models": sorted(V21_CHECKPOINTS),
        }

    # ---------------------------------------------------------------- agents
    def _agent(self, model_id: str):
        if model_id not in V21_CHECKPOINTS:
            raise RuntimeError(
                f"unknown V2.1 model {model_id!r}; the frozen registry "
                f"contains exactly: {', '.join(sorted(V21_CHECKPOINTS))}")
        agent = self._agents.get(model_id)
        if agent is None:
            import torch  # noqa: PLC0415

            from src.agents.masked_dqn_v21 import (  # noqa: PLC0415
                MaskedDQNAgent)

            spec = V21_CHECKPOINTS[model_id]
            ckpt_path = self._root / spec["path"]
            _verify(ckpt_path, spec["size"], spec["sha256"],
                    f"checkpoint for {model_id}")
            agent = MaskedDQNAgent(seed=spec["seed"], **self._cfg["agent"])
            agent.load(ckpt_path)
            agent.q.eval()
            for p in agent.q.parameters():
                p.requires_grad_(False)
            self._agents[model_id] = agent
        return agent

    # --------------------------------------------------------------- episode
    def run_episode(self, model_id: str, volume: str,
                    start_pos: int | None):
        """Stream step dicts, then return the result dict (or raise)."""
        import numpy as np  # noqa: PLC0415
        import torch  # noqa: PLC0415

        from src.eval_v21 import episode_probs  # noqa: PLC0415

        env = self._env
        agent = self._agent(model_id)

        matches = env.df.index[env.df["name"] == volume].tolist()
        if not matches:
            raise RuntimeError(
                f"volume {volume!r} is not a labeled V2.1 pool volume; "
                "episodes run on labeled volumes only (the env enumerates "
                "df[df.labeled])")
        volume_idx = int(matches[0])

        # Probe reset loads the volume so the actual depth N is known; the
        # episode reset below then pins the explicit start position (no RNG
        # draw is ever used for the start) — same pattern as the V2 app.
        env.reset(options={"volume_idx": volume_idx, "start_pos": 0})
        n = int(env.n)
        sp = (n // 2) if start_pos is None else int(start_pos)
        if not 0 <= sp < n:
            raise RuntimeError(
                f"start_pos {sp} out of bounds for volume {volume!r} "
                f"(depth {n})")
        state, _ = env.reset(
            options={"volume_idx": volume_idx, "start_pos": sp})

        steps = []
        while True:
            visited_before = set(env.unique_visited)
            n_selected_before = len(env.selected)
            # Masked greedy is MANDATORY (advisory mask; enforced here).
            mask = env.action_mask()
            action = agent.greedy_action(state, mask)
            with torch.no_grad():
                s = torch.tensor(state, dtype=torch.float32).unsqueeze(0)
                q_values = [float(v) for v in agent.q(s)[0]]
            state, reward, terminated, truncated, _ = env.step(action)
            entry = env.reward_history[-1]
            note = str(entry.get("note", ""))
            # Revisit per env semantics: a movement whose landing position
            # was already visited; clipped/rounded non-moves are exempt;
            # SELECT/STOP never revisit (duplicate SELECTs carry the
            # "duplicate_select" note). sum(revisit) == env.n_revisits.
            revisit = bool(
                action <= _A_MOVEMENT_MAX
                and note not in _NO_MOVE_NOTES
                and int(entry["pos"]) in visited_before)
            if truncated and not terminated and "truncated" not in note:
                note = f"{note};truncated" if note else "truncated"
            step = {
                "t": int(entry["t"]),
                "action": int(action),
                "action_name": str(entry["action_name"]),
                "position": int(entry["pos"]),
                "reward": float(entry["reward"]),
                "components": {k: float(v)
                               for k, v in entry["components"].items()},
                "q_values": q_values,
                "mask": [bool(b) for b in mask],
                "revisit": revisit,
                "selected_new": bool(len(env.selected) > n_selected_before),
                "note": note,
                "n_slices": n,
            }
            steps.append(step)
            _emit({"type": "step", "step": step})
            if terminated or truncated:
                break

        # Terminal probabilities from the episode's ACTUAL final
        # classification (src.eval_v21.episode_probs, imported — frozen
        # semantics): valid STOP -> stored STOP classification; truncation ->
        # the env's forced classification. Zero-select invariant: nothing
        # selected -> probs None, never a fabricated diagnosis.
        if len(env.selected) == 0:
            probs, diag_source = None, "zero_select"
        else:
            probs, diag_source = episode_probs(env)
        probs = None if probs is None else [float(p) for p in probs]
        predicted = None if probs is None else int(np.argmax(probs))

        n_steps = len(steps)
        n_unique_visited = len(env.unique_visited)
        n_selected = len(env.selected)
        n_revisits = int(env.n_revisits)
        termination = env.termination_type or \
            ("truncated" if truncated else "stop")
        return {
            "volume_id": str(env.volume_name),
            "disease": str(env.disease),
            "true_label": int(env.label),
            "n_slices": n,
            "start_pos": sp,
            "n_steps": n_steps,
            "visited_indices": [int(p)
                                for p in dict.fromkeys(
                                    int(p) for p in env.visited_positions)],
            "selected_indices": [int(p) for p in env.selected],
            "n_unique_visited": int(n_unique_visited),
            "inspection_ratio": n_unique_visited / n,
            "n_selected": int(n_selected),
            "selection_ratio": n_selected / n,
            "n_revisits": n_revisits,
            "revisit_fraction": (n_revisits / n_steps) if n_steps else 0.0,
            "truncated": bool(env.truncated_flag),
            "invalid_stop": any(
                s["note"].startswith("invalid_stop")
                or "invalid_stop_empty_selection" in s["note"]
                for s in steps),
            "termination": str(termination),
            "stop_pos": (int(env.stop_pos)
                         if env.stop_pos is not None else None),
            "probs": probs,
            "predicted_label": predicted,
            "forced_at_truncation": termination == "truncated",
            "diagnostic_source": diag_source,
            "episode_reward": float(env.episode_reward),
            "reward_version": env.reward_version,
        }


def main() -> int:
    root = Path.cwd()
    session = _Session(root)
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            cmd = json.loads(line)
            op = cmd.get("cmd")
            if op == "init":
                _emit({"type": "ready", **session.init()})
            elif op == "run_episode":
                result = session.run_episode(
                    model_id=str(cmd["model_id"]),
                    volume=str(cmd["volume"]),
                    start_pos=cmd.get("start_pos"))
                _emit({"type": "done", "result": result})
            elif op == "shutdown":
                return 0
            else:
                _emit({"type": "error", "message": f"unknown cmd {op!r}"})
        except Exception as exc:  # never crash the loop on a bad episode
            _emit({"type": "error", "message": f"{type(exc).__name__}: {exc}"})
    return 0


if __name__ == "__main__":
    sys.exit(main())
