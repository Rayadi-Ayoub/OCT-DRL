"""Greedy episode runners for OCT-DRL Studio.

V2 (``run_episode``): runs ONE greedy episode of one frozen C4 replicate on
one volume in-process, reusing the frozen :class:`OCTNavigationEnv` with the
frozen Reward-V2 configuration ``C4_ENV_KWARGS`` (imported, never copied).
Action selection mirrors ``src.training.validation._greedy_action``
(argmax-Q, greedy, no epsilon); the terminal prediction mirrors
``validation._terminal_probs`` (classifier softmax over the pooled SELECTED
evidence; zero-select -> probs None — a diagnosis is never fabricated).

V2.1 (``run_episode_v21``): the same episode shape, executed by the V2.1
subprocess worker (``app/core/v21_client.py``) inside the frozen
v21_finalization tree — masked greedy is enforced there by the agent's own
``greedy_action`` evaluation path. Worker step dicts are translated into
the same TrajectoryStep/EpisodeResult shapes; a truncated episode with
selected evidence carries the env's forced classification flagged with
``forced_at_truncation=True``; zero-select -> probs None.

Episode defaults: ``start_pos = N // 2`` (application default, not a
scientific schedule), user-overridable, always passed to the env
explicitly via reset options. Volumes with actual depth N != 512 are
handled via ``env.n`` throughout.
"""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Callable, Optional

import numpy as np
import torch

from src.env.oct_navigation_env import OCTNavigationEnv
from src.evaluation.adaptivity_analysis import C4_ENV_KWARGS

from .schemas import (
    ACTION_NAMES, AppError, EpisodeResult, LABEL_NAMES, MetricsBlock,
    ModelCard, Prediction, ProvenanceInfo, TrajectoryStep, VolumeInfo,
)

StepCallback = Callable[[TrajectoryStep], None]

_A_MOVEMENT_MAX = 5  # action indices 0..5 are movements; 6 SELECT; 7 STOP


class _NullLock:
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


_NULL_LOCK = _NullLock()


def _q_values_and_action(qnet, state: np.ndarray, lock) -> tuple[tuple, int]:
    """Q-value vector the agent sees at ``state`` plus the greedy action.

    Mirrors validation._greedy_action: argmax over the Q-values, greedy,
    no epsilon, CPU, no_grad.
    """
    with lock:
        with torch.no_grad():
            s = torch.tensor(state, dtype=torch.float32).unsqueeze(0)
            q = qnet(s)[0]
            action = int(q.argmax().item())
    return tuple(float(v) for v in q), action


def _terminal_probs(env, lock) -> Optional[tuple[float, float]]:
    """Terminal class probabilities from the actually SELECTED pool.

    Mirrors validation._terminal_probs: classifier softmax over env.g (the
    running mean of SELECTED slice embeddings). Returns None when the
    episode has no valid diagnostic representation (zero-select invariant
    or no classifier); the empty pooled vector is never classified.
    """
    if env.cls is None or len(env.selected) == 0:
        return None
    with lock:
        with torch.no_grad():
            g = torch.from_numpy(env.g).float().unsqueeze(0)
            probs = torch.softmax(env.cls(g), dim=-1).reshape(-1)
    return float(probs[0]), float(probs[1])


def run_episode(
    *,
    emb_dir: str | Path,
    split_csv: str | Path,
    classifier,
    qnet,
    model: ModelCard,
    volume: VolumeInfo,
    dataset_id: str,
    volume_idx: int,
    provenance: ProvenanceInfo,
    start_pos: Optional[int] = None,
    on_step: Optional[StepCallback] = None,
    inference_lock: Optional[threading.Lock] = None,
) -> EpisodeResult:
    """Run one greedy episode of one frozen model on one volume.

    Args:
        emb_dir: directory of ``<name>.emb.pt`` frozen embeddings.
        split_csv: split CSV the env enumerates (labeled rows only).
        classifier: frozen VolumeClassifier probe (or None).
        qnet: frozen eval-mode QNet on CPU.
        model: registry card of the model being run.
        volume: descriptor of the volume being run.
        dataset_id: dataset the volume belongs to.
        volume_idx: index of the volume within ``df[df.labeled]`` of
            ``split_csv`` (env enumeration order).
        provenance: static provenance record attached to the result.
        start_pos: explicit start B-scan; defaults to N // 2 (application
            default, actual volume depth N).
        on_step: invoked after every env step with the recorded step.
        inference_lock: optional lock serializing torch inference.

    Returns:
        The complete EpisodeResult (trajectory, metrics, prediction,
        provenance).

    Raises:
        AppError: on an out-of-bounds start position or env failure.
    """
    lock = inference_lock if inference_lock is not None else _NULL_LOCK
    env = OCTNavigationEnv(
        emb_dir=emb_dir, split_csv=split_csv, classifier=classifier,
        random_start=True, device="cpu", **C4_ENV_KWARGS)
    try:
        # Probe reset loads the volume so the actual depth N is known; the
        # episode reset below then pins the explicit start position (no RNG
        # draw is ever used for the start).
        env.reset(options={"volume_idx": volume_idx, "start_pos": 0})
        n = env.n
        sp = (n // 2) if start_pos is None else int(start_pos)
        if not 0 <= sp < n:
            raise AppError(
                f"start_pos {sp} out of bounds for volume "
                f"{volume.volume_id!r} (depth {n})")
        state, _ = env.reset(
            options={"volume_idx": volume_idx, "start_pos": sp})
    except AppError:
        raise
    except ValueError as exc:
        raise AppError(f"episode setup failed: {exc}") from exc

    steps: list[TrajectoryStep] = []
    while True:
        visited_before = set(env.unique_visited)
        n_selected_before = len(env.selected)
        q_values, action = _q_values_and_action(qnet, state, lock)
        state, reward, terminated, truncated, _ = env.step(action)
        entry = env.reward_history[-1]
        note = str(entry.get("note", ""))
        # Revisit flag, per env semantics: a movement whose landing position
        # was already visited before this step's bookkeeping. Boundary-clipped
        # non-moves are explicitly exempt in the env and here. SELECT/STOP do
        # not move, so they are never revisits (duplicate SELECTs carry the
        # "duplicate_select" note instead). This keeps
        # sum(step.revisit) == env.n_revisits by construction.
        revisit = bool(
            action <= _A_MOVEMENT_MAX
            and note != "boundary_clip"
            and int(entry["pos"]) in visited_before)
        selected_new = len(env.selected) > n_selected_before
        if truncated and not terminated and "truncated" not in note:
            note = f"{note};truncated" if note else "truncated"
        step = TrajectoryStep(
            t=int(entry["t"]),
            action=action,
            action_name=ACTION_NAMES[action],
            position=int(entry["pos"]),
            reward=float(entry["reward"]),
            components={k: float(v) for k, v in entry["components"].items()},
            q_values=q_values,
            revisit=revisit,
            selected_new=selected_new,
            note=note,
        )
        steps.append(step)
        if on_step is not None:
            on_step(step)
        if terminated or truncated:
            break

    # VISITED != SELECTED: every position navigated to (unique, visit order)
    # vs. the chronologically ordered unique successful SELECTs.
    visited_indices = tuple(dict.fromkeys(int(p) for p in env.visited_positions))
    selected_indices = tuple(int(p) for p in env.selected)

    # n_steps counts every executed action (the recorded trajectory length).
    # Note env.t excludes the terminal successful STOP (it consumes no
    # budget), so len(steps) — not env.t — is the app's step count.
    n_steps = len(steps)
    n_unique_visited = len(env.unique_visited)
    n_selected = len(env.selected)
    n_revisits = int(env.n_revisits)
    invalid_stop = any(
        s.note.startswith("invalid_stop")
        or "invalid_stop_empty_selection" in s.note for s in steps)
    termination = env.termination_type or ("truncated" if truncated else "stop")
    metrics = MetricsBlock(
        n_slices=int(env.n),
        start_pos=sp,
        n_steps=int(n_steps),
        n_unique_visited=int(n_unique_visited),
        inspection_ratio=n_unique_visited / env.n,
        n_selected=int(n_selected),
        selection_ratio=n_selected / env.n,
        n_revisits=n_revisits,
        revisit_fraction=(n_revisits / n_steps) if n_steps else 0.0,
        truncated=bool(env.truncated_flag),
        invalid_stop=invalid_stop,
        termination=str(termination),
        stop_pos=int(env.stop_pos) if env.stop_pos is not None else None,
    )

    probs = _terminal_probs(env, lock)
    if probs is None:
        prediction = Prediction(
            probs=None, predicted_label=None, predicted_name=None,
            true_label=int(env.label),
            true_name=LABEL_NAMES.get(int(env.label)),
            correct=None)
    else:
        pred = int(np.argmax(probs))
        prediction = Prediction(
            probs=probs,
            predicted_label=pred,
            predicted_name=LABEL_NAMES.get(pred),
            true_label=int(env.label),
            true_name=LABEL_NAMES.get(int(env.label)),
            correct=bool(pred == int(env.label)))

    return EpisodeResult(
        model=model,
        volume=volume,
        dataset_id=dataset_id,
        start_pos=sp,
        steps=tuple(steps),
        visited_indices=visited_indices,
        selected_indices=selected_indices,
        metrics=metrics,
        prediction=prediction,
        provenance=provenance,
        system="v2",
        action_names=ACTION_NAMES,
    )


# --------------------------------------------------------------------- V2.1
def run_episode_v21(
    *,
    worker,
    model: ModelCard,
    volume: VolumeInfo,
    dataset_id: str,
    provenance: ProvenanceInfo,
    start_pos: Optional[int] = None,
    on_step: Optional[StepCallback] = None,
) -> EpisodeResult:
    """Run one masked-greedy V2.1 episode via the subprocess worker.

    The worker (``app/core/v21_client.V21Worker``) executes the verified
    V2.1 inference recipe inside the frozen v21_finalization tree; this
    function only translates the streamed worker step dicts into the same
    TrajectoryStep/EpisodeResult shapes the V2 path produces.

    Args:
        worker: a running-or-lazy V21Worker client.
        model: V2.1 registry card (``system == "v21"``).
        volume: descriptor of the volume being run.
        dataset_id: dataset the volume belongs to.
        provenance: static provenance record attached to the result.
        start_pos: explicit start B-scan; defaults to N // 2 (application
            default, actual volume depth N).
        on_step: invoked after every worker step with the recorded step.

    Returns:
        The complete EpisodeResult (trajectory, metrics, prediction,
        provenance) with ``system="v21"``.

    Raises:
        AppError: on worker failure, an unknown/unlabeled volume, or an
            out-of-bounds start position (reported by the worker).
    """
    if model.system != "v21":
        raise AppError(
            f"run_episode_v21 requires a V2.1 model card, got "
            f"{model.model_id!r} (system {model.system!r})")

    steps: list[TrajectoryStep] = []

    def _on_worker_step(d: dict) -> None:
        step = TrajectoryStep(
            t=int(d["t"]),
            action=int(d["action"]),
            action_name=str(d["action_name"]),
            position=int(d["position"]),
            reward=float(d["reward"]),
            components={k: float(v) for k, v in d["components"].items()},
            q_values=tuple(float(q) for q in d["q_values"]),
            revisit=bool(d["revisit"]),
            selected_new=bool(d["selected_new"]),
            note=str(d.get("note", "")),
        )
        steps.append(step)
        if on_step is not None:
            on_step(step)

    res = worker.run_episode(model.model_id, volume.volume_id,
                             start_pos=start_pos, on_step=_on_worker_step)

    if int(res["n_steps"]) != len(steps):
        raise AppError(
            f"V2.1 worker stream mismatch: result reports "
            f"{res['n_steps']} steps but {len(steps)} were streamed")
    if str(res["volume_id"]) != volume.volume_id:
        raise AppError(
            f"V2.1 worker ran volume {res['volume_id']!r} but "
            f"{volume.volume_id!r} was requested")

    metrics = MetricsBlock(
        n_slices=int(res["n_slices"]),
        start_pos=int(res["start_pos"]),
        n_steps=int(res["n_steps"]),
        n_unique_visited=int(res["n_unique_visited"]),
        inspection_ratio=float(res["inspection_ratio"]),
        n_selected=int(res["n_selected"]),
        selection_ratio=float(res["selection_ratio"]),
        n_revisits=int(res["n_revisits"]),
        revisit_fraction=float(res["revisit_fraction"]),
        truncated=bool(res["truncated"]),
        invalid_stop=bool(res["invalid_stop"]),
        termination=str(res["termination"]),
        stop_pos=(None if res["stop_pos"] is None
                  else int(res["stop_pos"])),
    )

    # Zero-select invariant: nothing selected -> prediction None (the worker
    # already enforces it); a truncated episode WITH selection carries the
    # env's forced classification, flagged forced_at_truncation=True.
    probs = res["probs"]
    true_label = int(res["true_label"])
    if probs is None:
        prediction = Prediction(
            probs=None, predicted_label=None, predicted_name=None,
            true_label=true_label,
            true_name=LABEL_NAMES.get(true_label),
            correct=None,
            forced_at_truncation=bool(res["forced_at_truncation"]))
    else:
        pred = int(res["predicted_label"])
        prediction = Prediction(
            probs=(float(probs[0]), float(probs[1])),
            predicted_label=pred,
            predicted_name=LABEL_NAMES.get(pred),
            true_label=true_label,
            true_name=LABEL_NAMES.get(true_label),
            correct=bool(pred == true_label),
            forced_at_truncation=bool(res["forced_at_truncation"]))

    return EpisodeResult(
        model=model,
        volume=volume,
        dataset_id=dataset_id,
        start_pos=int(res["start_pos"]),
        steps=tuple(steps),
        visited_indices=tuple(int(p) for p in res["visited_indices"]),
        selected_indices=tuple(int(p) for p in res["selected_indices"]),
        metrics=metrics,
        prediction=prediction,
        provenance=provenance,
        system="v21",
        action_names=tuple(model.action_names),
    )
