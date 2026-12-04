"""Phase 5C-B2 — deterministic validation-only evaluation harness.

Implements the frozen Phase 5C-B1 protocol machinery
(reports/05c_b1_validation_gates.md). This module COMPUTES metrics only;
it implements no B1 gate thresholds and no selection logic.

Binding rules encoded here:

- VALIDATION SPLIT ONLY. The split filename must be exactly "val.csv";
  anything else (train.csv, the test split, ...) is rejected with ValueError
  BEFORE any file is read.
- The OCT volume is the statistical unit. Every validation volume is
  enumerated explicitly; each gets `restarts` fixed restarts; the restart
  terminal probability vectors are averaged within the volume and argmaxed
  to exactly ONE volume-level prediction. Diagnostic metrics (accuracy,
  per-class recalls, predicted-class counts) are computed from volume-level
  predictions only — never from restart episodes as independent samples.
- Validation randomness derives from val_seed ALONE. The training seed is
  not an input and cannot affect validation volumes, starts, or seeds.
- ZERO-SELECT INVARIANT (Phase 1.5 / Reward V2 semantics): a restart that
  ends with n_selected == 0 contributes NO diagnostic prediction —
  terminal_probs/terminal_pred are None, no zero pooled vector is ever
  classified, no implicit SELECT, no fabricated replacement prediction.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from src.env.oct_navigation_env import COMPONENT_KEYS, OCTNavigationEnv

EXPECTED_SPLIT_NAME = "val.csv"


def _check_val_split(split_csv) -> Path:
    """Accept only the validation split; reject anything else before read."""
    p = Path(split_csv)
    if p.name != EXPECTED_SPLIT_NAME:
        raise ValueError(
            f"Phase 5C validation harness accepts only {EXPECTED_SPLIT_NAME!r}; "
            f"got {p.name!r}. train/test splits are rejected before reading.")
    return p


def build_val_schedule(depths, val_seed: int = 0, restarts: int = 3):
    """Deterministic validation schedule from val_seed + actual depths only.

    depths: per-volume actual B-scan counts in fixed validation order.
    Returns one record per (volume_idx, restart_id) with an explicit
    reset_seed and start_pos (0 <= start_pos < N_volume; never hardcoded).
    Identical (val_seed, depths, restarts) -> identical schedule, for every
    agent/configuration/training seed.
    """
    rng = np.random.default_rng(val_seed)
    schedule = []
    for volume_idx, depth in enumerate(depths):
        for restart_id in range(restarts):
            schedule.append({
                "volume_idx": int(volume_idx),
                "restart_id": int(restart_id),
                "reset_seed": int(rng.integers(0, 2**31 - 1)),
                "start_pos": int(rng.integers(0, int(depth))),
            })
    return schedule


def _greedy_action(agent, state: np.ndarray) -> int:
    """Direct greedy action from Q-values. Never touches agent.eps."""
    s = torch.tensor(state, dtype=torch.float32,
                     device=agent.device).unsqueeze(0)
    return int(agent.q(s).argmax(1).item())


def _terminal_probs(env) -> list[float] | None:
    """Terminal class-probability vector from the actually SELECTED pool.

    Computed from env.g (the running mean of SELECTED slice embeddings)
    under no_grad. Returns None when the episode has no valid diagnostic
    representation: empty selection (zero-select invariant) or no
    classifier. The empty/zero pooled vector is never classified.
    """
    if env.cls is None or len(env.selected) == 0:
        return None
    g = torch.from_numpy(env.g).float().unsqueeze(0).to(env.device)
    probs = torch.softmax(env.cls(g), dim=-1).reshape(-1)
    return [float(probs[0]), float(probs[1])]


def _run_restart(env, agent, entry) -> dict:
    """One greedy episode per the schedule record; returns the full trace."""
    state, _ = env.reset(seed=entry["reset_seed"],
                         options={"volume_idx": entry["volume_idx"],
                                  "start_pos": entry["start_pos"]})
    while True:
        action = _greedy_action(agent, state)
        state, _, terminated, truncated, _ = env.step(action)
        if terminated or truncated:
            break
    probs = _terminal_probs(env)
    comp_totals = {k: 0.0 for k in COMPONENT_KEYS}
    invalid_stops = 0
    for step in env.reward_history:
        for k, v in step["components"].items():
            comp_totals[k] += float(v)
        if step.get("note") == "invalid_stop_empty_selection":
            invalid_stops += 1
    n_sel = len(env.selected)
    return {
        "volume_id": env.volume_name,
        "true_label": int(env.label),
        "disease": env.disease,
        "volume_idx": int(entry["volume_idx"]),
        "volume_depth": int(env.n),
        "restart_id": int(entry["restart_id"]),
        "reset_seed": int(entry["reset_seed"]),
        "start_pos": int(entry["start_pos"]),
        "action_sequence": list(env.action_history),
        "visited_indices": list(env.visited_positions),
        "selected_indices": list(env.selected),
        "first_select_position": int(env.selected[0]) if n_sel else None,
        "stop_step": int(env.t) if env.termination_type == "stop" else None,
        "termination_type": env.termination_type,
        "terminal_probs": probs,
        "terminal_pred": int(np.argmax(probs)) if probs is not None else None,
        "n_steps": int(env.t),
        "n_unique_visited": len(env.unique_visited),
        "n_selected": n_sel,
        "n_revisits": int(env.n_revisits),
        "inspection_ratio": len(env.unique_visited) / env.n,
        "selection_ratio": n_sel / env.n,
        "n_selected_per_max_steps": n_sel / env.max_steps,
        "invalid_stop_count": invalid_stops,
        "reward_component_totals": comp_totals,
        "lesion_coverage": env.coverage,
        "reward_version": env.reward_version,
    }


def _mean_dicts(dicts):
    keys = dicts[0].keys()
    return {k: float(np.mean([d[k] for d in dicts])) for k in keys}


@torch.no_grad()
def validate_agent(agent, emb_dir, split_csv, classifier=None,
                   val_seed: int = 0, restarts: int = 3,
                   env_kwargs: dict | None = None) -> dict:
    """Run the full deterministic validation protocol. Metrics only.

    agent: DQNAgent-like (uses .q and .device; agent.eps is never touched).
    classifier: frozen classifier for terminal diagnostic probabilities
        (None -> volumes are not diagnostically evaluable).
    env_kwargs: passed through to OCTNavigationEnv (e.g. max_steps,
        reward_version, evidence_noise). split_csv must be val.csv.
    """
    split = _check_val_split(split_csv)          # reject before any read
    env = OCTNavigationEnv(emb_dir, split, classifier=classifier,
                           random_start=True, **(env_kwargs or {}))

    # explicit enumeration of EVERY validation volume, fixed order
    n_volumes = len(env.df)
    meta = [env._load(i) for i in range(n_volumes)]
    depths = [int(m[0].shape[0]) for m in meta]
    schedule = build_val_schedule(depths, val_seed=val_seed, restarts=restarts)

    was_training = agent.q.training
    agent.q.eval()
    try:
        traces = [_run_restart(env, agent, entry) for entry in schedule]
    finally:
        if was_training:
            agent.q.train()

    # ---- volume-level aggregation (volume = statistical unit) ----
    cont_keys = ("n_steps", "n_unique_visited", "n_selected", "n_revisits",
                 "inspection_ratio", "selection_ratio",
                 "n_selected_per_max_steps")
    volumes = []
    for i in range(n_volumes):
        vt = [t for t in traces if t["volume_idx"] == i]
        valid = [t for t in vt if t["terminal_probs"] is not None]
        mean_probs = [float(np.mean([t["terminal_probs"][c] for t in valid]))
                      for c in (0, 1)] if valid else None
        covs = [t["lesion_coverage"] for t in vt
                if t["lesion_coverage"] is not None]
        stop_steps = [t["stop_step"] for t in vt if t["stop_step"] is not None]
        volumes.append({
            "volume_idx": i,
            "volume_id": vt[0]["volume_id"],
            "true_label": vt[0]["true_label"],
            "disease": vt[0]["disease"],
            "volume_depth": depths[i],
            "n_restarts": len(vt),
            "n_valid_diagnostic_restarts": len(valid),
            "mean_terminal_probs": mean_probs,
            "volume_pred": int(np.argmax(mean_probs))
                           if mean_probs is not None else None,
            "restart_means": _mean_dicts([{k: t[k] for k in cont_keys}
                                          for t in vt]),
            "truncation_fraction": float(np.mean(
                [t["termination_type"] == "truncated" for t in vt])),
            "mean_lesion_coverage": float(np.mean(covs)) if covs else None,
            "stop_steps": stop_steps,
        })

    # ---- summary ----
    evaluable = [v for v in volumes if v["volume_pred"] is not None]
    n_eval = len(evaluable)
    diag = {
        "n_volumes": n_volumes,
        "n_evaluable_volumes": n_eval,
        "diagnostic_complete": n_eval == n_volumes,
        # accuracy over evaluable volumes only; None when nothing evaluable.
        # B1 gates (15/18, 16/18) apply only when diagnostic_complete is True.
        "accuracy": (float(np.mean([v["volume_pred"] == v["true_label"]
                                    for v in evaluable])) if n_eval else None),
        "accuracy_denominator": n_eval,
    }
    for cls_label, cls_name in ((0, "amd"), (1, "dme")):
        cls_vols = [v for v in evaluable if v["true_label"] == cls_label]
        diag[f"{cls_name}_recall"] = (
            float(np.mean([v["volume_pred"] == cls_label for v in cls_vols]))
            if cls_vols else None)
        diag[f"pred_{cls_name}_count"] = int(
            sum(v["volume_pred"] == cls_label for v in evaluable))

    acq = {}
    for k in cont_keys:
        vals = [v["restart_means"][k] for v in volumes]
        acq[f"{k}_mean"] = float(np.mean(vals))
        acq[f"{k}_median"] = float(np.median(vals))
    cov_means = [v["mean_lesion_coverage"] for v in volumes
                 if v["mean_lesion_coverage"] is not None]
    acq["lesion_coverage_mean"] = (float(np.mean(cov_means))
                                   if cov_means else None)
    acq["lesion_coverage_n_defined"] = len(cov_means)
    all_stops = [s for v in volumes for s in v["stop_steps"]]
    acq["stop_step_mean"] = float(np.mean(all_stops)) if all_stops else None
    acq["stop_step_n_valid_stops"] = len(all_stops)

    # frozen B1 denominators preserved exactly:
    rates = {
        # invalid STOP attempts / total steps, pooled over restart episodes
        "invalid_stop_rate": (
            sum(t["invalid_stop_count"] for t in traces)
            / sum(t["n_steps"] for t in traces)
            if sum(t["n_steps"] for t in traces) else None),
        # fraction of restart episodes that truncate (restart-level, as frozen)
        "truncation_rate": float(np.mean(
            [t["termination_type"] == "truncated" for t in traces])),
        # supplementary volume-level view — never a substitute for the above
        "volume_truncation_fraction_mean": float(np.mean(
            [v["truncation_fraction"] for v in volumes])),
    }

    return {
        "val_seed": int(val_seed),
        "restarts": int(restarts),
        "split": str(split),
        "reward_version": env.reward_version,
        "schedule": schedule,
        "traces": traces,
        "volumes": volumes,
        "summary": {"diagnostic": diag, "acquisition": acq,
                    "protocol_rates": rates},
    }
