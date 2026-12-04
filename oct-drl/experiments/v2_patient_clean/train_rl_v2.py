"""V2 (patient-clean) RL training script — Dueling Double DQN with
immediate-reversal action masking on OCTNavigationEnvV2.

NEW FILE (V2 RL Training Engineer assignment). Mirrors the structure and
conventions of src/training/train_rl.py (Phase 5C-B2) but NEVER modifies any
V1/tracked file. All V2-specific semantics live here:

  * env:      src.env.oct_navigation_env_v2.OCTNavigationEnvV2 on
              data/embeddings_v2 + data/splits/v2/train.csv (HARD GUARDS:
              split file must be named exactly "train.csv", embeddings dir
              must be named exactly "embeddings_v2").
  * probe:    checkpoints/v2/classifier.pt, loaded FROZEN; its MD5 is pinned
              (EXPECTED_CLASSIFIER_MD5) and verified at load — mismatch
              refuses to train.
  * agent:    MaskedDQNAgent, a thin subclass of src.agents.dqn_agent.DQNAgent
              (dqn_agent.py untouched) that applies env.action_mask():
                - epsilon-greedy AND greedy selection never pick a masked
                  action (masked Q -> -inf);
                - the Double-DQN target excludes masked next-state actions
                  from the ONLINE argmax (masks are stored in the replay
                  buffer per transition; for the non-double ablation the
                  masked target max excludes them too).
  * replay (amendment 5): done = terminated ONLY. Truncated transitions
              keep their bootstrap term (time limit is not environment
              termination). terminated/truncated are logged separately.
  * validation: deterministic schedule on data/splits/v2/val.csv mirroring
              src/training/validation.py (18 labeled volumes x restarts,
              greedy masked policy, volume = statistical unit), writing
              val_history.jsonl + val_traces_ep*.jsonl per cadence. V2
              amendment 6: truncated restarts contribute their FORCED
              classification (denominator inherently preserved).

Config-driven: a JSON config (or one of the 11 frozen screening configs from
reports/v2_reward_design.md §3.1, selectable by name) supplies every env
reward coefficient (w_clinical, w_lesion, beta, step_cost, revisit_pen,
w_term_q, kappa, trunc_pen, invalid_pen), gamma, double/dueling flags,
max_steps. CLI supplies episodes/seed/eval cadence. run_config.json is
written into runs/v2_patient_clean/<config_name>/seed<N>/ mirroring
runs/5c_level6 conventions. Output outside runs/v2_patient_clean/ is refused
unless --allow-external-out is passed (smoke/debug only).

Usage:
  # screening mode (2000 episodes, validation every 250)
  PYTHONPATH=. python experiments/v2_patient_clean/train_rl_v2.py \
      --config R0_ref --mode screening

  # full mode (5000 episodes, validation every 250)
  PYTHONPATH=. python experiments/v2_patient_clean/train_rl_v2.py \
      --config R0_ref --mode full --seed 1

  # custom JSON config
  PYTHONPATH=. python experiments/v2_patient_clean/train_rl_v2.py \
      --config path/to/config.json --episodes 2000 --eval-cadence 250
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

from src.agents.dqn_agent import DQNAgent, ReplayBuffer
from src.env.oct_navigation_env_v2 import (COMPONENT_KEYS, REWARD_VERSION,
                                           OCTNavigationEnvV2)
from src.models.classifier import VolumeClassifier
from src.models.dqn import N_ACTIONS

# --------------------------------------------------------------------------
# Frozen, pre-registered constants (reports/v2_reward_design.md §3, §4)
# --------------------------------------------------------------------------
EXPECTED_CLASSIFIER_MD5 = "9fd5392341f14204cb4a7b10e7047af9"  # v2 classifier
EXPECTED_EMB_DIR_NAME = "embeddings_v2"
EXPECTED_TRAIN_SPLIT_NAME = "train.csv"
EXPECTED_VAL_SPLIT_NAME = "val.csv"
RUNS_ROOT = Path("runs/v2_patient_clean")

# B2-frozen incumbent DQN hyperparameters (carried, not tuned — §3.2)
DQN_HYPERPARAMS = {"lr": 1e-4, "batch": 64, "buffer": 50_000,
                   "target_sync": 500, "eps_start": 1.0, "eps_end": 0.05,
                   "eps_decay": 0.9995}

# Fixed env coefficients for the whole §3.1 matrix:
#   w_clinical = 1.0, w_q (w_term_q) = 1.0, lambda (step_cost) = 0.01,
#   mu (revisit_pen) = 0.05, iota (invalid_pen) = 0.05, max_steps = 64.
_FIXED_ENV = {"w_clinical": 1.0, "w_term_q": 1.0, "step_cost": 0.01,
              "revisit_pen": 0.05, "invalid_pen": 0.05}


def _cfg(name, beta, kappa, trunc_pen, gamma, w_lesion):
    return {"name": name,
            "env": {**_FIXED_ENV, "beta": beta, "kappa": kappa,
                    "trunc_pen": trunc_pen, "w_lesion": w_lesion},
            "agent": {"gamma": gamma, "double": True, "dueling": True},
            "max_steps": 64}


# The frozen 11-config screening set (reports/v2_reward_design.md §3.1).
# R0_ref + OFAT neighbors + one beta x kappa stress interaction. No R11.
FROZEN_CONFIGS = {
    "R0_ref":         _cfg("R0_ref", 0.05, 0.03, 1.0, 1.0, 2.0),
    "R1_beta_low":    _cfg("R1_beta_low", 0.02, 0.03, 1.0, 1.0, 2.0),
    "R2_beta_high":   _cfg("R2_beta_high", 0.10, 0.03, 1.0, 1.0, 2.0),
    "R3_kappa_low":   _cfg("R3_kappa_low", 0.05, 0.01, 1.0, 1.0, 2.0),
    "R4_kappa_high":  _cfg("R4_kappa_high", 0.05, 0.05, 1.0, 1.0, 2.0),
    "R5_ptrunc_low":  _cfg("R5_ptrunc_low", 0.05, 0.03, 0.5, 1.0, 2.0),
    "R6_ptrunc_high": _cfg("R6_ptrunc_high", 0.05, 0.03, 2.0, 1.0, 2.0),
    "R7_gamma_099":   _cfg("R7_gamma_099", 0.05, 0.03, 1.0, 0.99, 2.0),
    "R8_gamma_0995":  _cfg("R8_gamma_0995", 0.05, 0.03, 1.0, 0.995, 2.0),
    "R9_lesion_high": _cfg("R9_lesion_high", 0.05, 0.03, 1.0, 1.0, 5.0),
    "R10_spam_stress": _cfg("R10_spam_stress", 0.10, 0.01, 1.0, 1.0, 2.0),
}

MODES = {"screening": {"episodes": 2000, "eval_cadence": 250},
         "full": {"episodes": 5000, "eval_cadence": 250}}


# --------------------------------------------------------------------------
# Hard guards
# --------------------------------------------------------------------------
def _check_split(split_csv: Path, expected_name: str) -> Path:
    """Accept only the named split; reject anything else before any read.

    In particular test.csv can never reach training or validation through
    this script.
    """
    p = Path(split_csv)
    if p.name != expected_name:
        raise ValueError(
            f"V2 RL trainer accepts only {expected_name!r} here; got "
            f"{p.name!r}. Refusing to read any other split file.")
    return p


def _check_emb_dir(emb_dir: Path) -> Path:
    p = Path(emb_dir)
    if p.name != EXPECTED_EMB_DIR_NAME:
        raise ValueError(
            f"V2 RL trainer requires the embeddings dir to be named "
            f"{EXPECTED_EMB_DIR_NAME!r}; got {p.name!r}. Refusing V1 or "
            f"foreign embeddings.")
    return p


def load_frozen_classifier(classifier_path: Path, device: str):
    """Load checkpoints/v2/classifier.pt frozen, MD5-pinned.

    Refuses (ValueError) when the file hash differs from the recorded
    provenance hash so a silently swapped probe can never contaminate a run.
    Returns (classifier, md5).
    """
    p = Path(classifier_path)
    md5 = hashlib.md5(p.read_bytes()).hexdigest()
    if md5 != EXPECTED_CLASSIFIER_MD5:
        raise ValueError(
            f"classifier MD5 mismatch: {p} hashes to {md5}, expected the "
            f"pinned V2 probe {EXPECTED_CLASSIFIER_MD5} "
            f"(reports/v2_provenance.md). Refusing to train against an "
            f"unverified classifier.")
    ckpt = torch.load(p, weights_only=True, map_location=device)
    clf = VolumeClassifier().to(device)
    clf.load_state_dict(ckpt["classifier"])
    clf.eval()
    for param in clf.parameters():
        param.requires_grad_(False)
    return clf, md5


def _resolve_run_dir(run_dir: Path, allow_external: bool) -> Path:
    """Run dirs live under runs/v2_patient_clean/ unless explicitly exempted
    (--allow-external-out, smoke/debug only)."""
    rd = Path(run_dir).resolve()
    if not allow_external:
        root = RUNS_ROOT.resolve()
        if rd != root and root not in rd.parents:
            raise ValueError(
                f"run dir {rd} is outside {root}. Official V2 runs must "
                f"write under runs/v2_patient_clean/; pass "
                f"--allow-external-out only for smoke/debug runs.")
    return rd


# --------------------------------------------------------------------------
# Masked Double DQN (subclass only — src/agents/dqn_agent.py untouched)
# --------------------------------------------------------------------------
class MaskedReplayBuffer(ReplayBuffer):
    """Replay buffer that also stores the next-state action mask.

    The mask is needed by the masked Double-DQN target: masked next-state
    actions are excluded from the online argmax (amendment 7).done semantics
    are unchanged: the caller pushes done = terminated ONLY, so truncated
    transitions keep their bootstrap term (amendment 5).
    """

    def push(self, s, a, r, s2, done, mask2):
        self.buf.append((s, a, r, s2, done, np.asarray(mask2, dtype=bool)))

    def sample(self, batch: int, device: str):
        batch_ = self.rng.sample(self.buf, batch)
        s, a, r, s2, d, m2 = map(np.array, zip(*batch_))
        return (torch.tensor(s, dtype=torch.float32, device=device),
                torch.tensor(a, dtype=torch.long, device=device),
                torch.tensor(r, dtype=torch.float32, device=device),
                torch.tensor(s2, dtype=torch.float32, device=device),
                torch.tensor(d, dtype=torch.float32, device=device),
                torch.tensor(m2, dtype=torch.bool, device=device))


class MaskedDQNAgent(DQNAgent):
    """DQNAgent + env.action_mask() enforcement.

    - act(state, action_mask): masked actions are never selected, in BOTH
      the epsilon branch (uniform over allowed actions) and the greedy
      branch (masked Q -> -inf before argmax).
    - learn(): in the Double-DQN target the online argmax over s2 excludes
      masked actions; the target-network evaluation gathers at that masked
      argmax. For the non-double ablation the target max is masked too.
    """

    def __init__(self, state_dim: int, **kwargs):
        super().__init__(state_dim, **kwargs)
        # same capacity and same RNG stream, masked-transition schema
        self.buf = MaskedReplayBuffer(self.buf.buf.maxlen, rng=self.buf.rng)

    @staticmethod
    def _mask_q(q_values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        return q_values.masked_fill(~mask, float("-inf"))

    def act(self, state: np.ndarray, action_mask: np.ndarray | None = None) -> int:
        if action_mask is None:
            return super().act(state)
        mask = np.asarray(action_mask, dtype=bool)
        allowed = np.flatnonzero(mask)
        if len(allowed) == 0:
            raise ValueError("action_mask has no allowed action")
        if self.rng_eps.random() < self.eps:
            return int(allowed[self.rng_eps.randrange(len(allowed))])
        with torch.no_grad():
            s = torch.tensor(state, dtype=torch.float32,
                             device=self.device).unsqueeze(0)
            tmask = torch.tensor(mask, dtype=torch.bool,
                                 device=self.device).unsqueeze(0)
            return int(self._mask_q(self.q(s), tmask).argmax(1).item())

    def learn(self) -> float | None:
        if len(self.buf) < self.batch:
            return None
        s, a, r, s2, d, m2 = self.buf.sample(self.batch, self.device)
        q_sa = self.q(s).gather(1, a.unsqueeze(1)).squeeze(1)
        with torch.no_grad():
            if self.double:
                # masked online argmax; target net evaluates that action
                a2 = self._mask_q(self.q(s2), m2).argmax(1, keepdim=True)
                q_t = self.q_target(s2).gather(1, a2).squeeze(1)
            else:
                q_t = self._mask_q(self.q_target(s2), m2).max(1).values
            target = r + self.gamma * q_t * (1 - d)
        loss = torch.nn.functional.smooth_l1_loss(q_sa, target)
        self.opt.zero_grad()
        loss.backward()
        self.opt.step()
        self.steps += 1
        if self.steps % self.target_sync == 0:
            self.q_target.load_state_dict(self.q.state_dict())
        self.eps = max(self.eps_end, self.eps * self.eps_decay)
        return loss.item()


# --------------------------------------------------------------------------
# V2 validation harness (mirrors src/training/validation.py; greedy, masked)
# --------------------------------------------------------------------------
def build_val_schedule(depths, val_seed: int = 0, restarts: int = 3):
    """Deterministic validation schedule from val_seed + actual depths only.

    Identical construction to src.training.validation.build_val_schedule:
    identical (val_seed, depths, restarts) -> identical schedule for every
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


def _greedy_masked_action(agent, state: np.ndarray, mask: np.ndarray) -> int:
    """Greedy masked action straight from Q-values. Never touches agent.eps."""
    s = torch.tensor(state, dtype=torch.float32,
                     device=agent.device).unsqueeze(0)
    tmask = torch.tensor(np.asarray(mask, dtype=bool), dtype=torch.bool,
                         device=agent.device).unsqueeze(0)
    return int(MaskedDQNAgent._mask_q(agent.q(s), tmask).argmax(1).item())


def _prob_vec(pred: int, prob_pred: float) -> list[float]:
    """2-class probability vector from an argmax pred + its probability."""
    return [float(prob_pred), float(1.0 - prob_pred)] if pred == 0 else \
        [float(1.0 - prob_pred), float(prob_pred)]


def _episode_probs(env: OCTNavigationEnvV2):
    """(terminal_probs, diagnostic_source) from the episode's ACTUAL final
    classification — never a recomputation that could diverge from it.

    stop-terminated: the stored STOP classification over the SELECTED pool
    (a valid STOP requires k >= 1, so the zero-select invariant of V1 cannot
    be violated here). truncated: the amendment-6 FORCED classification the
    env computed at truncation (including the k == 0 zero-pool case — the
    episode failed to gather evidence and that IS the outcome; the
    diagnostic denominator is inherently preserved).
    """
    if env.cls is None:
        return None, "no_classifier"
    if env.termination_type == "stop":
        if env.pred is None or env.pred < 0:
            return None, "stop_no_prediction"
        return _prob_vec(env.pred, env.prob_pred), "stop"
    if env.termination_type == "truncated":
        tf = env.trunc_forced
        if tf is None or tf["pred"] is None or tf["pred"] < 0:
            return None, "truncation_no_forced_prediction"
        return _prob_vec(tf["pred"], tf["prob_pred"]), "truncation_forced"
    return None, "no_termination"


def _run_restart_v2(env, agent, entry) -> dict:
    """One greedy masked episode per the schedule record; full V2 trace."""
    state, _ = env.reset(seed=entry["reset_seed"],
                         options={"volume_idx": entry["volume_idx"],
                                  "start_pos": entry["start_pos"]})
    n_mask_blocked = 0
    while True:
        mask = env.action_mask()
        if not bool(mask.all()):
            n_mask_blocked += 1  # a reversal action was withheld this step
        action = _greedy_masked_action(agent, state, mask)
        state, _, terminated, truncated, _ = env.step(action)
        if terminated or truncated:
            break
    probs, diag_source = _episode_probs(env)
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
        # amendment 5: logged separately (not just via termination_type)
        "terminated": bool(env.terminated_flag),
        "truncated": bool(env.truncated_flag),
        # amendment 6: forced classification at truncation (evaluation only)
        "truncation_forced_classification": env.trunc_forced,
        "diagnostic_source": diag_source,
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
        "n_mask_blocked_steps": int(n_mask_blocked),
        "reward_component_totals": comp_totals,
        "lesion_coverage": env.coverage,
        "reward_version": REWARD_VERSION,
    }


def _mean_dicts(dicts):
    keys = dicts[0].keys()
    return {k: float(np.mean([d[k] for d in dicts])) for k in keys}


@torch.no_grad()
def validate_agent_v2(agent, emb_dir, split_csv, classifier=None,
                      val_seed: int = 0, restarts: int = 3,
                      env_kwargs: dict | None = None) -> dict:
    """Deterministic V2 validation protocol. Metrics only; greedy + masked.

    Mirrors src.training.validation.validate_agent (volume = statistical
    unit; restart terminal probabilities -> mean -> ONE volume prediction),
    on OCTNavigationEnvV2 with amendment-5/6/7 trace fields. split_csv must
    be val.csv; rejected before any read otherwise.
    """
    split = _check_split(split_csv, EXPECTED_VAL_SPLIT_NAME)
    env = OCTNavigationEnvV2(emb_dir, split, classifier=classifier,
                             random_start=True, **(env_kwargs or {}))

    n_volumes = len(env.df)  # labeled V2-val volumes only (env filters)
    meta = [env._load(i) for i in range(n_volumes)]
    depths = [int(m[0].shape[0]) for m in meta]
    schedule = build_val_schedule(depths, val_seed=val_seed, restarts=restarts)

    was_training = agent.q.training
    agent.q.eval()
    try:
        traces = [_run_restart_v2(env, agent, entry) for entry in schedule]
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

    # ---- summary (V1-mirrored keys + V2 additions) ----
    evaluable = [v for v in volumes if v["volume_pred"] is not None]
    n_eval = len(evaluable)
    diag = {
        "n_volumes": n_volumes,
        "n_evaluable_volumes": n_eval,
        "diagnostic_complete": n_eval == n_volumes,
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

    total_steps = sum(t["n_steps"] for t in traces)
    rates = {
        "invalid_stop_rate": (sum(t["invalid_stop_count"] for t in traces)
                              / total_steps if total_steps else None),
        "truncation_rate": float(np.mean(
            [t["termination_type"] == "truncated" for t in traces])),
        "volume_truncation_fraction_mean": float(np.mean(
            [v["truncation_fraction"] for v in volumes])),
        # V2 additions
        "stop_rate": float(np.mean(
            [t["termination_type"] == "stop" for t in traces])),
        "mask_blocked_steps_total": int(
            sum(t["n_mask_blocked_steps"] for t in traces)),
    }

    return {
        "val_seed": int(val_seed),
        "restarts": int(restarts),
        "split": str(split),
        "reward_version": "v3",
        "schedule": schedule,
        "traces": traces,
        "volumes": volumes,
        "summary": {"diagnostic": diag, "acquisition": acq,
                    "protocol_rates": rates},
    }


# --------------------------------------------------------------------------
# Config loading
# --------------------------------------------------------------------------
def load_config(spec: str) -> dict:
    """--config accepts a frozen matrix name (R0_ref..R10_spam_stress) or a
    path to a JSON file with the same schema:
      {"name": str, "env": {9 reward kwargs}, "agent": {"gamma", "double",
      "dueling"}, "max_steps": int, "evidence_noise": float (optional)}
    """
    if spec in FROZEN_CONFIGS:
        cfg = json.loads(json.dumps(FROZEN_CONFIGS[spec]))  # deep copy
        cfg["config_source"] = "frozen_matrix"
        return cfg
    p = Path(spec)
    if not p.is_file():
        raise ValueError(
            f"--config {spec!r} is neither a frozen config name "
            f"({sorted(FROZEN_CONFIGS)}) nor an existing JSON file")
    cfg = json.loads(p.read_text())
    cfg.setdefault("name", p.stem)
    cfg["config_source"] = str(p)
    required_env = {"w_clinical", "w_lesion", "beta", "step_cost",
                    "revisit_pen", "w_term_q", "kappa", "trunc_pen",
                    "invalid_pen"}
    missing = required_env - set(cfg.get("env", {}))
    if missing:
        raise ValueError(f"config {p} is missing env keys: {sorted(missing)}")
    cfg.setdefault("agent", {})
    cfg["agent"].setdefault("gamma", 1.0)
    cfg["agent"].setdefault("double", True)
    cfg["agent"].setdefault("dueling", True)
    cfg.setdefault("max_steps", 64)
    return cfg


# --------------------------------------------------------------------------
# Small helpers (mirroring src/training/train_rl.py)
# --------------------------------------------------------------------------
def _git_hash():
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL,
        ).decode().strip()
    except Exception:
        return None


def _jsonable(o):
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    return str(o)


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", required=True,
                    help="frozen config name (R0_ref..R10_spam_stress) or "
                         "path to a JSON config")
    ap.add_argument("--mode", choices=sorted(MODES), default=None,
                    help="convenience preset: screening = 2000 eps / cadence "
                         "250; full = 5000 eps / cadence 250. Explicit "
                         "--episodes/--eval-cadence override.")
    ap.add_argument("--episodes", type=int, default=None)
    ap.add_argument("--eval-cadence", type=int, default=None,
                    help="validation/checkpoint cadence in episodes")
    ap.add_argument("--seed", type=int, default=0, help="training master seed")
    ap.add_argument("--val-seed", type=int, default=0,
                    help="validation master seed; independent of --seed")
    ap.add_argument("--val-restarts", type=int, default=3)
    ap.add_argument("--emb-dir", type=Path, default=Path("data/embeddings_v2"))
    ap.add_argument("--splits-dir", type=Path, default=Path("data/splits/v2"))
    ap.add_argument("--classifier", type=Path,
                    default=Path("checkpoints/v2/classifier.pt"))
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--gamma", type=float, default=None,
                    help="override config gamma (agent discount)")
    ap.add_argument("--double", action=argparse.BooleanOptionalAction,
                    default=None)
    ap.add_argument("--dueling", action=argparse.BooleanOptionalAction,
                    default=None)
    ap.add_argument("--run-dir", type=Path, default=None,
                    help="default: runs/v2_patient_clean/<config>/seed<N>")
    ap.add_argument("--allow-external-out", action="store_true",
                    help="permit --run-dir outside runs/v2_patient_clean/ "
                         "(smoke/debug only; never for official runs)")
    ap.add_argument("--validate", action=argparse.BooleanOptionalAction,
                    default=True,
                    help="--no-validate is debug only; official screening/"
                         "finalist runs must keep validation ON")
    args = ap.parse_args()

    cfg = load_config(args.config)
    config_name = cfg["name"]

    mode = MODES.get(args.mode, {})
    episodes = args.episodes if args.episodes is not None \
        else mode.get("episodes", 5000)
    eval_cadence = args.eval_cadence if args.eval_cadence is not None \
        else mode.get("eval_cadence", 250)

    gamma = args.gamma if args.gamma is not None else cfg["agent"]["gamma"]
    double = cfg["agent"]["double"] if args.double is None else args.double
    dueling = cfg["agent"]["dueling"] if args.dueling is None else args.dueling
    max_steps = int(cfg.get("max_steps", 64))
    evidence_noise = float(cfg.get("evidence_noise", 0.0))

    # ---- hard guards (fail before any data file is read) ----
    emb_dir = _check_emb_dir(args.emb_dir)
    train_split = _check_split(args.splits_dir / "train.csv",
                               EXPECTED_TRAIN_SPLIT_NAME)
    val_split = _check_split(args.splits_dir / "val.csv",
                             EXPECTED_VAL_SPLIT_NAME)
    run_dir = args.run_dir or \
        RUNS_ROOT / config_name / f"seed{args.seed}"
    run_dir = _resolve_run_dir(run_dir, args.allow_external_out)

    # ---- deterministic seeding (mirrors Phase 5C-B2) ----
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    # independent env episode-seed stream; validation never draws from it
    rng_env = np.random.default_rng(args.seed)

    clf, clf_md5 = load_frozen_classifier(args.classifier, args.device)

    env_kwargs = {"max_steps": max_steps, "device": args.device,
                  "evidence_noise": evidence_noise,
                  **{k: float(v) for k, v in cfg["env"].items()}}
    env = OCTNavigationEnvV2(emb_dir, train_split, classifier=clf, **env_kwargs)
    agent = MaskedDQNAgent(env.observation_space.shape[0], device=args.device,
                           gamma=gamma, double=double, dueling=dueling,
                           seed=args.seed, **DQN_HYPERPARAMS)

    git_hash = _git_hash()
    (run_dir / "checkpoints").mkdir(parents=True, exist_ok=True)
    run_config = {
        "reward_version": "v3",
        "config_name": config_name,
        "config_source": cfg.get("config_source"),
        "config": {"env": cfg["env"], "agent": {"gamma": gamma,
                                                "double": double,
                                                "dueling": dueling},
                   "max_steps": max_steps,
                   "evidence_noise": evidence_noise},
        "reward_coefficients": dict(cfg["env"]),
        "episodes": episodes,
        "eval_cadence": eval_cadence,
        "mode": args.mode,
        "seed": args.seed,
        "val_seed": args.val_seed,
        "val_restarts": args.val_restarts,
        "validate": bool(args.validate),
        "train_split": str(train_split),
        "val_split": str(val_split) if args.validate else None,
        "emb_dir": str(emb_dir),
        "classifier": str(args.classifier),
        "classifier_md5": clf_md5,
        "device": args.device,
        "run_dir": str(run_dir),
        "dqn": {**DQN_HYPERPARAMS, "gamma": gamma},
        "action_masking": {"epsilon_greedy": True, "greedy": True,
                           "double_dqn_target_online_argmax": True},
        "replay_done_semantics": "terminated_only",
        "git_hash": git_hash,
    }
    (run_dir / "run_config.json").write_text(
        json.dumps(run_config, indent=2, default=_jsonable))

    meta_base = {
        "reward_version": "v3",
        "config_name": config_name,
        "reward_coefficients": dict(cfg["env"]),
        "evidence_noise": evidence_noise,
        "rl_hyperparameters": {**DQN_HYPERPARAMS, "gamma": gamma,
                               "double": double, "dueling": dueling},
        "max_steps": max_steps,
        "episodes": episodes,
        "seed": args.seed,
        "val_seed": args.val_seed,
        "classifier_md5": clf_md5,
        "action_masking": True,
        "replay_done_semantics": "terminated_only",
        "git_hash": git_hash,
        "train_split": str(train_split),
        "val_split": str(val_split) if args.validate else None,
    }

    def run_validation(ep):
        result = validate_agent_v2(agent, emb_dir, val_split, classifier=clf,
                                   val_seed=args.val_seed,
                                   restarts=args.val_restarts,
                                   env_kwargs=env_kwargs)
        record = {"episode": ep, "val_seed": args.val_seed,
                  "n_volumes": result["summary"]["diagnostic"]["n_volumes"],
                  "diagnostic_complete":
                      result["summary"]["diagnostic"]["diagnostic_complete"],
                  "summary": result["summary"]}
        with open(run_dir / "val_history.jsonl", "a") as f:
            f.write(json.dumps(record, default=_jsonable) + "\n")
        with open(run_dir / f"val_traces_ep{ep:04d}.jsonl", "w") as f:
            for trace in result["traces"]:
                f.write(json.dumps(trace, default=_jsonable) + "\n")
        return result["summary"]

    latest_val_summary = None
    rewards, losses = [], []
    ep_log_path = run_dir / "episode_logs.jsonl"
    with open(ep_log_path, "w") as ep_log:
        for ep in tqdm(range(1, episodes + 1), desc="episodes"):
            reset_seed = int(rng_env.integers(0, 2**31 - 1))
            s, _ = env.reset(seed=reset_seed)
            ep_r = 0.0
            ep_losses = []
            n_mask_blocked = 0
            while True:
                mask = env.action_mask()
                if not bool(mask.all()):
                    n_mask_blocked += 1  # reversal action withheld this step
                a = agent.act(s, action_mask=mask)
                s2, r, term, trunc, info = env.step(a)
                # amendment 5: done = terminated ONLY; truncation bootstraps
                agent.buf.push(s, a, r, s2, term, env.action_mask())
                l = agent.learn()
                if l is not None:
                    losses.append(l)
                    ep_losses.append(l)
                ep_r += r
                s = s2
                if term or trunc:
                    break
            rewards.append(ep_r)
            # episode log: V1 trace schema (env.episode_log) + V2 extras
            log = env.episode_log()
            log["episode"] = ep
            log["reset_seed"] = reset_seed
            log["epsilon"] = float(agent.eps)
            log["n_mask_blocked_steps"] = int(n_mask_blocked)
            log["reward_components_sum"] = float(
                sum(log["reward_components"].values()))
            log["train_loss_mean"] = (float(np.mean(ep_losses))
                                      if ep_losses else None)
            ep_log.write(json.dumps(log, default=_jsonable) + "\n")
            if ep % eval_cadence == 0:
                ep_log.flush()
                mr = np.mean(rewards[-eval_cadence:])
                ml = np.mean(losses[-eval_cadence:]) if losses else float("nan")
                print(f"ep {ep:5d}  reward {mr:7.3f}  eps {agent.eps:.3f}  "
                      f"loss {ml:.4f}  selected~{info['n_selected']}")
                if args.validate:
                    latest_val_summary = run_validation(ep)
                    acc = latest_val_summary["diagnostic"]["accuracy"]
                    print(f"          val acc {acc}  trunc_rate "
                          f"{latest_val_summary['protocol_rates']['truncation_rate']:.3f}")
                meta = {**meta_base, "latest_val_summary": latest_val_summary}
                agent.save(run_dir / "checkpoints" / f"agent_ep{ep:04d}.pt",
                           episode=ep, meta=meta)

    # final validation: reuse the summary if the final episode was evaluated
    if args.validate and episodes % eval_cadence != 0:
        latest_val_summary = run_validation(episodes)
    meta = {**meta_base, "latest_val_summary": latest_val_summary}
    agent.save(run_dir / "checkpoints" / "agent_final.pt",
               episode=episodes, meta=meta)
    print(f"saved -> {run_dir / 'checkpoints' / 'agent_final.pt'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
