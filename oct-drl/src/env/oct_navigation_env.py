"""Gymnasium environment for adaptive B-scan navigation (spec sections 17-22).

RECONCILED VERSION (2026-10-19): this file is the ORIGINAL V1 environment
recovered from the previous session (bundle commit 8691175 era), with ONLY
the approved Phase-1.5 semantic corrections and Phase-2 navigation logging
applied on top. The V1 reward design is unchanged.

Phase 1.5 corrections (see reports/01_5_environment_correction.md):
  A. STOP with selected == [] is INVALID: no termination, no classifier
     call, -invalid_pen, consumes one step of budget (truncation backstop).
     A successful voluntary STOP requires n_selected >= 1.
  B. STOP never implicitly SELECTs the current B-scan (was already true).
  C. Boundary-clipped non-moves cost step_cost only and are NOT revisits.
  D. Truncation is recorded as termination_type="truncated", distinct from
     a learned "stop"; no terminal reward/prediction on truncation.
  E. Visited vs selected tracked separately (unique_visited, n_revisits);
     InspectionRatio / SelectionRatio exposed in every info dict.

Phase 2 additions (instrumentation only, see reports/02_navigation_logging.md):
  per-step action/reward-component trace and episode_log().

Phase 5B additions (2026-10-19, reports/05_reward_v2_design.md is binding):
  reward_version="v2" implements Reward V2. reward_version="v1" (default)
  preserves the historical reconciled V1 reward EXACTLY - V1 results remain
  reproducible and are never silently redefined.

One episode = one OCT volume. The agent moves along the B-scans,
SELECTs informative ones, and STOPs when it has enough information.

  state  = [ z_t (512) | g_t (512) | p_t (1) | budget_left (1) | visited_hist (16) ]
  action = 0..5 move {-32,-8,-1,+1,+8,+32} | 6 SELECT | 7 STOP

Reward V1 (weights in cfg, spec section 22) - unchanged historical reward:
  r_t = alpha * d_logprob_true_class          (clinical gain on SELECT;
                                               first-SELECT baseline prev_logp=0.0)
      + beta  * novel_lesion_burden           (running-max novelty on SELECT)
      - lam   * step_cost                     (every budget-consuming step)
      - mu    * revisit_penalty               (genuine revisit / duplicate SELECT)
      + terminal: +nu * (+-1) * max(0.2, 1 - n_selected/max_steps)

Reward V2 (reports/05_reward_v2_design.md; same weights, same defaults):
  r_t = alpha * r_clinical   (d logp_true; first-SELECT baseline log(0.5) -
                              a NEW V2 decision, not V1 behavior)
      + beta  * r_lesion     (d Coverage; Coverage = sum(selected burdens)/B_v,
                              novel-only, in [0,1]; B_v==0 -> r_lesion = 0)
      - lam   * r_step       (every budget-consuming step)
      - mu    * r_revisit    (genuine revisit / duplicate SELECT;
                              boundary-clipped non-moves exempt)
      + nu    * r_terminal   ((+-1) * max(e_min=0.2, 1 - InspectionRatio),
                              InspectionRatio = n_unique_visited / N_volume)
      - iota  * r_invalid    (invalid STOP with empty selection)

The ground-truth mask/burden is NEVER in the observation - only in rewards.
"""

from pathlib import Path

import gymnasium as gym
import numpy as np
import pandas as pd
import torch
from gymnasium import spaces

from src.models.classifier import VolumeClassifier
from src.models.dqn import ACTIONS

EMB_SUFFIX = ".emb.pt"
EMB_DIM = 512
A_SELECT = 6
A_STOP = 7
N_ACTIONS = 8
ACTION_NAMES = ("-32", "-8", "-1", "+1", "+8", "+32", "SELECT", "STOP")

# Phase 5B: canonical per-step reward component keys (design section 12).
# Every traced step carries all six; their sum equals the step reward.
COMPONENT_KEYS = ("r_clinical", "r_lesion", "r_step",
                  "r_revisit", "r_terminal", "r_invalid")

REWARD_VERSIONS = ("v1", "v2")
E_MIN = 0.2  # terminal efficiency floor (retained from V1, kept in V2)


class OCTNavigationEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, emb_dir: str | Path, split_csv: str | Path,
                 classifier: VolumeClassifier | None = None,
                 max_steps: int = 64, n_slices: int = 512, hist_bins: int = 16,
                 w_clinical: float = 1.0, w_lesion: float = 2.0,
                 step_cost: float = 0.01, revisit_pen: float = 0.05,
                 w_terminal: float = 1.0, random_start: bool = True,
                 evidence_noise: float = 0.0, device: str = "cpu",
                 invalid_pen: float = 0.05, reward_version: str = "v1"):
        super().__init__()
        if reward_version not in REWARD_VERSIONS:
            raise ValueError(f"reward_version must be one of {REWARD_VERSIONS}")
        self.reward_version = reward_version
        self.emb_dir = Path(emb_dir)
        df = pd.read_csv(split_csv)
        self.df = df[df.labeled].reset_index(drop=True)
        self.cls = classifier
        self.max_steps, self.n = max_steps, n_slices
        self.n_slices = n_slices
        self.hist_bins = hist_bins
        self.w_clinical, self.w_lesion = w_clinical, w_lesion
        self.step_cost, self.revisit_pen = step_cost, revisit_pen
        self.w_terminal = w_terminal
        self.random_start = random_start
        self.device = device
        # Phase 1.5 fix A: cost of an invalid action (STOP with empty
        # selection). Default matches revisit_pen.
        self.invalid_pen = invalid_pen
        # evidence_noise > 0 models uncertain clinical evidence: the probe sees
        # g + (sigma/sqrt(k)) * eps, so probe accuracy grows with #selected.
        self.evidence_noise = evidence_noise

        state_dim = 512 + 512 + 1 + 1 + hist_bins
        self.observation_space = spaces.Box(-np.inf, np.inf, (state_dim,), np.float32)
        self.action_space = spaces.Discrete(len(ACTIONS))

    # ------------------------------------------------------------------ helpers
    def _load(self, idx: int):
        row = self.df.iloc[idx]
        d = torch.load(self.emb_dir / f"{row['name']}{EMB_SUFFIX}",
                       weights_only=True)
        return d["emb"].numpy(), d["burden"].numpy(), int(row["label"]), \
            str(row["name"]), str(row["disease"]) if "disease" in row else ""

    def _state(self) -> np.ndarray:
        pos = self.pos / (self.n - 1)
        budget = (self.max_steps - self.t) / self.max_steps
        hist, _ = np.histogram(self.visited_positions, bins=self.hist_bins,
                               range=(0, self.n), density=False)
        hist = hist / max(1, hist.sum())
        return np.concatenate([
            self.z[self.pos], self.g, [pos, budget], hist,
        ]).astype(np.float32)

    def probe_feats(self) -> torch.Tensor:
        """Evidence-pool features fed to the classifier (noisy probe).

        Noise sigma/sqrt(k): mean of k iid noisy observations averages down.
        With evidence_noise=0 this is exactly g (backward compatible).
        """
        k = max(1, len(self.selected))
        g = self.g
        if self.evidence_noise > 0:
            g = g + (self.evidence_noise / np.sqrt(k)) * \
                self.np_random.standard_normal(g.shape).astype(np.float32)
        return torch.from_numpy(g).float().unsqueeze(0)

    def _logprob_true(self) -> float:
        if self.cls is None or len(self.selected) == 0:
            return 0.0
        with torch.no_grad():
            out = self.cls(self.probe_feats())
            # log_softmax is numerically stabilized internally (log-sum-exp);
            # no extra clamping is applied or needed.
            logp = torch.log_softmax(out, dim=-1)  # logits are (2,) or (1,2)
            val = logp[self.label] if logp.dim() == 1 else logp[0, self.label]
        return val.item()

    # -------------------------------------------------- Phase 2: trace helper
    def _trace(self, action: int, reward: float, components: dict,
               note: str | None = None):
        entry = {
            "t": self.t,
            "action": int(action),
            "action_name": ACTION_NAMES[action],
            "pos": self.pos,
            "reward": float(reward),
            # canonical component vector: missing keys are exactly 0.0, so
            # sum(components.values()) == reward for every step (Phase 5B).
            "components": {**{k: 0.0 for k in COMPONENT_KEYS},
                           **{k: float(v) for k, v in components.items()}},
        }
        if note:
            entry["note"] = note
        self.action_history.append(int(action))
        self.reward_history.append(entry)

    # ------------------------------------------------------------------ gym API
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        idx = self.np_random.integers(len(self.df)) if options is None \
            else options.get("volume_idx", self.np_random.integers(len(self.df)))
        self.z, self.burden, self.label, self.volume_name, self.disease = \
            self._load(idx)
        self.n = int(self.z.shape[0])  # volumes vary (e.g. 305..512 B-scans)
        self.n_slices = self.n
        # Phase 5C-B2: optional explicit start position for the frozen
        # deterministic validation schedule. Absent -> historical behavior.
        start_pos = None if options is None else options.get("start_pos")
        if start_pos is not None:
            if isinstance(start_pos, bool) or \
                    not isinstance(start_pos, (int, np.integer)):
                raise ValueError("start_pos must be an integer B-scan index, "
                                 f"got {start_pos!r}")
            start_pos = int(start_pos)
            if not 0 <= start_pos < self.n:
                raise ValueError(f"start_pos {start_pos} out of bounds for "
                                 f"volume depth {self.n}")
            self.pos = start_pos   # explicit: no RNG draw for the start
        else:
            self.pos = int(self.np_random.integers(0, self.n)) \
                if self.random_start else self.n // 2
        self.t = 0
        self.g = np.zeros(512, dtype=np.float32)   # pooled selected features
        self.selected: list[int] = []
        # V1 lesion novelty state (running max of selected slice burdens)
        self.covered_burden = 0.0
        # Phase 5B / Reward V2 state
        self.b_total = float(self.burden.sum())      # B_v: total annotated burden
        self.covered_sum = 0.0                       # sum of unique selected burdens
        # lesion coverage in [0,1]; None = undefined (B_v == 0 safeguard, or
        # reward_version="v1" where coverage is not a V1 concept - never
        # fabricate a coverage number for historical-V1 episodes)
        self.coverage: float | None = None
        if self.reward_version == "v2" and self.b_total > 0:
            self.coverage = 0.0
        # clinical baseline: V1 used prev_logp = 0.0 (historical, preserved);
        # Reward V2 uses log(1/C) = log(0.5), an uninformative balanced binary
        # prior - a NEW V2 design decision (design section 5A). cls(zeros) is
        # never queried in either version.
        self.prev_logp = 0.0 if self.reward_version == "v1" \
            else float(np.log(0.5))
        self.visited_positions = [self.pos]
        self.episode_reward = 0.0
        # Phase 1.5 fix E / Phase 2 tracking
        self.unique_visited: set[int] = {self.pos}
        self.n_revisits = 0
        self.termination_type: str | None = None
        self.start_pos = self.pos
        self.action_history: list[int] = []
        self.reward_history: list[dict] = []
        self.stop_pos: int | None = None
        self.pred: int | None = None
        self.prob_pred: float | None = None
        self.prob_correct: float | None = None
        self.correct: bool | None = None
        self.terminated_flag = False
        self.truncated_flag = False
        return self._state(), {"volume_idx": int(idx), "name": self.volume_name,
                               "label": self.label}

    def step(self, action: int):
        action = int(action)
        a = ACTIONS[action]
        r = 0.0
        terminated = truncated = False

        if a == "STOP":
            if len(self.selected) == 0:
                # Phase 1.5 fix A: invalid STOP — no termination, no
                # zero-vector classification, penalty, budget consumed.
                # Reward V2 also charges the step cost: an invalid STOP
                # consumes budget like any other step (design 5C/5F).
                self.t += 1
                comps = {"r_invalid": -self.invalid_pen}
                r = -self.invalid_pen
                if self.reward_version == "v2":
                    comps["r_step"] = -self.step_cost
                    r -= self.step_cost
                self.episode_reward += r
                self._trace(action, r, comps,
                            note="invalid_stop_empty_selection")
                truncated = self.t >= self.max_steps
                if truncated:
                    self.termination_type = "truncated"
                    self.truncated_flag = True
                info = self._info()
                info["invalid_stop"] = True
                return self._state(), r, False, truncated, info
            terminated = True
            with torch.no_grad():
                out = self.cls(self.probe_feats()) if self.cls is not None else None
            if out is None:
                pred, correct, prob_pred, prob_correct = -1, False, None, None
            else:
                probs = torch.softmax(out, dim=-1)
                probs = probs if probs.dim() == 1 else probs[0]
                pred = int(probs.argmax().item())
                correct = (pred == self.label)
                prob_pred = float(probs[pred])
                prob_correct = float(probs[self.label])
            if self.reward_version == "v2":
                # Reward V2: terminal efficiency = 1 - InspectionRatio with
                # InspectionRatio = n_unique_visited / N_volume (actual volume
                # depth), floored at E_MIN (design sections 4/5E).
                inspection_ratio = len(self.unique_visited) / self.n
                efficiency = 1.0 - inspection_ratio
            else:
                # V1 (historical): efficiency from n_selected / max_steps.
                efficiency = 1.0 - len(self.selected) / self.max_steps
            r = self.w_terminal * (1.0 if correct else -1.0) * max(E_MIN, efficiency)
            self.episode_reward += r
            self.termination_type = "stop"
            self.terminated_flag = True
            self.stop_pos = self.pos
            self.pred = pred if self.cls is not None else None
            self.prob_pred = prob_pred
            self.prob_correct = prob_correct
            self.correct = bool(correct) if self.cls is not None else None
            self._trace(action, r, {"r_terminal": r})
            self.reward_history[-1]["efficiency_factor"] = max(E_MIN, efficiency)
            info = self._info()
            info["pred"] = pred
            return self._state(), r, terminated, truncated, info

        if a == "SELECT":
            if self.pos not in self.selected:
                self.selected.append(self.pos)
                k = len(self.selected)
                self.g = (self.g * (k - 1) + self.z[self.pos]) / k
                # clinical information gain (delta logp of the true class)
                if self.cls is None:
                    clinical = 0.0  # no classifier: no clinical channel
                else:
                    new_logp = self._logprob_true()
                    clinical = self.w_clinical * (new_logp - self.prev_logp)
                    self.prev_logp = new_logp
                # lesion component
                slice_burden = float(self.burden[self.pos])
                if self.reward_version == "v2":
                    # Reward V2: normalized novel lesion-coverage gain.
                    # selected holds unique positions, so the set sum is
                    # novel-only and monotone non-decreasing by construction.
                    if self.b_total > 0:
                        self.covered_sum += slice_burden
                        new_cov = min(1.0, self.covered_sum / self.b_total)
                        lesion = self.w_lesion * (new_cov - self.coverage)
                        self.coverage = new_cov
                    else:
                        # B_v == 0 safeguard: no artificial lesion reward,
                        # coverage stays undefined (None).
                        lesion = 0.0
                else:
                    # V1: novel burden vs running max (fraction of slice that
                    # is lesion and unseen).
                    novel = max(0.0, slice_burden - self.covered_burden)
                    lesion = self.w_lesion * novel
                    self.covered_burden += novel
                r += clinical + lesion
                comps = {"r_clinical": clinical, "r_lesion": lesion}
                if self.reward_version == "v2":
                    # Reward V2: SELECT consumes budget like any step (5C).
                    comps["r_step"] = -self.step_cost
                    r -= self.step_cost
                self.t += 1
                self.episode_reward += r
                self._trace(action, r, comps)
            else:
                # duplicate SELECT: never re-enters selected/g, never earns
                # lesion or clinical reward again (either version).
                r -= self.revisit_pen
                comps = {"r_revisit": -self.revisit_pen}
                if self.reward_version == "v2":
                    comps["r_step"] = -self.step_cost
                    r -= self.step_cost
                self.t += 1
                self.episode_reward += r
                self._trace(action, r, comps, note="duplicate_select")
        else:  # movement
            target = self.pos + a
            new_pos = int(np.clip(target, 0, self.n - 1))
            self.t += 1
            if new_pos == self.pos and (target < 0 or target > self.n - 1):
                # Phase 1.5 fix C: boundary-clipped non-move. Ordinary step
                # cost only; NOT a revisit (position never changed).
                r = -self.step_cost
                self.episode_reward += r
                self._trace(action, r, {"r_step": -self.step_cost},
                            note="boundary_clip")
            else:
                r -= self.step_cost
                revisit = new_pos in self.unique_visited
                if revisit:
                    r -= self.revisit_pen
                    self.n_revisits += 1
                self.pos = new_pos
                self.visited_positions.append(new_pos)
                self.unique_visited.add(new_pos)
                self.episode_reward += r
                self._trace(action, r, {
                    "r_step": -self.step_cost,
                    "r_revisit": -self.revisit_pen if revisit else 0.0,
                })

        if not terminated and self.t >= self.max_steps:
            truncated = True
            self.termination_type = "truncated"
            self.truncated_flag = True
        return self._state(), r, terminated, truncated, self._info()

    def _info(self) -> dict:
        n_unique = len(self.unique_visited)
        return {"pos": self.pos, "n_selected": len(self.selected),
                "selected": list(self.selected), "label": self.label,
                "t": self.t,
                "n_steps": self.t,
                "n_visited": len(self.visited_positions),
                "n_unique_visited": n_unique,
                "n_revisits": self.n_revisits,
                # InspectionRatio uses the ACTUAL volume depth N_volume
                # (= self.n), never the step budget (Phase 5A refinement 1)
                "inspection_ratio": n_unique / self.n,
                "selection_ratio": len(self.selected) / self.n,
                # episode-budget usage, distinct from InspectionRatio
                "budget_ratio": self.t / self.max_steps,
                # final lesion coverage (None = undefined, B_v == 0 or V1)
                "lesion_coverage": self.coverage,
                "termination_type": self.termination_type,
                "episode_reward": self.episode_reward}

    # ------------------------------------------- Phase 2: per-episode logging
    def episode_log(self) -> dict:
        """Complete navigation trace for the current episode.

        Instrumentation only (Phase 2): no reward, dynamics, or semantic
        change. VISITED (observed while navigating) and SELECTED (explicitly
        retained for classification) are strictly separate.
        """
        components: dict[str, float] = {}
        for entry in self.reward_history:
            for k, v in entry["components"].items():
                components[k] = components.get(k, 0.0) + v
        return {
            "volume_id": self.volume_name,
            "disease": self.disease,
            "label": self.label,
            "n_slices": self.n,
            "reward_version": self.reward_version,
            "starting_position": self.start_pos,
            "actions": list(self.action_history),
            "action_names": [ACTION_NAMES[a] for a in self.action_history],
            "steps": list(self.reward_history),
            "visited_indices": list(self.visited_positions),
            "unique_visited_indices": sorted(self.unique_visited),
            "selected_indices": list(self.selected),
            "n_steps": self.t,
            "n_visited": len(self.visited_positions),
            "n_unique_visited": len(self.unique_visited),
            "n_selected": len(self.selected),
            "n_revisits": self.n_revisits,
            "inspection_ratio": len(self.unique_visited) / self.n,
            "selection_ratio": len(self.selected) / self.n,
            "budget_ratio": self.t / self.max_steps,
            "lesion_coverage": self.coverage,
            "termination_type": self.termination_type,
            "stop_position": self.stop_pos,
            "prediction": self.pred,
            "prob_pred": self.prob_pred,
            "prob_correct": self.prob_correct,
            "correct": self.correct,
            "reward_components": components,
            "total_reward": self.episode_reward,
            "terminated": self.terminated_flag,
            "truncated": self.truncated_flag,
        }
