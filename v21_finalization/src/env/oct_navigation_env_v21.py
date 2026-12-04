"""Gymnasium environment for adaptive B-scan navigation — V2.1 (Phase 1).

PROVENANCE: adapted from the frozen V2 repo file
``workspace/workspace/oct-drl/src/env/oct_navigation_env_v2.py`` (frozen @
c752731) into ``v21_research`` per the sealed Phase 0/1 protocol
(reports/V21_PHASE01_PROTOCOL.md, gates G1/G2). The V2.1 deltas relative to
the frozen V2 env are exactly the sealed protocol factors:

  F1 ACTIONS (kwarg ``fractional=True``, default):
      action order [-1/16, +1/16, -1/64, +1/64, -1, +1, SELECT, STOP].
      Fractional jump = round_half_away_from_zero(frac * (N-1)) at the
      volume's NATIVE depth N (depth-generic; N is re-read from the embedding
      tensor at every reset). A fractional action whose jump rounds to 0 at
      the current N is MASKED as unavailable at that N (never silently
      clamped to magnitude 1). Absolute +-1 unchanged. Landings are clipped
      to [0, N-1]. At N=512 the jump set is exactly {-32,+32,-8,+8,-1,+1}
      (pinned by tests/test_actions_v21.py).
  F2 MASK+STATE (kwargs ``full_mask=True``, ``state_sel=True``, defaults):
      state = [ z_t(512) | g_t(512) | p_t(1) | budget_left(1) |
                H_visit(16) | H_sel(16) | a_sel(1) ]  (1059-dim).
      H_sel = normalized histogram of SELECTED positions over (0, N);
      a_sel = 1 iff the current position is already selected.
      Full validity masking via action_mask():
        * SELECT masked iff the current position is already selected;
        * STOP masked iff k == 0 (no selections yet);
        * a movement action is masked iff its boundary-clipped landing equals
          the CURRENT position (covers clamped no-op reversals and boundary
          no-ops; A->B->A moves-only reversals are NOT masked — they are
          penalized by the escalating revisit term and measured by the
          predeclared moves-only detectors, protocol C3);
        * fractional actions rounding to jump 0 at the current N are masked.
      With full_mask=True the mask is ENFORCED: step() raises
      MaskedActionError on a masked action, so executed duplicate SELECTs and
      invalid STOPs are structurally impossible, not merely penalized.
  F3 REWARD (kwargs ``legacy_penalties=False`` + ``phi_terminal_zero=True``,
      defaults = reward R12.1):
      R12 structure kept (per-scan signed clinical evidence vs the log(0.5)
      prior; gamma-exact PBRS lesion coverage; escalating revisit penalty on
      movement; terminal = w_term_q*(pooled logp - log 0.5) - kappa*k;
      truncation = terminal - P_trunc), with the two R12.1 corrections:
        * the duplicate-SELECT and invalid-STOP penalty branches are DELETED
          (unreachable under enforced masking; they exist only in legacy
          mode for the M0/M1 reference arms);
        * PBRS potential is zeroed at the terminal state (protocol C7): the
          terminating transition (valid STOP) AND the truncation
          forced-terminal transition both carry the closing shaping term
          F = gamma*Phi(terminal) - Phi(S_final) = -w_lesion*Cov(S_final),
          so the lesion-coverage channel is exactly policy-invariant.
      All coefficients are constructor kwargs; defaults are the pinned R12
      values (frozen test_diagnostics.json provenance.env): w_clinical=1.0,
      w_lesion=5.0, beta=0.05, step_cost=0.01, revisit_pen=0.05,
      w_term_q=1.0, kappa=0.03, trunc_pen (P_trunc)=2.0, invalid_pen=0.05,
      gamma=0.99, max_steps=64.

  M0 legacy reference mode (``fractional=False, full_mask=False,
  state_sel=False, legacy_penalties=True, phi_terminal_zero=False``)
  reproduces the frozen V2 env semantics: absolute actions
  {-32,-8,-1,+1,+8,+32,SELECT,STOP}, reversal-only advisory masking,
  1042-dim state, R12 reward with the original penalty branches reachable.

Ground-truth lesion burden enters ONLY reward/termination metrics — never
the observation, never the masks (protocol section 10; tested in G1).
terminated vs truncated semantics are the frozen amendment-5 ones: valid
STOP -> terminated=True, truncated=False; time limit -> terminated=False,
truncated=True with the Pardo-style forced-terminal value on the truncating
transition; replay bootstraps through truncation (done = terminated only).
"""

# COPIED from v21_research/src/env/oct_navigation_env_v21.py @ a046f819b279d83eddf74c3cdcf9c0a8e424888f into v21_finalization
# for the bounded M4 experiment (sealed pre-registration
# reports/V21_FINALIZATION_PREREGISTRATION.md section 9). The
# v21_research original is READ-ONLY; edit only this copy.
import math
from pathlib import Path

import gymnasium as gym
import numpy as np
import pandas as pd
import torch
from gymnasium import spaces

from src.models.classifier import VolumeClassifier

EMB_SUFFIX = ".emb.pt"
EMB_DIM = 512
A_SELECT = 6
A_STOP = 7
N_ACTIONS = 8
N_MOVE_ACTIONS = 6

REWARD_VERSION = "r12.1"
LOGP_PRIOR = float(np.log(0.5))  # ℓ(∅): uninformative balanced binary prior

# Canonical per-step reward component keys. Every traced step carries all of
# them (missing = exactly 0.0), so sum(components.values()) == step reward.
COMPONENT_KEYS = ("r_clinical", "r_lesion", "r_evidence", "r_step",
                  "r_revisit", "r_terminal", "r_trunc", "r_invalid")

# V2.1 fractional action table (F1): indices 0..3 fractional, 4..5 absolute
# +-1, 6 SELECT, 7 STOP.
FRAC_ACTIONS = (-1.0 / 16.0, 1.0 / 16.0, -1.0 / 64.0, 1.0 / 64.0)
ACTION_NAMES_V21 = ("-1/16", "+1/16", "-1/64", "+1/64",
                    "-1", "+1", "SELECT", "STOP")
# Legacy V2 absolute action table (M0 reference; fractional=False).
ACTIONS_V2 = [-32, -8, -1, 1, 8, 32, "SELECT", "STOP"]
ACTION_NAMES_V2 = ("-32", "-8", "-1", "+1", "+8", "+32", "SELECT", "STOP")


class MaskedActionError(RuntimeError):
    """Raised when step() receives an action masked by action_mask() while
    full_mask=True (enforced masking: invalid actions are structurally
    impossible, not penalized)."""


def frac_jump(frac: float, n: int) -> int:
    """Depth-relative jump for a fractional action at native depth N.

    jump = round_half_away_from_zero(frac * (N - 1)). Half-away-from-zero is
    used instead of Python's banker's rounding so the conversion table is
    identical on every platform. A return value of 0 means the fraction
    rounds to zero at this N: the action is masked (full mask) or a priced
    no-op (legacy mode) — it is NEVER clamped to magnitude 1.
    """
    x = frac * (n - 1)
    mag = math.floor(abs(x) + 0.5)
    return int(math.copysign(mag, x)) if mag else 0


class OCTNavigationEnvV21(gym.Env):
    """V2.1 navigation environment. See module docstring."""

    metadata = {"render_modes": []}

    def __init__(self, emb_dir: str | Path, split_csv: str | Path,
                 classifier: VolumeClassifier | None = None,
                 max_steps: int = 64, n_slices: int = 512, hist_bins: int = 16,
                 fractional: bool = True, full_mask: bool = True,
                 state_sel: bool = True, legacy_penalties: bool = False,
                 phi_terminal_zero: bool = True,
                 w_clinical: float = 1.0, w_lesion: float = 5.0,
                 beta: float = 0.05, step_cost: float = 0.01,
                 revisit_pen: float = 0.05, w_term_q: float = 1.0,
                 kappa: float = 0.03, trunc_pen: float = 2.0,
                 invalid_pen: float = 0.05,
                 random_start: bool = True, evidence_noise: float = 0.0,
                 device: str = "cpu", gamma: float = 0.99):
        """All reward coefficients are kwargs so sweeps never touch code.
        Defaults are the pinned R12 values (module docstring).
        """
        super().__init__()
        if not full_mask and not legacy_penalties:
            raise ValueError(
                "legacy (advisory-mask) mode requires legacy_penalties=True: "
                "without enforced masking the duplicate-SELECT and "
                "invalid-STOP penalty branches must exist (V2 semantics).")
        self.emb_dir = Path(emb_dir)
        df = pd.read_csv(split_csv)
        self.df = df[df.labeled].reset_index(drop=True)
        self.cls = classifier
        self.max_steps, self.n = max_steps, n_slices
        self.n_slices = n_slices
        self.hist_bins = hist_bins
        # V2.1 factor flags
        self.fractional = bool(fractional)
        self.full_mask = bool(full_mask)
        self.state_sel = bool(state_sel)
        self.legacy_penalties = bool(legacy_penalties)
        self.phi_terminal_zero = bool(phi_terminal_zero)
        # Reward coefficients (defaults = pinned R12 values)
        self.w_clinical, self.w_lesion = w_clinical, w_lesion
        self.beta = beta                      # r_evidence per unique SELECT
        self.step_cost, self.revisit_pen = step_cost, revisit_pen
        self.w_term_q = w_term_q              # terminal evidence-quality weight
        self.kappa = kappa                    # per-scan evidence cost at STOP
        self.trunc_pen = trunc_pen            # P_trunc: truncation penalty
        self.invalid_pen = invalid_pen        # invalid STOP (k=0), legacy only
        self.gamma = gamma                    # discount (learning + PBRS form)
        self.random_start = random_start
        self.device = device
        # evidence_noise > 0 models uncertain clinical evidence: the probe
        # sees g + (sigma/sqrt(k)) * eps. Default 0.0 = exact deterministic.
        self.evidence_noise = evidence_noise

        self.reward_version = REWARD_VERSION if (
            self.full_mask and not self.legacy_penalties) else "v3-r12-legacy"
        state_dim = EMB_DIM + EMB_DIM + 1 + 1 + hist_bins  # 1042 (V2 core)
        if self.state_sel:
            state_dim += hist_bins + 1                     # H_sel + a_sel
        self.observation_space = spaces.Box(-np.inf, np.inf, (state_dim,),
                                            np.float32)
        self.action_space = spaces.Discrete(N_ACTIONS)

    # --------------------------------------------------------- action table
    @property
    def action_names(self):
        return ACTION_NAMES_V21 if self.fractional else ACTION_NAMES_V2

    def _jump(self, action: int) -> int:
        """Signed jump for a movement action at the CURRENT native depth."""
        if self.fractional:
            if action < 4:
                return frac_jump(FRAC_ACTIONS[action], self.n)
            return -1 if action == 4 else 1
        return int(ACTIONS_V2[action])

    def _landing(self, action: int) -> int:
        """Boundary-clipped landing position of a movement action."""
        return int(np.clip(self.pos + self._jump(action), 0, self.n - 1))

    def move_jumps(self) -> list[int]:
        """The 6 movement jumps at the current native depth (order kept)."""
        return [self._jump(a) for a in range(N_MOVE_ACTIONS)]

    def fractional_aliases(self) -> dict[int, list[int]]:
        """Movement actions sharing the same jump at the current depth.

        Aliasing (e.g. a fractional action coinciding with an absolute +-1 at
        short N) is ALLOWED per protocol but must be reported; this map is
        the report channel (jump -> action indices, only multi-action jumps).
        """
        by_jump: dict[int, list[int]] = {}
        for a in range(N_MOVE_ACTIONS):
            by_jump.setdefault(self._jump(a), []).append(a)
        return {j: acts for j, acts in by_jump.items() if len(acts) > 1}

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
        parts = [self.z[self.pos], self.g, [pos, budget], hist]
        if self.state_sel:
            sel_hist, _ = np.histogram(self.selected, bins=self.hist_bins,
                                       range=(0, self.n), density=False)
            sel_hist = sel_hist / max(1, sel_hist.sum())
            a_sel = 1.0 if self.pos in self.selected_set else 0.0
            parts += [sel_hist, [a_sel]]
        return np.concatenate(parts).astype(np.float32)

    def probe_feats(self) -> torch.Tensor:
        """Evidence-pool features fed to the classifier (noisy probe).

        Noise sigma/sqrt(k): mean of k iid noisy observations averages down.
        With evidence_noise=0 (default) this is exactly g.
        """
        k = max(1, len(self.selected))
        g = self.g
        if self.evidence_noise > 0:
            g = g + (self.evidence_noise / np.sqrt(k)) * \
                self.np_random.standard_normal(g.shape).astype(np.float32)
        return torch.from_numpy(g).float().unsqueeze(0)

    def _logprob_true(self) -> float:
        """L(S) = log P(y_true | mean-pooled S) under the frozen probe.

        POOLED decision quality — used ONLY by the terminal terms (valid STOP
        and forced terminal at truncation). Never queried on the empty set.
        """
        if self.cls is None or len(self.selected) == 0:
            return 0.0
        with torch.no_grad():
            out = self.cls(self.probe_feats())
            logp = torch.log_softmax(out, dim=-1)
            val = logp[self.label] if logp.dim() == 1 else logp[0, self.label]
        return val.item()

    def _logprob_true_scan(self, pos: int) -> float:
        """log P(y_true | z_pos) under the frozen probe — PER-SCAN evidence.

        Used ONLY by the per-step clinical channel: r_clinical =
        w_clinical * (this - log 0.5).
        """
        if self.cls is None:
            return 0.0
        z = self.z[pos]
        if self.evidence_noise > 0:
            z = z + self.evidence_noise * \
                self.np_random.standard_normal(z.shape).astype(np.float32)
        with torch.no_grad():
            out = self.cls(torch.from_numpy(z).float().unsqueeze(0))
            logp = torch.log_softmax(out, dim=-1)
            val = logp[self.label] if logp.dim() == 1 else logp[0, self.label]
        return val.item()

    # ---------------------------------------------------------- action mask
    def action_mask(self) -> np.ndarray:
        """Boolean mask (8,).

        full_mask=True (V2.1 F2): SELECT masked iff the current position is
        already selected; STOP masked iff k == 0; a movement action is masked
        iff its clipped landing equals the CURRENT position (this also covers
        fractional actions whose jump rounds to 0 at the current N — stated
        separately per the sealed protocol).

        full_mask=False (legacy V2 semantics, M0/M1): advisory-only — False
        ONLY for the movement action(s) whose clipped landing equals the
        position occupied at t-1 (immediate reversal); step() still executes
        masked actions if the caller ignores the mask.
        """
        mask = np.ones(N_ACTIONS, dtype=bool)
        if self.full_mask:
            for i in range(N_MOVE_ACTIONS):
                jump = self._jump(i)
                # fractional zero-rounding is masked explicitly (jump == 0
                # implies landing == pos, so this is subsumed by the landing
                # rule; kept visible for protocol fidelity)
                if jump == 0 or self._landing(i) == self.pos:
                    mask[i] = False
            if self.pos in self.selected_set:
                mask[A_SELECT] = False
            if len(self.selected) == 0:
                mask[A_STOP] = False
        else:
            if self.prev_pos is not None:
                for i in range(N_MOVE_ACTIONS):
                    if self._landing(i) == self.prev_pos:
                        mask[i] = False
        return mask

    # -------------------------------------------------- per-step trace helper
    def _trace(self, action: int, reward: float, components: dict,
               note: str | None = None):
        entry = {
            "t": self.t,
            "action": int(action),
            "action_name": self.action_names[action],
            "pos": self.pos,
            "reward": float(reward),
            "components": {**{k: 0.0 for k in COMPONENT_KEYS},
                           **{k: float(v) for k, v in components.items()}},
        }
        if note:
            entry["note"] = note
        self.action_history.append(int(action))
        self.reward_history.append(entry)

    # ------------------------------------------- R12.1: terminal PBRS closing
    def _phi_closing(self) -> float:
        """Closing PBRS term on the transition INTO the terminal state.

        Protocol C7: Phi(terminal) = 0, so the terminal transition carries
        F = gamma*Phi(terminal) - Phi(S_final) = -w_lesion*Cov(S_final).
        Paid on BOTH the valid-STOP path and the truncation forced-terminal
        path. 0.0 when coverage is undefined (B_v == 0) or when
        phi_terminal_zero=False (legacy R12, M0/M1/M2 OFAT arms).
        """
        if not self.phi_terminal_zero or self.coverage is None:
            return 0.0
        return -self.w_lesion * self.coverage

    # ------------------------------------------------ truncation: forced cls
    def _force_classify(self):
        """Forced final classification from current evidence at truncation.

        Evaluation only (V2 amendment 6 kept): written to episode_log, enters
        every diagnostic metric denominator, never the observation.
        """
        if self.cls is None:
            self.trunc_forced = {"pred": -1, "prob_pred": None,
                                 "prob_correct": None, "correct": None,
                                 "n_selected": len(self.selected)}
            return
        with torch.no_grad():
            out = self.cls(self.probe_feats())
        probs = torch.softmax(out, dim=-1)
        probs = probs if probs.dim() == 1 else probs[0]
        pred = int(probs.argmax().item())
        self.trunc_forced = {"pred": pred,
                             "prob_pred": float(probs[pred]),
                             "prob_correct": float(probs[self.label]),
                             "correct": bool(pred == self.label),
                             "n_selected": len(self.selected)}

    # ------------------------------------------------------------------ gym API
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        idx = self.np_random.integers(len(self.df)) if options is None \
            else options.get("volume_idx", self.np_random.integers(len(self.df)))
        self.z, self.burden, self.label, self.volume_name, self.disease = \
            self._load(idx)
        self.n = int(self.z.shape[0])  # native depth; volumes vary
        self.n_slices = self.n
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
        self.g = np.zeros(EMB_DIM, dtype=np.float32)  # pooled selected features
        self.selected: list[int] = []
        self.selected_set: set[int] = set()
        # Reward state
        self.b_total = float(self.burden.sum())      # B_v: total annotated burden
        self.covered_sum = 0.0                       # sum of unique selected burdens
        # lesion coverage in [0,1]; None = undefined (B_v == 0 — never
        # fabricate a coverage number)
        self.coverage: float | None = 0.0 if self.b_total > 0 else None
        # per-scan clinical evidence state E_t = sum of per-scan evidence
        self.clinical_sum = 0.0
        # escalating revisit state: episodic per-position visit counts
        self.visit_counts = np.zeros(self.n, dtype=np.int64)
        self.visit_counts[self.pos] = 1
        # legacy reversal-mask state: position occupied at t-1
        self.prev_pos: int | None = None
        self.visited_positions = [self.pos]
        self.episode_reward = 0.0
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
        self.trunc_forced: dict | None = None
        return self._state(), {"volume_idx": int(idx), "name": self.volume_name,
                               "label": self.label,
                               "action_mask": self.action_mask()}

    def step(self, action: int):
        action = int(action)
        if not 0 <= action < N_ACTIONS:
            raise ValueError(f"action {action} out of range [0,{N_ACTIONS})")
        if self.full_mask and not self.action_mask()[action]:
            raise MaskedActionError(
                f"action {action} ({self.action_names[action]}) is masked at "
                f"pos={self.pos} k={len(self.selected)}: enforced masking "
                "makes invalid actions structurally impossible")
        r = 0.0
        comps: dict[str, float] = {}
        note: str | None = None
        pos_before = self.pos

        if action == A_STOP:
            if len(self.selected) == 0:
                # invalid STOP. Unreachable under full_mask (masked + raise);
                # legacy mode keeps the V2 penalty branch.
                self.t += 1
                r = -self.invalid_pen - self.step_cost
                comps = {"r_invalid": -self.invalid_pen,
                         "r_step": -self.step_cost}
                note = "invalid_stop_empty_selection"
                # fall through to the shared truncation handling
            else:
                # valid STOP terminates (terminated=True, truncated=False).
                # Consumes no budget and no step cost.
                k = len(self.selected)
                terminated = True
                with torch.no_grad():
                    out = self.cls(self.probe_feats()) \
                        if self.cls is not None else None
                if out is None:
                    pred, correct, prob_pred, prob_correct = -1, False, None, None
                else:
                    probs = torch.softmax(out, dim=-1)
                    probs = probs if probs.dim() == 1 else probs[0]
                    pred = int(probs.argmax().item())
                    correct = (pred == self.label)
                    prob_pred = float(probs[pred])
                    prob_correct = float(probs[self.label])
                # r_terminal = w_term_q * (L(S_final) - log 0.5) - kappa * k
                logp_final = self._logprob_true()
                r = self.w_term_q * (logp_final - LOGP_PRIOR) - self.kappa * k
                comps = {"r_terminal": r}
                # R12.1 (C7): zero the PBRS potential at the terminal state
                phi_close = self._phi_closing()
                if phi_close != 0.0:
                    comps["r_lesion"] = phi_close
                    r += phi_close
                self.episode_reward += r
                self.termination_type = "stop"
                self.terminated_flag = True
                self.stop_pos = self.pos
                self.pred = pred if self.cls is not None else None
                self.prob_pred = prob_pred
                self.prob_correct = prob_correct
                self.correct = bool(correct) if self.cls is not None else None
                self._trace(action, r, comps)
                self.reward_history[-1]["logp_final"] = float(logp_final)
                self.reward_history[-1]["n_selected_at_stop"] = k
                info = self._info()
                info["pred"] = pred
                return self._state(), r, terminated, False, info

        elif action == A_SELECT:
            self.t += 1
            if self.pos not in self.selected_set:
                self.selected.append(self.pos)
                self.selected_set.add(self.pos)
                k = len(self.selected)
                self.g = (self.g * (k - 1) + self.z[self.pos]) / k
                # r_clinical = w_clinical * ℓ_{s_t}: the newly selected scan's
                # own signed evidence vs the uniform prior.
                if self.cls is None:
                    clinical = 0.0  # no classifier: no clinical channel
                else:
                    clinical = self.w_clinical * \
                        (self._logprob_true_scan(self.pos) - LOGP_PRIOR)
                self.clinical_sum += clinical
                # r_lesion = w_lesion * (gamma*Cov(S_t) - Cov(S_{t-1})):
                # exact gamma-aware PBRS, Phi = w_lesion*Cov.
                if self.b_total > 0:
                    self.covered_sum += float(self.burden[self.pos])
                    new_cov = min(1.0, self.covered_sum / self.b_total)
                    lesion = self.w_lesion * (self.gamma * new_cov
                                              - self.coverage)
                    self.coverage = new_cov
                else:
                    lesion = 0.0  # B_v == 0 safeguard: coverage stays undefined
                comps = {"r_clinical": clinical, "r_lesion": lesion,
                         "r_evidence": self.beta, "r_step": -self.step_cost}
                r = clinical + lesion + self.beta - self.step_cost
            else:
                # duplicate SELECT. Unreachable under full_mask (masked +
                # raise); legacy mode keeps the V1/V2 flat penalty branch.
                r = -self.revisit_pen - self.step_cost
                comps = {"r_revisit": -self.revisit_pen,
                         "r_step": -self.step_cost}
                note = "duplicate_select"

        else:  # movement
            jump = self._jump(action)
            target = self.pos + jump
            new_pos = int(np.clip(target, 0, self.n - 1))
            self.t += 1
            if new_pos == self.pos:
                # Clipped/rounded no-op (legacy mode only — full_mask mode
                # raised above): step cost only; NOT a revisit; no visit
                # counted (position never moved).
                r = -self.step_cost
                comps = {"r_step": -self.step_cost}
                note = "boundary_clip" if (target < 0 or target > self.n - 1) \
                    else "zero_rounding_noop"
            else:
                # r_revisit = -revisit_pen * c_t(target): escalating with the
                # number of PRIOR visits to the TARGET position this episode.
                c_t = int(self.visit_counts[new_pos])
                revisit = -self.revisit_pen * c_t
                if c_t > 0:
                    self.n_revisits += 1
                self.pos = new_pos
                self.visit_counts[new_pos] += 1
                self.visited_positions.append(new_pos)
                self.unique_visited.add(new_pos)
                r = -self.step_cost + revisit
                comps = {"r_step": -self.step_cost, "r_revisit": revisit}

        # legacy reversal-mask bookkeeping: position occupied at t-1
        self.prev_pos = pos_before

        # Time-limit truncation: terminated stays False, the truncating
        # transition carries the Pardo-style forced-terminal value
        # r_terminal(current evidence) - trunc_pen, the R12.1 PBRS closing
        # term (Phi(terminal) = 0, protocol C7 — the truncation path zeroes
        # the potential exactly like the STOP path), and a forced final
        # classification is computed for evaluation (episode_log only).
        truncated = False
        if self.t >= self.max_steps:
            truncated = True
            k = len(self.selected)
            if self.cls is not None and k > 0:
                logp_forced = self._logprob_true()
                r_forced = self.w_term_q * (logp_forced - LOGP_PRIOR) \
                    - self.kappa * k
            else:
                # k = 0: L(∅) - log(0.5) = 0 by convention; no classifier:
                # no terminal channel
                logp_forced = None
                r_forced = 0.0
            phi_close = self._phi_closing()
            r += r_forced - self.trunc_pen + phi_close
            comps["r_terminal"] = comps.get("r_terminal", 0.0) + r_forced
            comps["r_trunc"] = -self.trunc_pen
            if phi_close != 0.0:
                comps["r_lesion"] = comps.get("r_lesion", 0.0) + phi_close
            self.termination_type = "truncated"
            self.truncated_flag = True
            self._force_classify()
            self.trunc_forced["forced_terminal_reward"] = float(r_forced)
            if phi_close != 0.0:
                self.trunc_forced["phi_terminal_closing"] = float(phi_close)
            if logp_forced is not None:
                self.trunc_forced["logp_final"] = float(logp_forced)

        self.episode_reward += r
        self._trace(action, r, comps, note=note)
        info = self._info()
        if note == "invalid_stop_empty_selection":
            info["invalid_stop"] = True
        return self._state(), r, False, truncated, info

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
                "inspection_ratio": n_unique / self.n,
                "selection_ratio": len(self.selected) / self.n,
                "budget_ratio": self.t / self.max_steps,
                # final lesion coverage (None = undefined, B_v == 0)
                "lesion_coverage": self.coverage,
                "termination_type": self.termination_type,
                "action_mask": self.action_mask(),
                "episode_reward": self.episode_reward}

    # ------------------------------------------- per-episode logging
    def episode_log(self) -> dict:
        """Complete navigation trace for the current episode.

        "terminated" and "truncated" are logged separately (plus
        "termination_type" in {"stop", "truncated", None}). A truncated
        episode carries "truncation_forced_classification" (evaluation only).
        VISITED and SELECTED are strictly separate.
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
            "action_names": [self.action_names[a] for a in self.action_history],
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
            "clinical_evidence_sum": self.clinical_sum,
            "stop_position": self.stop_pos,
            "prediction": self.pred,
            "prob_pred": self.prob_pred,
            "prob_correct": self.prob_correct,
            "correct": self.correct,
            "truncation_forced_classification": self.trunc_forced,
            "reward_components": components,
            "total_reward": self.episode_reward,
            "terminated": self.terminated_flag,
            "truncated": self.truncated_flag,
        }
