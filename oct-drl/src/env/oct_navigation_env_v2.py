"""Gymnasium environment for adaptive B-scan navigation — V2 (patient-clean) rebuild.

NEW FILE (Phase E, V2 Environment Engineer assignment). Self-contained module:
it imports only the frozen probe class and the action table from ``src.*`` and
never modifies any V1 file. It mirrors ``OCTNavigationEnv``'s audited Phase-1.5
semantics (reports/01_5_environment_correction.md) with the binding V2
amendments 3, 5, 6 and 7 applied. The V1 environment
(src/env/oct_navigation_env.py) is preserved untouched.

One episode = one OCT volume. The agent moves along the B-scans, SELECTs
informative ones, and STOPs when it has enough evidence.

  state  = [ z_t (512) | g_t (512) | p_t (1) | budget_left (1) | visited_hist (16) ]
           (1042-dim; ground-truth mask/burden/label NEVER enter the observation)
  action = 0..5 move {-32,-8,-1,+1,+8,+32} | 6 SELECT | 7 STOP

--------------------------------------------------------------------------------
Amendment 5 — Gymnasium termination semantics
--------------------------------------------------------------------------------
  * STOP with k >= 1 unique selections: terminated=True,  truncated=False.
  * Time limit (t reaches max_steps):  terminated=False, truncated=True.
  The two flags are returned separately per the Gymnasium API and are logged
  separately in episode_log() ("terminated", "truncated", "termination_type").
  Replay code must bootstrap through truncation (done = terminated only).
  Invalid STOP (k == 0) keeps Phase-1.5 fix-A semantics: invalid action,
  -invalid_pen, one step of budget consumed, NO termination, no classification.

--------------------------------------------------------------------------------
Amendment 7 — immediate-reversal masking (MECHANICAL SAFEGUARD ONLY)
--------------------------------------------------------------------------------
action_mask() -> boolean array of shape (8,). The movement action whose
boundary-clipped landing position equals the position the agent occupied at
t-1 (the immediate reversal of the previous step) is masked False; every
other action is True. The mask is included in every info dict and in the
reset info. The mask is ADVISORY: step() still executes a masked action if
the caller ignores it. It is a mechanical safeguard against the observed
2-cycle oscillation pathology only — it is NOT claimed to solve navigation,
off-distribution value extrapolation, or any credit-assignment problem.

--------------------------------------------------------------------------------
Amendments 3+6 — Reward V3 (parametrized; every term documented with its math)
--------------------------------------------------------------------------------
Reconciled against the normative spec reports/v2_reward_design.md §1 (see the
"Reconciliation record" section appended there). Let S_t = set of unique
selected B-scan positions after step t, k = |S_t|. TWO distinct log-probability
quantities are used and must not be conflated:

  ℓ_i    = log P(y_true | z_i) − log(0.5)      PER-SCAN signed evidence of scan
           i against the uniform balanced prior, under the FROZEN probe.
           ℓ_i > 0 iff scan i alone favors the true class over chance;
           ℓ_i < 0 for misleading scans. Used ONLY in the per-step clinical
           channel (accumulated unboundedly: E_t = Σ_{i∈S_t} ℓ_i).
  L(S)   = log P(y_true | mean-pool({z_i : i in S}))   POOLED decision quality
           under the FROZEN probe. Used ONLY in the terminal terms (the actual
           diagnostic decision); L(∅) := log(0.5) by convention (the probe is
           never queried on the empty set, so L(∅) − log(0.5) = 0).
  Cov(S) = (1/B_v) * Σ_{i∈S} burden_i                  fraction of the volume's
           total annotated burden B_v covered by S, in [0,1]
  c_t(p) = number of PRIOR visits to position p this episode

Per-step clinical (per-scan sum E_t) and terminal (pooled L(S_final)) are
DIFFERENT quantities by construction — the former pays for evidence
acquisition, the latter for decision quality — so the V2-old "double-count"
flag is resolved: nothing is paid twice for the same quantity.

Per-step reward (component keys in parentheses; the traced components of every
step sum EXACTLY to the step reward):

  successful unique SELECT:
      r_clinical(t) = w_clinical · ℓ_{s_t}  =  w_clinical · (E_t − E_{t−1})
          Each novel SELECT is credited with ITS OWN scan's signed evidence
          against the uniform prior (spec §1 Term 1). This replaces the
          telescoping pooled-difference form w_clinical·(L(S_t) − L(S_{t−1})):
          the cumulative channel Σ_t r_clinical = w_clinical·Σ_i ℓ_i is a sum
          over per-scan evidence, NOT a difference of a bounded state function,
          so it is unbounded (grows linearly in k for above-chance scans) and
          self-taxing (confidently wrong scans pay strongly negative ℓ).
          No max(0, ·), no running-max, no clamp, no ceiling or floor.
      r_lesion(t)   = w_lesion · (γ · Cov(S_t) − Cov(S_{t−1}))
          Exact γ-aware potential-based reward shaping with potential
          Φ(S) = w_lesion · Cov(S) (Ng, Harada & Russell, ICML 1999):
          F = γ·Φ(s') − Φ(s), policy-invariant in expectation under the γ
          sweep (amendment 4). Reduces to plain w_lesion·ΔCoverage at γ = 1.
          Novel-only by construction (S holds unique positions), normalized
          to [0,1]; B_v == 0 ⇒ r_lesion = 0 (coverage undefined). Post-hoc
          masks/burden enter ONLY this reward term, never the state.
      r_evidence(t) = + beta          (evidence-count bonus; default 0.05)
      r_step        = − step_cost     (every budget-consuming action)

  duplicate SELECT (V1 semantics kept):
      r = − revisit_pen  − step_cost      (flat penalty, no state change)

  movement to target position p:
      r_step(t)    = − step_cost
      r_revisit(t) = − revisit_pen · c_t(p)     (escalating, episodic: the
          penalty scales with the number of prior visits to the TARGET
          position; first visit c_t = 0 ⇒ no penalty)
      boundary-clipped non-move (Phase-1.5 fix C): − step_cost only, never a
      revisit, no visit counted.

  valid STOP (k ≥ 1) — terminated:
      r_terminal = w_term_q · (L(S_final) − log 0.5)  −  κ · k
          Pooled evidence-quality payoff minus an explicit per-scan evidence
          cost. −κ·k is the real per-scan evidence gradient the old flat
          ±1·efficiency term lacked (kappa default 0.03, constructor kwarg).
          The valid STOP itself consumes no budget and no step cost.

  invalid STOP (k = 0) — does NOT terminate (Phase-1.5 fix A kept):
      r = − invalid_pen  − step_cost

  time-limit truncation (t == max_steps, not terminated):
      the truncating transition carries
          r_trunc_total = r_terminal(current evidence) − trunc_pen
                        = [w_term_q · (L(S_final) − log 0.5) − κ · k] − trunc_pen
      i.e. a Pardo-style forced-terminal value: truncation pays EXACTLY the
      valid-STOP terminal at the same evidence minus the pre-registered
      penalty (trunc_pen default 1.0, constructor kwarg, PRE-REGISTERED — to
      be tuned on validation only; candidate set {0.5, 1.0, 2.0}). With k = 0
      the forced terminal is 0 by the L(∅) convention. terminated stays False
      so replay targets bootstrap correctly (done = terminated = False,
      truncated = True; bootstrap value = the forced-terminal value above, not
      0). A forced final classification from the current evidence pool is
      computed and written to episode_log()["truncation_forced_classification"]
      — evaluation only; it enters every diagnostic metric denominator but
      never the observation.

Invalid actions (out-of-bounds move → boundary clip, invalid STOP, duplicate
SELECT) keep the V1 penalties/semantics as documented above.

Default coefficients (all constructor kwargs; spec §1.3 R0_ref values):
  w_clinical=1.0, w_lesion=2.0, beta=0.05, step_cost=0.01, revisit_pen=0.05,
  w_term_q=1.0, kappa=0.03, trunc_pen=1.0, invalid_pen=0.05, gamma=1.0,
  evidence_noise=0.0 (exact deterministic evidence by default).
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
N_MOVE_ACTIONS = 6

REWARD_VERSION = "v3"
LOGP_PRIOR = float(np.log(0.5))  # ℓ(∅): uninformative balanced binary prior

# Canonical per-step reward component keys. Every traced step carries all of
# them (missing = exactly 0.0), so sum(components.values()) == step reward.
COMPONENT_KEYS = ("r_clinical", "r_lesion", "r_evidence", "r_step",
                  "r_revisit", "r_terminal", "r_trunc", "r_invalid")


class OCTNavigationEnvV2(gym.Env):
    """V2 (patient-clean) navigation environment. See module docstring."""

    metadata = {"render_modes": []}

    def __init__(self, emb_dir: str | Path, split_csv: str | Path,
                 classifier: VolumeClassifier | None = None,
                 max_steps: int = 64, n_slices: int = 512, hist_bins: int = 16,
                 w_clinical: float = 1.0, w_lesion: float = 2.0,
                 beta: float = 0.05, step_cost: float = 0.01,
                 revisit_pen: float = 0.05, w_term_q: float = 1.0,
                 kappa: float = 0.03, trunc_pen: float = 1.0,
                 random_start: bool = True, evidence_noise: float = 0.0,
                 device: str = "cpu", invalid_pen: float = 0.05,
                 gamma: float = 1.0):
        """All reward coefficients are kwargs so validation sweeps never touch
        code. Defaults are the pre-registered V3 values (module docstring).

        emb_dir accepts the V2 embedding directory (e.g. data/embeddings_v2)
        via the same pattern as V1; split_csv must be a V2 patient-clean split
        (data/splits/v2/{train,val}.csv; NEVER test.csv for tuning).
        """
        super().__init__()
        self.emb_dir = Path(emb_dir)
        df = pd.read_csv(split_csv)
        self.df = df[df.labeled].reset_index(drop=True)
        self.cls = classifier
        self.max_steps, self.n = max_steps, n_slices
        self.n_slices = n_slices
        self.hist_bins = hist_bins
        # Reward V3 coefficients
        self.w_clinical, self.w_lesion = w_clinical, w_lesion
        self.beta = beta                      # r_evidence per unique SELECT
        self.step_cost, self.revisit_pen = step_cost, revisit_pen
        self.w_term_q = w_term_q              # terminal evidence-quality weight
        self.kappa = kappa                    # per-scan evidence cost at STOP
        self.trunc_pen = trunc_pen            # pre-registered truncation penalty
        self.invalid_pen = invalid_pen        # invalid STOP (k=0) penalty
        self.gamma = gamma                    # discount (learning + PBRS form)
        self.random_start = random_start
        self.device = device
        # evidence_noise > 0 models uncertain clinical evidence: the probe sees
        # g + (sigma/sqrt(k)) * eps. Default 0.0 = exact deterministic evidence.
        self.evidence_noise = evidence_noise

        state_dim = EMB_DIM + EMB_DIM + 1 + 1 + hist_bins  # 1042
        self.observation_space = spaces.Box(-np.inf, np.inf, (state_dim,),
                                            np.float32)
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
            # log_softmax is numerically stabilized internally (log-sum-exp).
            logp = torch.log_softmax(out, dim=-1)
            val = logp[self.label] if logp.dim() == 1 else logp[0, self.label]
        return val.item()

    def _logprob_true_scan(self, pos: int) -> float:
        """log P(y_true | z_pos) under the frozen probe — PER-SCAN evidence.

        Used ONLY by the per-step clinical channel: r_clinical =
        w_clinical · (this − log 0.5). A single scan is a single noisy
        observation, so evidence_noise applies at full sigma (sigma/sqrt(1));
        with the default evidence_noise=0 this is exact and deterministic.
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

    # ------------------------------------------- Amendment 7: reversal masking
    def action_mask(self) -> np.ndarray:
        """Boolean mask (8,). False ONLY for the movement action(s) whose
        boundary-clipped landing position equals the position occupied at t-1
        (immediate reversal). Advisory mechanical safeguard — step() does not
        enforce it. Everything else (including SELECT/STOP) is always True.
        """
        mask = np.ones(N_ACTIONS, dtype=bool)
        if self.prev_pos is not None:
            for i in range(N_MOVE_ACTIONS):
                landing = int(np.clip(self.pos + ACTIONS[i], 0, self.n - 1))
                if landing == self.prev_pos:
                    mask[i] = False
        return mask

    # -------------------------------------------------- per-step trace helper
    def _trace(self, action: int, reward: float, components: dict,
               note: str | None = None):
        entry = {
            "t": self.t,
            "action": int(action),
            "action_name": ACTION_NAMES[action],
            "pos": self.pos,
            "reward": float(reward),
            "components": {**{k: 0.0 for k in COMPONENT_KEYS},
                           **{k: float(v) for k, v in components.items()}},
        }
        if note:
            entry["note"] = note
        self.action_history.append(int(action))
        self.reward_history.append(entry)

    # ------------------------------------------------ truncation: forced cls
    def _force_classify(self):
        """Forced final classification from current evidence at truncation.

        Evaluation only (amendment 6): written to episode_log, enters every
        diagnostic metric denominator, never the observation. The Pardo-style
        forced-terminal value r_terminal(current evidence) − trunc_pen IS paid
        on the truncating transition (see step()); this classification is the
        scored diagnostic prediction behind that value. With k=0 the evidence
        pool is the zero vector (the episode failed to gather evidence — that
        IS the outcome).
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
        self.n = int(self.z.shape[0])  # volumes vary (e.g. 305..512 B-scans)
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
        # Reward V3 state
        self.b_total = float(self.burden.sum())      # B_v: total annotated burden
        self.covered_sum = 0.0                       # sum of unique selected burdens
        # lesion coverage in [0,1]; None = undefined (B_v == 0 — never
        # fabricate a coverage number)
        self.coverage: float | None = 0.0 if self.b_total > 0 else None
        # per-scan clinical evidence state E_t = Σ_{i∈S_t} ℓ_i (E_0 = 0);
        # accumulated unboundedly — NOT a bounded pooled state function
        self.clinical_sum = 0.0
        # escalating revisit state: episodic per-position visit counts
        self.visit_counts = np.zeros(self.n, dtype=np.int64)
        self.visit_counts[self.pos] = 1
        # Amendment 7 state: position occupied at t-1 (None before step 1)
        self.prev_pos: int | None = None
        self.visited_positions = [self.pos]
        self.episode_reward = 0.0
        # Phase-1.5 fix E / Phase-2 tracking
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
        # Amendment 5: termination flags tracked (and logged) separately
        self.terminated_flag = False
        self.truncated_flag = False
        # Amendment 6: forced classification at truncation (evaluation only)
        self.trunc_forced: dict | None = None
        return self._state(), {"volume_idx": int(idx), "name": self.volume_name,
                               "label": self.label,
                               "action_mask": self.action_mask()}

    def step(self, action: int):
        action = int(action)
        a = ACTIONS[action]
        r = 0.0
        comps: dict[str, float] = {}
        note: str | None = None
        pos_before = self.pos

        if a == "STOP":
            if len(self.selected) == 0:
                # Phase-1.5 fix A (kept): invalid STOP — no termination, no
                # classification, penalty + step cost, budget consumed
                # (truncation backstop below still applies).
                self.t += 1
                r = -self.invalid_pen - self.step_cost
                comps = {"r_invalid": -self.invalid_pen,
                         "r_step": -self.step_cost}
                note = "invalid_stop_empty_selection"
                # fall through to the shared truncation handling
            else:
                # Amendment 5: valid STOP terminates (terminated=True,
                # truncated=False). Consumes no budget and no step cost.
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
                # r_terminal = w_term_q · (L(S_final) − log 0.5) − κ · k
                # (POOLED decision quality — a different quantity from the
                # per-scan clinical sum E_t, paid once at decision time)
                logp_final = self._logprob_true()
                r = self.w_term_q * (logp_final - LOGP_PRIOR) - self.kappa * k
                self.episode_reward += r
                self.termination_type = "stop"
                self.terminated_flag = True
                self.stop_pos = self.pos
                self.pred = pred if self.cls is not None else None
                self.prob_pred = prob_pred
                self.prob_correct = prob_correct
                self.correct = bool(correct) if self.cls is not None else None
                self._trace(action, r, {"r_terminal": r})
                self.reward_history[-1]["logp_final"] = float(logp_final)
                self.reward_history[-1]["n_selected_at_stop"] = k
                info = self._info()
                info["pred"] = pred
                return self._state(), r, terminated, False, info

        elif a == "SELECT":
            self.t += 1
            if self.pos not in self.selected:
                self.selected.append(self.pos)
                k = len(self.selected)
                self.g = (self.g * (k - 1) + self.z[self.pos]) / k
                # r_clinical = w_clinical · ℓ_{s_t} — the NEWLY SELECTED scan's
                # own signed evidence vs the uniform prior (spec §1 Term 1).
                # Accumulates unboundedly (E_t = Σ ℓ_i); no max(0,·), no
                # running-max, no clamp.
                if self.cls is None:
                    clinical = 0.0  # no classifier: no clinical channel
                else:
                    clinical = self.w_clinical * \
                        (self._logprob_true_scan(self.pos) - LOGP_PRIOR)
                self.clinical_sum += clinical
                # r_lesion = w_lesion · (γ·Cov(S_t) − Cov(S_{t−1})) — exact
                # γ-aware PBRS, Φ = w_lesion·Cov; reduces to ΔCoverage at γ=1;
                # novel-only (selected holds unique positions)
                if self.b_total > 0:
                    self.covered_sum += float(self.burden[self.pos])
                    new_cov = min(1.0, self.covered_sum / self.b_total)
                    lesion = self.w_lesion * (self.gamma * new_cov
                                              - self.coverage)
                    self.coverage = new_cov
                else:
                    lesion = 0.0  # B_v == 0 safeguard: coverage stays undefined
                # r_evidence = +beta per successful unique SELECT
                comps = {"r_clinical": clinical, "r_lesion": lesion,
                         "r_evidence": self.beta, "r_step": -self.step_cost}
                r = clinical + lesion + self.beta - self.step_cost
            else:
                # duplicate SELECT (V1 semantics kept): flat penalty, never
                # re-enters selected/g, never re-earns clinical/lesion reward.
                r = -self.revisit_pen - self.step_cost
                comps = {"r_revisit": -self.revisit_pen,
                         "r_step": -self.step_cost}
                note = "duplicate_select"

        else:  # movement
            target = self.pos + a
            new_pos = int(np.clip(target, 0, self.n - 1))
            self.t += 1
            if new_pos == self.pos and (target < 0 or target > self.n - 1):
                # Phase-1.5 fix C (kept): boundary-clipped non-move. Step cost
                # only; NOT a revisit; no visit counted (position never moved).
                r = -self.step_cost
                comps = {"r_step": -self.step_cost}
                note = "boundary_clip"
            else:
                # r_revisit = −revisit_pen · c_t(target): escalating with the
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

        # Amendment 7 bookkeeping: position occupied at t-1 for the NEXT mask.
        self.prev_pos = pos_before

        # Amendment 5+6: time-limit truncation — terminated stays False, the
        # truncating transition carries the Pardo-style forced-terminal value
        # r_terminal(current evidence) − trunc_pen, and a forced final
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
                # k = 0: L(∅) − log(0.5) = 0 by convention (probe never
                # queried on the empty set); no classifier: no terminal channel
                logp_forced = None
                r_forced = 0.0
            r += r_forced - self.trunc_pen
            comps["r_terminal"] = r_forced
            comps["r_trunc"] = -self.trunc_pen
            self.termination_type = "truncated"
            self.truncated_flag = True
            self._force_classify()
            self.trunc_forced["forced_terminal_reward"] = float(r_forced)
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
                # Amendment 7: mask exposed every step
                "action_mask": self.action_mask(),
                "episode_reward": self.episode_reward}

    # ------------------------------------------- per-episode logging
    def episode_log(self) -> dict:
        """Complete navigation trace for the current episode.

        Amendment 5: "terminated" and "truncated" are logged separately (plus
        "termination_type" in {"stop", "truncated", None}). Amendment 6: a
        truncated episode carries "truncation_forced_classification" (forced
        final classification from current evidence — evaluation only).
        VISITED (observed while navigating) and SELECTED (explicitly retained
        for classification) are strictly separate.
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
            "reward_version": REWARD_VERSION,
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
            # E_T = Σ_{i∈S_T} ℓ_i — unbounded per-scan clinical evidence sum
            "clinical_evidence_sum": self.clinical_sum,
            "stop_position": self.stop_pos,
            "prediction": self.pred,
            "prob_pred": self.prob_pred,
            "prob_correct": self.prob_correct,
            "correct": self.correct,
            "truncation_forced_classification": self.trunc_forced,
            "reward_components": components,
            "total_reward": self.episode_reward,
            # Amendment 5: logged separately
            "terminated": self.terminated_flag,
            "truncated": self.truncated_flag,
        }
