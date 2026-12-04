# Phase 1 — SELECT/STOP Semantic Audit

Project: *Deep Reinforcement Learning for Adaptive OCT Scan Analysis*
Date: 2026-10-15
Scope: environment semantics + V1 algorithm identity. **No checkpoints modified. No retraining. No reward changes.**

Reproduce: `PYTHONPATH=. .venv/bin/python scripts/audit_select_stop.py` (raw trace: `reports/audit_raw.json`), `.venv/bin/python -m pytest tests/ -v`

---

## 1. Exact V1 RL algorithm identity

**V1 = Dueling Double DQN** (all three components: DQN + Double-DQN target + Dueling architecture).

## 2. Evidence for the identity

| # | Source | Observation |
|---|--------|-------------|
| 1 | `checkpoints/agent.pt` state_dict keys | `body.0.weight/bias, body.2.weight/bias, value.weight/bias, advantage.weight/bias` — exactly the `DuelingQNet` module layout. A plain `QNet` would show `net.*`. Backup `backups/v1_checkpoints/agent.pt` is byte-identical (same keys, same `steps=52037`). |
| 2 | `src/training/train_rl.py` @ V1 commit `71f4c94` | `--double` `action="store_true", default=True`; `--dueling` `action="store_true", default=True`. No config files exist (`configs/` is empty) and no CLI override was recorded → both flags were True. |
| 3 | `src/agents/dqn_agent.py` `learn()` with `double=True` | Target = `q_target(s2).gather(1, q(s2).argmax(1))` — online network selects the action, target network evaluates it. That is the Double-DQN decoupling; with `double=False` it would be `q_target(s2).max(1)`. |
| 4 | `src/models/dqn.py` `DuelingQNet.forward` | `value(h) + advantage(h) - advantage(h).mean()` — identifiability-correct dueling head. |
| 5 | `scripts/eval_agent.py` | Loads `agent.pt` into `DQNAgent(..., dueling=True)` and `load_state_dict` succeeds — architecture match. |

The Phase-0 audit's phrase "V1 DQN" was shorthand for the *file/class names* (`dqn.py`, `DQNAgent`), not an architectural claim. RESULTS.md (line 47, 51) already records "Dueling Double DQN" / "Double+Dueling". **The project history inconsistency is resolved: the original reports were correct; the Phase-0 note was imprecise.** No numerical result is affected by the label.

## 3. SELECT semantics (verified by execution)

- Appends `pos` to `selected` **only if not already present**; consumes one budget step (`t += 1`).
- Updates the pooled feature vector `g ← (g·(k−1) + z[pos])/k` (running mean over selected slices).
- Reward = `w_clinical·Δlogprob(true class) + w_lesion·novel_burden`, where `novel_burden = max(0, burden[pos] − covered_burden)` and Δlogprob is computed **after** pooling the new slice.
- First SELECT on AMD0101@256: `r = −0.5431` (logprob gain −0.56ish with mild single-slice confidence + lesion 2.0×0.017).
- Duplicate SELECT (same position): `selected` unchanged, `g` unchanged, flat `−revisit_pen` (−0.05), budget still consumed — every time (cases 05/06).

## 4. STOP semantics (verified by execution)

- Sets `terminated=True`; classifies `probe_feats()` = `g` (the pooled selected vector) through the frozen classifier; reward = `w_terminal · (±1) · max(0.2, 1 − len(selected)/max_steps)`.
- STOP itself does **not** consume budget (`t` unchanged) and does **not** add anything to `selected`.
- STOP after 1 select (AMD0101): `r = +0.9844 = 1·(1−1/64)` ✓. STOP with 0 selects on AMD0101: `r = −1.0` (wrong, efficiency 1.0).

## 5. Behavior with zero selected scans

**The classifier is always invoked, even when `selected == []`.** At reset `g = zeros(512)` and, with `evidence_noise=0`, `probe_feats()` returns exactly that zero vector. The frozen `VolumeClassifier` maps the zero vector to a **constant prediction: DME (class 1) on every one of the 65 train volumes** (logits are a fixed pair; `argmax = 1` deterministically). Accuracy of this zero-information prediction on train = **0.400** = the DME base rate (26/65).

Measured per-case (AMD0101, label 0): reset → STOP → pred DME, wrong, `r = −1.0`.
On a DME volume (VOL: label 1): reset → STOP → pred DME, **correct, `r = +1.0`** — a full-reward terminal with zero information gathered (audit case 01b).

## 6. Exact reason the average selected-scan count is below 1

The environment permits STOP with an empty selection, and the terminal reward then scores an all-zero feature vector through the classifier. Because the frozen head's zero-input bias is **always DME**, zero-select STOP is reward-optimal on the 26/65 DME train volumes (+1.0, efficiency 1.0, zero steps). On AMD volumes the agent must SELECT ≥1 slice to flip the prediction (single random slice accuracy 0.692; higher on salient slices). The learned mixture is therefore ≈ 40% × 0 selects + 60% × 1 select ≈ **0.6 average** — exactly V1's measured 0.6 — and expected train accuracy ≈ 0.40 + 0.60·0.98 ≈ **0.985**, matching V1's 98.5%.

Crucially, the agent's *observation* contains the clean current-slice embedding `z_t`, so it can decide per volume whether the free DME guess is right **before paying for anything**. "Selected scans" thus overstates information gathering: in ~40% of V1 train episodes the agent selected nothing at all and the "prediction" came from an out-of-distribution zero vector.

## 7. Boundary behavior

Movement uses `np.clip(pos + a, 0, n−1)`: no crashes, positions clamp. **Quirk/bug:** a clamped move that lands on the current position — which is always in `visited_positions` — is charged `step_cost + revisit_penalty` for "revisiting" a slice the agent never left. Verified at both walls: at pos 0, MOVE −1 → `r = −0.06`; at pos 511, MOVE +1 → `r = −0.06` (case 07/08). Net effect: the walls are over-penalized, discouraging ±1 moves near boundaries independently of exploration value.

## 8. Duplicate SELECT behavior

Not double-counted in `selected` or `g` (guard `if self.pos not in self.selected`); counted in budget (`t += 1`); flat −0.05 each time. Third duplicate: same −0.05 (case 06). Semantics are self-consistent and match spec intent.

## 9. Max-episode termination behavior

At `t == max_steps`: `truncated=True`, `terminated=False`, **no prediction and no terminal reward** — only accrued step costs (case 09: 64 moves, reward −0.64 pure step cost). Note for eval accounting: `scripts/eval_agent.py::run_episode` computes a prediction at truncation from whatever `g` is — so a hypothetical never-select, never-stop episode would be *scored* from the zero vector (DME) even though the env never produced a terminal reward. Impact on V1 ≈ nil (V1 episodes ended by STOP in ~2–16 steps), but the eval-side path is undocumented.

## 10. Unit-test results

`tests/test_env_semantics.py` — **18 passed, 0 failed** (pytest 9.1.1, ~3.3 s). Coverage: reset, movement, left/right boundary (incl. false-revisit quirk), move-revisit penalty, SELECT pool update, duplicate SELECT, lesion-only reward with `cls=None`, STOP with zero/one/multiple selections, STOP-does-not-select, STOP without classifier, max-episode truncation, additive reward bookkeeping, efficiency floor, final-classifier-input identity, zero-vector determinism. Tests are hermetic (synthetic embeddings, seeded stub classifier).

## 11. Discovered issues (ranked)

1. **Zero-select STOP classifies an out-of-distribution zero vector** → constant DME prediction → free terminal reward on 40% of train volumes. Semantic hole; this is the mechanism behind the degenerate <1-select policy. Not a crash — a reward shortcut.
2. **Boundary clamp charges a false revisit penalty** (step_cost + revisit_pen for not moving). Affects policy near walls; should be corrected in any v2 env.
3. **Eval-side truncation path** scores truncated episodes from current `g` without an env terminal step (documented above; low impact).
4. Cosmetic: `visited_positions` is an unbounded chronological list with duplicates (fine at max_steps=64).

## 12. Are the V1 results affected?

- **Identity label:** corrected (§1–2) — no numerical impact.
- **Headline numbers (98.5% @ 0.6 slices train, etc.):** internally valid *given this environment*; the agent genuinely converged to the reward-optimal policy, which is itself a finding. But the "<1 selected scan" metric must not be reported as evidence of informative B-scan selection: ~40% of episodes encode zero scanned information and ride the classifier's zero-input bias. The V1 numbers are reproducible and stay frozen in `results/v1_original/`; their *interpretation* changes.
- **No checkpoint, split, or eval number is invalidated by a code defect.** The env behaves as coded; the code's semantics are what this audit pinned down.

## 13. Must the environment be corrected before retraining?

**Yes — for the thesis claims.** As coded, any retrain with the same SELECT/STOP semantics admits a reward-optimal no-information policy, independent of reward weights: the agent can satisfy the terminal objective on DME volumes with zero selections. Experiments meant to demonstrate adaptive navigation / clinically informative B-scan selection (the core contribution) will keep collapsing to this attractor unless the empty-selection terminal path is addressed. Candidate corrections (decision deferred to Phase 2, per directive — **not implemented here**):

- STOP with `selected == []` → terminal reward 0 (or invalid-action), forcing ≥1 selection;
- min-k terminal gate (queued exp 2) — same effect, plus aggregation pressure;
- sensor noise on observations (queued exp 3b);
- plus, independently: fix the boundary false-revisit charge.

The four queued legacy experiments remain **not started**, as instructed. Reward untouched. V1 artifacts untouched. Stopping here as ordered.
