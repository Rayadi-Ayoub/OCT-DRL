# V2 Navigation Quality + Trajectory Visualization (Phase L)

**Scope.** Navigation-quality metrics and trajectory visualizations for the
frozen V2 final model — Dueling Double DQN, Reward-V3 R12
(`w_clinical=1.0, w_lesion=5.0, beta=0.05, step_cost=0.01, revisit_pen=0.05,
w_term_q=1.0, kappa=0.03, trunc_pen=2.0, invalid_pen=0.05, gamma=0.99,
max_steps=64`), three equal seeds — computed from the frozen validation
traces `runs/v2_patient_clean/R12_lesion5_ptrunc2_gamma099/seed{0,1,2}/val_traces_ep5000.jsonl`
(18 volumes × 3 restarts × 3 seeds = 162 episodes) plus the post-hoc
per-scan lesion-burden vectors in `data/embeddings_v2/`. No training, no
classifier queries, no RNG (fully deterministic). The TEST split was never
read (refused by name in the script). All three seeds are reported as
equals.

**Script / artifacts.**
`experiments/v2_patient_clean/analysis/navigation_quality_v2.py` →
`results/v2_patient_clean/navigation/navigation_metrics.json` +
`results/v2_patient_clean/navigation/figures/` (5 PNGs, dark, 150 dpi).

**Reconstruction validation.** Per-step positions are reconstructed from
`start_pos` + `action_sequence` under the env's transition rules
(moves `{-32,-8,-1,+1,+8,+32}` with boundary clipping; SELECT/STOP/invalid
actions do not move the agent) and validated against the logged
`visited_indices`, `n_unique_visited`, `selected_indices`, `n_steps`, and
final-STOP action on **all 162 traces (0 mismatches)**. Recomputed
burden-mass coverage matches the logged `lesion_coverage` to ≤1e-6 on every
trace.

## Metric definitions (plain)

- **InspectionRatio** = unique visited positions / volume depth (env
  convention; boundary-clipped non-moves do not count).
- **SelectionRatio** = unique selected scans / volume depth.
- **revisit_rate** = `n_revisits / n_steps`.
- **stop_step_norm** = `stop_step / 64` — *when* in the budget the agent
  stopped (stopped episodes only). **stop_pos_norm** = stop
  position / 511 — *where* it stopped.
- **lesion coverage** = burden-mass coverage = Σ burden[selected] / Σ burden,
  capped at 1 (identical to the env's `lesion_coverage`).
- **Precision@K** = fraction of the K selected scans with burden > 0 (null
  when K = 0). **Recall@K** = fraction of burden-positive scans selected.
  K = the actual selections of each episode. (Explicitly **not**
  burden-mass-weighted; mass coverage is reported separately as lesion
  coverage.)
- **premature STOP** = valid STOP with `n_selected < 2` (V1 failure-mode
  definition, `reports/system_evaluation/security_safety_audit.md` §4b).
- **oscillation** = immediate A→B→A reversal in the per-step position
  sequence.
- **accuracy_restarts** below is per-RESTART terminal correctness; the
  headline per-volume numbers (12/16/13 of 18) come from restart-averaged
  probabilities and are not recomputed here.

## Headline numbers (54 restarts per seed; pooled n = 162)

| metric | seed0 | seed1 | seed2 | pooled |
|---|---|---|---|---|
| valid-STOP rate | 0.444 | 0.741 | 0.870 | 0.685 |
| truncation rate | 0.556 | 0.259 | 0.130 | 0.315 |
| mean unique selected | 3.44 | 3.87 | 3.81 | 3.71 |
| SelectionRatio | 0.0067 | 0.0076 | 0.0075 | 0.0072 |
| mean unique visited | 26.3 | 19.8 | 21.6 | 22.6 |
| InspectionRatio | 0.051 | 0.039 | 0.042 | 0.044 |
| mean revisits / episode | 9.17 | 5.02 | 5.04 | 6.41 |
| revisit rate (per step) | 0.159 | 0.087 | 0.094 | 0.113 |
| mean episode length (of 64) | 59.8 | 57.2 | 53.7 | 56.9 |
| stop_step_norm (stopped only) | 0.851 | 0.856 | 0.815 | 0.837 |
| stop_pos_norm (stopped only) | 0.321 | 0.536 | 0.486 | 0.468 |
| invalid-STOP total (rate/step) | 185 (0.058) | 59 (0.018) | 16 (0.005) | 260 (0.027) |
| lesion coverage (burden mass) | 0.0101 | 0.0120 | 0.0123 | 0.0115 |
| Precision@K | 0.424 | 0.456 | 0.486 | 0.456 |
| Recall@K | 0.010 | 0.013 | 0.013 | 0.012 |
| premature STOPs (of 54) | 6 | 1 | 4 | 11 (6.8%) |
| K = 0 episodes | 3 | 3 | 0 | 6 (3.7%) |
| per-restart accuracy | 0.63 | 0.81 | 0.70 | 0.72 |

Per class (pooled): AMD mean n_selected 3.91 / coverage 0.0128 / stop rate
0.69; DME 3.40 / 0.0094 / 0.68 — no strong class asymmetry in navigation
behavior.

**Action distribution (share of all executed actions, pooled):**
SELECT **0.461**, −32 0.115, −1 0.096, +32 0.090, −8 0.069, +1 0.066,
+8 0.062, STOP 0.040. Per-seed SELECT share: 0.350 / 0.545 / 0.496.

**Duplicate-SELECT finding:** of 4,303 executed SELECT actions only 601 were
novel — **3,702 (86.0%) were duplicate SELECTs** of an already-selected scan
(per seed: 83.7% / 87.7% / 85.9%). The flat −0.06 duplicate-SELECT cost is
being used as a cheap wait/burn action.

**First-SELECT vs max-burden position (Spearman, episodes with K ≥ 1):**
seed0 ρ = −0.06 (p = 0.67, n = 51); seed1 ρ = −0.09 (p = 0.51, n = 51);
seed2 ρ = −0.17 (p = 0.21, n = 54); pooled ρ = −0.11 (p = 0.19, n = 156).
**No evidence** that the first selected scan is positionally aligned with
the maximum-burden scan.

**Oscillation: none.** Zero of 162 episodes contain an immediate A→B→A
reversal — the Amendment-7 reversal mask blocked 4,574 immediate-reversal
actions at selection time across the 162 episodes, so the V1 AMD3702-style
±32 oscillation mechanism is mechanically suppressed. Revisits still occur
via longer loops (max 47 in one episode); per the pre-registered fallback,
the oscillation panel shows the highest-revisit episode instead.

## Trajectory figures (results/v2_patient_clean/navigation/figures/)

Selection criteria frozen in the script *before* inspection of outcomes
beyond the criterion itself; ties broken by (seed, volume_idx, restart_id)
ascending. Each panel: position-vs-step trace over the horizontal
lesion-burden underlay (width = normalized burden, aligned to the B-scan
axis), start dot, SELECT stars, STOP ✕ / truncation ◆, max-burden dashed
line.

| panel | file | case | criterion | what it shows |
|---|---|---|---|---|
| AMD success | `traj_amd_success_AMD0401_seed0r0.png` | AMD0401, seed0 r0, STOP @54, correct, k=5, cov 0.05 | correct valid-STOP AMD; max coverage, tie-break shortest | sweeps down into the burden band (211–280), selects inside it, ends near the max-burden scan (252) |
| DME success | `traj_dme_success_DME1301_seed2r1.png` | DME1301, seed2 r1, STOP @61, correct, k=3, cov 0.01 | correct valid-STOP DME; max coverage, tie-break shortest | dwells at the burden band edge (~240), selects 3 scans near/inside the band, then drifts to the volume top before STOP |
| failure | `traj_failure_DME1601_seed1r0.png` | DME1601, seed1 r0, STOP @45, **WRONG**, k=6, cov 0.05 | wrong prediction; prefer valid-STOP, then highest confidence in the wrong answer | descends into the burden band (174–280) and selects 6 scans including the max-burden region — the navigation gathered lesion evidence and the pooled probe still called it AMD: failure is downstream of selection, not caused by missing the lesion |
| oscillation → highest-revisit fallback | `traj_highest_revisit_AMD3002_seed0r1.png` | AMD3002, seed0 r1, truncated, correct, k=2, **47 revisits** | no A→B→A episode exists; max revisits | starts on the max-burden scan (341), two SELECTs near it, then a long jagged drift with repeated ±8/±32 loop revisits until truncation — masking removed 2-cycles, not loop-shaped dithering |
| early STOP | `traj_early_stop_AMD3002_seed1r1.png` | AMD3002, seed1 r1, STOP @36, correct, k=4 | smallest stop_step among valid-STOP episodes, tie-break fewest selections | the *earliest* STOP in all 162 episodes still spends 36/64 steps; tours 215–460, selects 4, stops at the volume top |

## Honest reading

**Versus V1 (preliminary, leaky-split artifacts — cited only as qualitative
contrast; all V1 magnitudes were measured on the leaky split and "must be
re-measured" per `reports/swarm_solution_review.md` §1):** V1's policy was
degenerate — mean ≈ 1.06 selections/volume, ≈ 4 unique visits,
InspectionRatio ≈ 0.0084, mean episode length 7.5–8.5 steps, **84.0%
premature STOP** (136/162 trajectories STOPped with < 2 selections;
`reports/05d_a2_adaptivity_results.md`:168-175,
`reports/system_evaluation/security_safety_audit.md`:241), 3.1%
zero-selection, and the AMD3702 ±32 oscillation. V2-R12 ends that degeneracy
in kind: 3.71 selections (3.5× V1), 22.6 unique visits (IR 0.044, 5× V1),
premature STOP down to 6.8% of episodes (11/162), and zero immediate-reversal
oscillations. These are descriptive contrasts across different splits and
reward systems — not a paired statistical comparison.

**What V2 navigation actually looks like.** The policy is a *budget-filling*
policy: mean episode length 56.9/64, valid STOPs arrive at 84% of the budget
on average (earliest: step 36), and 31.5% of episodes never STOP at all
(forced classification at truncation; seed0 truncates 55.6%). The budget is
largely burned on duplicate SELECTs (86% of SELECT actions) and, for seed0,
invalid STOPs (185 counts, 5.8% of its steps — it has learned the −0.06
invalid-STOP as another cheap wait). So "learned STOP" is real but *late*:
the agent uses evidence accumulation until the truncation backstop looms.

**Lesion targeting is weak but above chance.** Burden-mass coverage is tiny
in absolute terms (pooled 0.0115) yet sits above the matched Random-K bar by
+0.003…+0.005 (frozen screening numbers, seed-dependent), and Precision@K =
0.456 vs a chance level of ≈ 0.16–0.26 (burden-positive scan fraction per
volume, 68–133 of 512) — selected scans are enriched for lesion-bearing
scans roughly 2–3× over chance. Recall@K = 0.012 is structurally near zero:
with K ≈ 4 against 68–133 burden-positive scans per volume, scan-count
recall cannot exceed ≈ 0.05; the lesion reward drives *mass* coverage, not
scan-count recall. First-SELECT position is uncorrelated with the
max-burden position (pooled ρ = −0.11, p = 0.19) — targeting, where it
happens, is not concentrated in the first pick.

**Seed variance is material.** STOP rate 44%→87%, truncation 56%→13%, and
invalid-STOP totals 185→16 across seed0→seed2 while selection/coverage
metrics move little; the three seeds are behaviorally distinct equals, which
is why no "best seed" is quoted.

**Caveats.** val n = 18 volumes (11 AMD / 7 DME) × 3 restarts; per-restart
statistics treat restarts as episodes (they share volume and burden
profile). No bootstrap CIs are attached here — this phase is descriptive;
inferential claims (case-key-clustered, seed 44) belong to the statistical
comparison phases. K = 0 episodes (6/162) yield Precision@K = null by
definition and their forced classifications score the empty evidence pool.
All numbers derive from frozen trace records; the classifier checkpoint was
never loaded.
