# V2 Experimental Design — DQN-Family Comparison, Baselines, Budgets, Test Discipline, Statistics

**Specialist: EXPERIMENTAL DESIGN (Phases I–O). Status: DRAFT PROPOSAL, no implementation, no training, no TEST access.**
All V2 artifacts to live only under `experiments/v2_patient_clean/`, `results/v2_patient_clean/`, `data/splits/v2/`, and new reports. Nothing here modifies V1 frozen artifacts.

## 0. Design premises inherited from V1 (evidence base)

- Action space: 6 moves {−32,−8,−1,+1,+8,+32} + SELECT + STOP, 8 actions (`src/env/oct_navigation_env.py:31,71-72`), `max_steps=64`, `n_slices=512` (`src/env/oct_navigation_env.py:88`), frozen in all V1 run configs (`runs/5c_level6/C4_step_high/seed1/run_config.json:13-14`).
- Frozen Reward V2 / C4 coefficients: w_clinical 1.0, w_lesion 2.0, step_cost 0.02, revisit_pen 0.05, w_terminal 1.0, invalid_pen 0.05, E_MIN 0.2 (`run_config.json:3-11`; `reports/05c_c7_final_test_protocol.md:32-43`).
- RL hyperparameters: lr 1e-4, γ 0.99, batch 64, buffer 50000, target_sync 500, ε 1.0→0.05 ×0.9995, 5000 episodes, Double+Dueling (`run_config.json:26-35`; `reports/05c_c0_reward_v2_screening_protocol.md:78-92`).
- Validation cadence: every 250 episodes → exactly 20 checkpoint candidates (`05c_c0...:227-232`; `run_config.json:20`).
- V1 failure modes the V2 design must detect: degenerate ~1 selection/volume, premature STOP 84%, zero-selection 3.1%, AMD3702 ±32 oscillation (`reports/05d_a2_adaptivity_results.md:160-175`), adaptivity NOT demonstrated (ibid. :99-104, 138-144).
- Diagnostic ceiling risk: Central-1 and Random-M both hit 21/21 on V1 TEST (`reports/05c_c10_final_test_results.md:80-101`); single central slices are highly informative (`reports/04_single_scan_informativeness.md:52-56`).
- Lesion burden scale: per-slice burden = lesion_pixels/total_pixels (`src/evaluation/lesion_metadata.py:16-29`); raw per-scan burden ≈ ≤0.009, tiny vs w_clinical 1.0 (known state; TEST coverage 0.0068, `05c_c10...:71`).
- Latency: cached-embedding net effect −2.332 ms (DRL slower; `reports/system_evaluation/computational_cost.md:171-173`); encode-on-demand ≈15.59 ms/scan (ibid. :194-197).
- V1 splits are EYE-level with 13 case_ids spanning splits (established fact, per audit) → all V2 splitting must cluster by case_id/patient.

## 1. DQN-family comparison protocol (Exp-V2-A)

**Variants (4):** vanilla DQN, Double DQN, Dueling DQN, Dueling Double DQN. All four are expressible through existing flags (`src/agents/dqn_agent.py:56,61-62,96`; `src/models/dqn.py:15,30`) — no new architectures. Ablation logic: Double isolates overestimation control; Dueling isolates value/advantage decomposition; D3QN is the V1 incumbent (C4 was Double+Dueling, `run_config.json:15-16`).

**Held constant across variants (fairness contract):**
- Same V2 patient-level split (`data/splits/v2/`, cluster by case_id — see §4).
- Same frozen encoder + frozen probe classifier (V1 precedent: classifier MD5-pinned, `05c_c7...:244-248`; V2 must pin its own hash before any run).
- Same env: 8 actions, max_steps 64, N=512 (`oct_navigation_env.py:31,88`).
- Same reward: C4 coefficients carried over ONLY after the reward-scale fix (raw burden ≤0.009 vs w_clinical 1.0 — Reward-V2 specialist's task; if unre-scaled, the lesion term is noise and variant differences will be uninterpretable).
- Same RL hyperparameters and budget: 5000 episodes, val_every 250 (20 scheduled checkpoints), CPU, cached embeddings (`05c_c0...:107-113` confirms the RL loop operates on cached 512-D embeddings, so 4 variants × 3 seeds × 5000 episodes is feasible on CPU; calibrate wall-clock from V1 run durations before launch).
- Same validation schedule: val_seed fixed (V1 used 0), identical volumes × restarts × start positions for all variants (`05c_c0...:96-101`).

**Seeds:** ≥3 fresh training seeds per variant (mirrors Level-6 3-seed confirmation, `05c_c0...:195-197`). Recommend 5 if compute allows; 3 is the pre-registered minimum. Reporting: per-seed metrics + across-seed mean ± std; seeds are training replicates, never biological samples (`05c_c7...:91-93`).

**Selection gates (validation-only, no new inventions):** reuse the B1 Level 1–6 lexicographic hierarchy verbatim (`05c_c0...:177-197`): L1 validity kill-gates (incl. incomplete-cohort rule, truncation ≤0.50, invalid-STOP ≤5%, degeneracy rules), L2 diagnostic competitiveness vs Central-1, L3 lesion relevance above selection-matched Random-K bar, L4 inspection efficiency vs Random-M with the ≤1-volume accuracy trade guard, L5 selection efficiency, L6 cross-seed stability ≥2/3. Checkpoint selection only among the 20 scheduled events; no ad-hoc val evals (`05c_c0...:220-236`). No TEST-derived selection of any kind.

**Fairness caveat to flag:** Dueling nets have slightly more parameters than plain QNet, and vanilla DQN may converge slower — equal episode budget is the pre-registered fairness choice (equal env interactions), not equal wall-clock or equal parameters. Acknowledge in the report; do not "equalize" post-hoc.

## 2. Baselines (Exp-V2-B, evaluation-only)

| Baseline | Definition | Budget forcing | Deployable? |
|---|---|---|---|
| Full | all N slices pooled through probe classifier (V1 upper reference) | N/A | yes (reference) |
| Random-K | K uniform w/o replacement, seed-pinned, 1000 draws (mirrors A2, `05c_c0...:150-153`) | native | yes |
| Uniform-K | K evenly spaced indices {⌊(i+0.5)N/K⌋} | native | yes |
| Central-K | K consecutive slices centered at N//2 (extends Phase-4 Central-1, `04...:52-56`) | native | yes |
| Oracle Top-K (coverage) | top-K slices by ground-truth lesion burden (masks) | native | **NO — evaluation-only** |
| Oracle Top-K (diagnostic) | top-K slices by frozen probe true-class probability | native | **NO — evaluation-only** |

Oracle baselines follow the Phase-4 precedent: Oracle-1 was explicitly labeled "POST-HOC, NOT DEPLOYABLE" (`04...:52`). Oracles bound what any selection policy could achieve; they must never appear in deployable-method claims, and mask-derived oracles must never touch reward/training.

**Literature-proposed selection baseline (deferred to Scout A):** the harness interface is specified now so any finding plugs in without redesign:
- Contract: `select(volume_embedding_path, K, seed) -> list[int]` of slice indices; deterministic given seed; budget-forced at every K in §3; no access to masks or labels at inference (if the literature method uses labels/masks, it is classified as oracle-tier and flagged non-deployable).
- If the method requires training (learned selector), the interface gains `fit(train_split, val_split)` with the same patient split and a frozen seed; it is tuned on validation only.
- Each baseline is registered with name, version/commit or paper citation, and seed constants in the V2 registry before any evaluation.

## 3. Same-budget comparison (Exp-V2-C)

**Budget grid:** K ∈ {1,2,5,10,20,40}. Upper bound 40 < max_steps 64 keeps budgets inside the V1 episode horizon; K=1 and K=2 bracket the V1 observed n_selected ≈1.06 (`05c_c10...:69`).

**Budget forcing by method:**
- Random/Uniform/Central/Oracle-K: native (indices drawn/derived at exactly K).
- **DRL: prefix evaluation of recorded trajectories (preferred, no retraining).** For each frozen trajectory, form the selected-prefix sets S₁⊂S₂⊂… (first j unique successful SELECTs) and score the classifier on S_K for each K. This uses the policy's own ranking (visit order = learned priority) without modifying the env or reward.
- Force-STOP at K (intervening on the live policy) is **rejected as primary**: it creates off-policy state distributions the Q-net never saw, conflating navigation quality with intervention artifacts. Permitted only as a pre-registered secondary sensitivity analysis.

**Critical design risk (must be flagged to Reward-V2 specialist):** the V1 policy selects ≈1 scan/volume (`05c_c10...:69`), so DRL prefix curves at K≥2 were nearly vacuous in V1. The same-budget comparison is only meaningful if V2's reward produces multi-selection behavior. Pre-registered gate: if >50% of validation trajectories have <2 unique selections for a variant, that variant's K≥2 curve points are reported as UNDEFINED (denominator preserved per the A1 incomplete-cohort rule, `05c_c0...:134-141` — never dropped), and the variant fails L1-style degeneracy screening.

**Metrics per (method, K):** accuracy, balanced accuracy, per-class recall, macro-F1, ROC-AUC (when defined — else reported "undefined", `05c_c7...:146-148`); lesion coverage (Recall@K = fraction of volume lesion burden covered; Precision@K = fraction of selected slices with burden>0); n_visited, n_selected, InspectionRatio, SelectionRatio; latency in BOTH settings (cached embeddings; encode-on-demand at 15.6 ms/skipped-scan amortized, `computational_cost.md:194-197`).

**Curve specs:** (a) accuracy vs K per method; (b) lesion Recall@K vs K; (c) AUC vs K; (d) efficiency–coverage frontier: coverage vs InspectionRatio (the Phase-4-identified real question, `04...:136-139`); (e) latency vs K in both settings. DRL appears as its prefix curve; heuristics and oracles as native curves; Full as a horizontal reference line.

**CIs:** patient-level cluster bootstrap, resampling case_ids (all of a patient's volumes move together), 10000 draws, frozen seed (propose BOOTSTRAP_SEED = 44, reused from the frozen V1 constant, `05c_c7...:161-166`), 95% percentile intervals. The unit is the PATIENT — never volumes, restarts, or seed×volume combinations (`05c_c7...:168-170, 92-93`). Report CIs on curves at every K, not just the primary K.

## 4. Test-set discipline (mirroring C7/C10)

- **V2 TEST is FINAL and sealed** from split creation. New file: `data/splits/v2/TEST_ACCESS_LOG.md` — append-only; every access records date (UTC), operator, purpose, artifact hash touched, and authorizing protocol section. Precedent for one-time unseal with timestamp: `05c_c10...:16, 172-173`.
- **Validation-only tuning rule:** all variant selection, checkpoint selection, reward decisions, thresholds, and margins use train/val only (V1 binding rule, `05c_c0...:369-374`). Split construction itself (case_id clustering, leakage assertion: 0 shared case_ids between any two splits) is done before sealing and is the only permitted TEST metadata access (row counts + ID-column checks only — logged).
- **Freeze protocol (reuse the C7 pattern verbatim, adapted):**
  1. Freeze protocol doc BEFORE TEST access; document explicitly does not authorize access (`05c_c7...:5-9, 355-358`).
  2. Freeze final config + exactly the chosen model replicates with expected path + SHA-256 per checkpoint; hash mismatch → STOP before TEST (`05c_c7...:57-83`). Add classifier hash pin (`05c_c7...:244-248`).
  3. Freeze evaluation semantics: greedy policy, deterministic restarts per volume, volume→patient aggregation rule (see open decision below), frozen eval seed, zero-select invariant (`05c_c7...:104-119`).
  4. Freeze statistics: bootstrap seed, N=10000, patient-cluster unit, primary metric and NI margin (§6) — before unseal.
  5. Dedicated TEST evaluator requiring basename `test.csv`, rejecting val.csv before read, no training, no checkpoint selection (`05c_c7...:296-324`), with unit + synthetic-equivalence tests and an independent read-only audit BEFORE unseal (`05c_c7...:327-334`).
  6. One-time unseal; all replicates reported regardless of outcome; an unfavorable result remains final (`05c_c7...:283-289`).
- **Carry forward the C10 cautions:** degenerate bootstrap at ceiling is not certainty (`05c_c10...:114-120`); CI containing zero is not equivalence (`05c_c7...:186-188`); small-cohort granularity (V1: 1 volume = 4.8 pts, `05c_c10...:149`).
- **Power sizing (new for V2):** target TEST ≥ 40 patients (1 patient ≈ 2.5 pts) and pre-register the sizing rationale against the NI margin in §6. V2's patient-level split removes leakage-inflated accuracy, so expect scores well below the V1 ceiling — the NI framework (not superiority) is the right primary frame.

**Open decision for the team (flag):** volume→patient diagnostic aggregation (mean of volume probabilities vs majority vote vs any-positive rule) must be pre-registered before unseal; V1 had no such rule because the volume was the unit.

## 5. Navigation-quality metrics and trajectory visualization

**Metrics (all per volume → per patient → cohort, per class separately — the AMD/DME asymmetry is real: AMD needs PED-bearing central slices, DME is separable almost everywhere, `04...:61-65, 112-119`):**
- InspectionRatio = n_unique_visited/N; SelectionRatio = n_selected/N (`05c_c7...:152-157`).
- Precision@K and Recall@K vs lesion masks (burden > 0 = positive; `lesion_metadata.py:16-29`).
- n_revisits, revisit fraction vs a frozen uniform-random-action reference (V1 thresholds: >0.20 warning, >1/3 severe, `05c_c0...:160-163`; V1 TEST range 0.107–0.454, `05c_c10...:105-108`).
- Episode length (n_steps), truncation fraction, invalid-STOP fraction, zero-selection fraction.
- STOP position: distribution of terminal slice index (histogram per class), and steps-to-first-SELECT.
- Oscillation index: count of immediate A→B→A revisit cycles (the AMD3702 ±32 failure signature, `05d_a2...:160-164`) — pre-register the detector definition, don't eyeball it post-hoc.

**Trajectory-visualization plan — exactly 5 pre-registered case types:** (1) AMD success, (2) DME success, (3) diagnostic failure, (4) oscillation/truncation, (5) premature STOP (<2 selections). Selection rule frozen in advance (e.g., per-class extreme of a documented criterion, following Phase-4's "selected by documented criterion" precedent, `04...:149-152`) — no narrative cherry-picking. Each panel: slice index vs step trace, lesion-burden profile underlay, SELECT markers, STOP/truncation marker, classifier true-class probability at each visited slice. Exemplars come from validation during development; TEST exemplars only in the final report, chosen by the same frozen rule.

## 6. Statistical comparison plan

- **Primary metric (pre-registered):** lesion coverage (Recall@K) at matched budget, primary K = 5, DRL-best-variant vs strongest deployable baseline (expected: Central-K or Uniform-K). Superiority claimed iff the paired patient-cluster bootstrap 95% CI of the difference excludes 0.
- **Co-primary guard:** diagnostic accuracy non-inferiority vs the same baseline. **Proposed NI margin Δ = 0.05**, justified three ways: (i) it matches the spirit of the frozen B1 L4 trade guard "never trade >1/18 accuracy" (≈0.056, `05c_c0...:190-193`); (ii) at the proposed ≥40-patient TEST, 0.05 ≈ 2 patients — the smallest margin coarser than cohort granularity would be meaningless; (iii) Phase-4/C10 showed ceiling saturation (`04...:52-56`; `05c_c10...:97-101`), so a tighter margin would be untestable. Decision rule: one-sided 95% CI lower bound of (DRL − baseline) > −0.05. This margin MUST be ratified in the frozen TEST protocol before unseal.
- **Method:** paired patient-level cluster bootstrap (same patients evaluated under every method; resample case_ids, 10000 draws, seed 44), percentile CIs of differences. Secondary families (other K values, per-class recalls, AUC, efficiency metrics) reported with Holm correction within each family; all methods × all K reported in full — no cherry-picking, and negative results are limitations, not omissions (V1 precedent: revisit behavior reported "whether favorable or unfavorable", `05c_c7...:262-270`).
- **Across-seed:** per-seed primary estimates + mean ± SD across the ≥3 replicates; method-level claim requires ≥2/3 seed stability (Level-6 pattern, `05c_c0...:195-197`).

## 7. Risks and fallbacks

| Risk | Evidence | Fallback |
|---|---|---|
| Degenerate policy recurs (~1 selection) | V1: n_selected 1.058, premature STOP 84% (`05c_c10...:69`; known state) | L1-style minimum-selection gate (§3); reward re-scale is a hard dependency; if all 4 variants degenerate, report coefficient-sensitivity as the scientific outcome (V1 precedent: "no valid configuration" acceptable, `05c_c0...:213-216`) |
| Zero-selection trajectories make coverage unevaluable | §14A A2/B NOT_EVALUABLE (`05d_a2...:82-96, 111-124`) | Keep the conservative completeness rule BUT pre-register a secondary lenient analysis (zero-select = coverage 0, kept in denominator) so a single oscillating volume can't void the whole analysis as it did in §14A |
| Oscillation → truncation | AMD3702 ±32 (`05d_a2...:160-164`) | oscillation index metric (§5); revisit penalty already in reward; do NOT add post-hoc anti-oscillation hacks after seeing results |
| Diagnostic ceiling hides differences | `05c_c10...:97-101` | patient-level split lowers ceiling; primary metric is coverage/efficiency, not accuracy (NI framing); if ceiling persists on V2 TEST, claim efficiency only |
| Bootstrap degeneracy at ceiling | `05c_c10...:114-120` | report degeneracy explicitly; no certainty claims; consider exact binomial CIs as pre-registered secondary |
| DRL prefix curve sparse at high K | n_selected ≈1 in V1 | UNDEFINED-with-denominator-preserved reporting (§3); never interpolate |
| Latency claims setting-dependent | net −2.33 ms cached vs ~15.6 ms/scan on-demand (`computational_cost.md:171-197`) | always report both settings; claim latency only in the encode-on-demand setting |
| Scout A baseline needs training | unknown until Scout A reports | harness interface already includes fit() hook (§2); if it needs GPU/large data, downgrade to oracle-tier descriptive |
| Volume→patient aggregation undefined | new in V2 | must be frozen pre-unseal (§4 open decision) |
| 4 variants × 3 seeds × 5000 episodes wall-clock | CPU-only environment | calibrate from V1 run durations; if infeasible, reduce to 3 variants (drop vanilla DQN — least scientifically central) rather than cutting seeds below 3 |

## 8. Items other specialists/user should challenge

1. **NI margin 0.05** is my proposal, not inherited — must be ratified before TEST unseal; clinicians may demand tighter (0.03) or accept looser.
2. **Primary K = 5** is arbitrary within the grid; if V2 policies stabilize at higher n_selected, primary K should be re-fixed (validation data only) before unseal.
3. **Prefix evaluation assumes visit order = priority ranking**; a policy that selects good slices late is penalized. The force-stop sensitivity analysis partially covers this.
4. **5000-episode budget matched to V1** favors the incumbent D3QN; vanilla DQN may be under-trained at equal episodes.
5. **Reward-scale dependency**: this whole plan assumes the lesion-term re-scaling happens; without it the 4-variant comparison measures noise.
6. **TEST ≥40 patients** may be infeasible given the 104-volume V1 corpus (established fact); if the V2 corpus isn't larger, recompute the margin/granularity tradeoff before freezing.
