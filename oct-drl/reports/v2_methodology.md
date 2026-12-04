# V2 (Patient-Clean Rebuild) — Methodology

**Status: FROZEN methodology record, 2026-10-25.** Companion to
`reports/v2_final_test_protocol.md` (frozen TEST protocol; TEST still
sealed). Every quantitative claim below is validation-only and cites the
artifact it was verified against. No TEST file was read for any number in
this document.

## (a) Objective

The contribution of this work is the **DRL adaptive navigation, selection,
and stopping policy** for 3D OCT volumes: an agent that moves through a
512-slice volume, SELECTs a small number of B-scans as evidence, and decides
when to STOP and emit a diagnosis. **Classification is downstream
evaluation**, not the contribution: a frozen probe classifier turns the
selected evidence into a diagnosis so that navigation quality can be scored.
Accordingly the method is judged on navigation metrics (inspection and
selection efficiency, lesion coverage above matched random, stopping
behavior) with diagnostic metrics as context, never the reverse.

## (b) Dataset and provenance

Source: AMD/DME 3D OCT release (Huang et al., Scientific Data; figshare DOI
10.6084/m9.figshare.30582035). The released archive holds **192 volumes**
(104 labeled: 62 AMD + 42 DME; 88 unlabeled), verified 1:1 against
`data/processed/*.npz` (`reports/v2_provenance.md` §1). The publication's
224-volume cohort is short **32 volumes in the release — all unlabeled**;
the labeled cohort is complete at volume, eye, and patient level, so the
classification evidence is unaffected (ibid. §5).

Naming grammar (verified against all 192 raw stems): `(AMD|DME)(CC)(E)(P)` —
2-digit case number, Eye ID (always 0 in the release), Picture ID ∈ {1,2,3}
= same-eye repeat scan. The grouping unit is therefore the **case key =
disease + 2-digit case number = one eye**: **135 case keys**, behind which
sit ≈ 120 true patients (bounded 119–125; ibid. §4, §6). V2 splits
(`data/splits/v2/`): 130 train volumes (65 labeled) / 30 val (18 labeled) /
32 test (21 labeled, 13 AMD / 8 DME)
(`reports/v2_patient_split_audit.md`, split table).

**Split-level disclosure (binding):** all same-eye repeats are co-split, so
the catastrophic V1 leakage class is removed — but ~16 fellow-eye pairs
exist in the source dataset, are unidentifiable from the release, and an
expected **~8.3 pairs (~6.6 in the labeled pools) straddle V2 splits**. The
split is **case/eye-level clean, not strictly patient-level clean**
(`reports/v2_provenance.md` §6). All clustering and inference is
case-key-clustered with this caveat.

## (c) The V1→V2 leakage correction

The V1 splits leaked at the case-key level: **29 of 135 case keys (21.5% of
the cohort) spanned more than one V1 split** — 13 labeled keys (AMD08, 19,
24, 28, 29, 32, 33, 35, 36, 37; DME06, 07, 32) plus 16 unlabeled — meaning
same-eye repeat scans appeared on both sides of the train/test boundary
(`reports/v2_patient_split_audit.md`). All V1 numbers, including the V1
final TEST result (`reports/05c_c10_final_test_results.md`), are therefore
**preliminary only** and are never cited as clean evidence. V2 rebuilt the
split with the case key as the atomic unit; the 21-volume labeled V2 TEST
cohort is genuinely unseen by every V2 training and selection procedure.

## (d) Visual pipeline

**Encoder + probe:** a ResNet18 encoder produces a cached 512-D embedding
per B-scan (`data/embeddings_v2/`); a probe head (512→128→2 MLP) is trained
on **V2 train only** (65 labeled volumes + unlabeled-pool encoder
pretraining; architecture/hyperparameters unchanged from V1;
`experiments/v2_patient_clean/train_v2_classifier.py`, seed 20261024) and
hash-pinned as `checkpoints/v2/classifier.pt`, **MD5
`9fd5392341f14204cb4a7b10e7047af9`** (recomputed and confirmed 2026-10-25).

**Honest clean number vs the leaky one:** the pinned V2 probe reaches
**val accuracy 0.667 / AUC 0.933** (best-epoch record in
`checkpoints/v2/classifier.sidecar.json`; corroborated by the dense pooled
ceiling 12/18 = 0.667 in
`results/v2_patient_clean/saturation/saturation_summary.json`). The V1
leaky-split probe showed val 0.966 / AUC 1.000 (`RESULTS.md`;
`reports/RECOVERY_VERIFICATION.md` §5, val_acc 0.9655). The gap is the
measured cost of removing same-eye leakage; all V2 equilibria and
coefficient selections are valid only under the hash-pinned probe
(R6 probe-coupling rule, `reports/v2_reward_design.md` §5).

## (e) Environment V2 and Reward V3

**Environment** (`src/env/oct_navigation_env_v2.py`): one episode = one
labeled V2-train volume. State is **1042-dim** = [current-slice embedding
z_t (512) | pooled selected embedding g_t (512) | position p_t (1) |
budget-left (1) | 16-bin visit histogram]; ground-truth mask/burden/label
never enter the observation. Actions: moves {−32, −8, −1, +1, +8, +32},
SELECT, STOP (8 total). `max_steps = 64`.
**Terminated** (Gymnasium `terminated=True`) = valid STOP with k ≥ 1
selections; **truncated** (`truncated=True`) = budget exhaustion, which
triggers a **forced final classification** from the evidence collected so
far. **Immediate-reversal masking** (amendment 7) is a mechanical MDP
support at train and eval time. Unlabeled volumes are never episodes
(binding restriction §5-R4: 65 labeled train volumes only).

**Reward V3** (full math in `reports/v2_reward_design.md` §1; summarized
precisely):

```
r_t = w_clinical · ℓ_{s_t}        [novel SELECT]   per-scan evidence, ℓ_i = log(C·p_true(z_i))
    + β                           [novel SELECT]   evidence-count bonus
    + w_lesion · (γ·Cov(S_t) − Cov(S_{t−1}))  [novel SELECT]   γ-exact PBRS lesion shaping
    − λ                           [every budget-consuming step]
    − μ · c_t                     [genuine revisit or duplicate SELECT; c_t = visit count]
    + w_q·(L(S) − log(1/C)) − κ·k        [valid STOP]   pooled terminal decision quality − evidence cost
    + w_q·(L(S) − log(1/C)) − κ·k − P_trunc   [truncation]   same terminal minus explicit penalty
    − ι                           [invalid STOP]
```

- The clinical channel pays each SELECT its **own scan's signed evidence**
  against the uniform prior — unbounded and self-taxing (confidently wrong
  scans pay negative) — replacing the telescoping V2-old pooled-logp
  difference.
- The lesion term is the **exact γ-aware PBRS form** (policy-invariant
  under the γ sweep); `B_v = 0` → term ≡ 0 and coverage is logged
  **undefined**, never fabricated.
- Truncation is strictly worse than STOPping at the same state by exactly
  `P_trunc`, with bootstrap-correct replay targets (Pardo et al. 2018).
- Anchors `w_clinical = w_q = 1.0` fix the units (nats of true-class
  log-evidence); no arbitrary rescaling.

## (f) The degeneracy mechanism — evidence

**Telescoping bound (why V2-old collapsed to 1-scan policies).** Under
V2-old the clinical channel was a telescoping series bounded by
`w_clinical·log 2 ≈ 0.6932` independent of k: one confident scan exhausted
the entire channel. Measured on the frozen V1 C4 policies: max observed
episode sum = 0.69315 exactly, 67% of episodes within 0.02 of the bound
(`reports/v2_reward_design.md` §2.1). The reward surface made k = 1 the
rational optimum on ~78% of volumes — an identity, not an exploration
failure.

**Stop-economics re-measurement on clean V2**
(`results/v2_patient_clean/analysis/v3_stop_economics_train.json`, 65
labeled train volumes, exact arithmetic, no rollouts): under the
`uniform` k-scan policy, mean argmax-k moved from **1.8 (V2-old) to 13.5
(V3 R0_ref)** and `frac k=1 optimal` fell from 0.754 to 0.154; under the
greedy policies V2-old concentrated at k = 1 (66–86% of volumes) while V3
pushed to the k_max = 20 cap — the SELECT-spam boundary the κ/β
counterweights and gate G1(b) exist to control. Telescoping is gone; the
new failure boundary is over-selection, which the screening grid priced.

## (g) Training and selection protocol

Mirroring the C0-screening discipline, all selection on validation only:

1. **Screening:** exactly **11 configurations** (R0_ref + OFAT neighbors +
one spam stress test; frozen matrix in `reports/v2_reward_design.md` §3.1),
2000 episodes, seed 0, lexicographic gates G0/G1/G2/G3, no scalar score
(`results/v2_patient_clean/analysis/screening_gates.json`).
2. **Full-budget check:** R6/R7/R9 at 5000 episodes, seed 0
(`.../full_budget_gates.json`).
3. **Amendment round:** R11/R12 (w_lesion 5.0, P_trunc 2.0; γ 1.0 vs 0.99),
2000 episodes, seed 0 (`.../amendment_round_gates.json`).
4. **Ratified Amendment A2** (`reports/v2_reward_design.md` §8): the
   original G0 anchors were provably unattainable under the clean probe
   (the dense pooled ceiling itself is 12/18 with DME recall 3/7
   majority-vote) and were recalibrated ceiling-relative — val accuracy ≥
   **11/18**, DME recall ≥ **3/7**, other sub-gates unchanged. A2 also
   confirmed **P_trunc = 2.0** (the only pre-registered candidate producing
   majority-STOP behavior) and set the γ rule.
5. **Finalists:** R12, R11, R6 at 5000 episodes × seeds {0, 1, 2}
   (`.../finalist_gates.json`). **R12 selected**; **γ = 0.99 by the
   amendment-4 rule**: R12 beat R11 on the G2 lexicographic key on all 3
   seeds (≥2/3 seed-stability satisfied; `finalist_gates.json:gamma_selection`).
6. **DQN-family ablation (Exp-V2-A)** at frozen R12 coefficients
   (`.../dqn_family_gates.json`): dueling+double (the incumbent) tops the
   G2 mean order; removing the dueling head (v_ddqn) raised the truncation
   rate by **+0.265 ± 0.028, same sign on all three seeds** — a paired,
   seed-stable behavioral effect, reported as an effect size (no
   significance claim, per the n = 3 seed convention).

Final frozen configuration: **R12_lesion5_ptrunc2_gamma099** —
Dueling Double DQN; w_clinical 1.0, w_lesion 5.0, β 0.05, λ 0.01, μ 0.05,
w_q 1.0, κ 0.03, P_trunc 2.0, ι 0.05, γ 0.99, max_steps 64; incumbent B2
hyperparameters (lr 1e-4, batch 64, replay 50k, target sync 500,
ε 1.0→0.05 ×0.9995).

## (h) Evaluation framework

All evaluation is volume-level (restart probabilities → mean → one
prediction per volume; volume = statistical unit):

- **Baselines** (`experiments/v2_patient_clean/eval_baselines_v2.py`):
  `full_volume` (dense ceiling), `random_k` (1000 seeded draws, seed 42),
  `uniform_k` (Uniform-1 == Central-1, asserted), `central_k`,
  `probe_topk` (+ p_AMD-ranked sensitivity), **`ORACLE_burden_topk`
  (NEVER-DEPLOYABLE** — ground-truth burden ranking, evaluation-only upper
  bound), and **Attention-MIL** (gated-attention, Ilse et al. 2018;
  66,755 parameters; trained on the 65 V2-train bags only, fixed 200-epoch
  budget, **no val-based checkpoint selection** — val is report-only).
- **Budget curves** at K ∈ {1, 2, 5, 10, 20, 40}, with DRL prefix-at-K
  replay-verified against the frozen traces (hard-asserted for all 162
  validation traces).
- **Uncertainty:** case-key-clustered bootstrap, 10000 draws, seed 44,
  95% percentile, descriptive only; the val cohort has 17 case-key clusters
  (the AMD30 pair AMD3001/AMD3002 moves together in every resample).
- **Navigation metrics** per the frozen definitions in
  `results/v2_patient_clean/navigation/navigation_metrics.json`
  (InspectionRatio, SelectionRatio, revisit rate, premature STOP, duplicate
  SELECT, stop-step normalization, oscillation/short-period cycles).
- **Failure taxonomy:** the eight failure modes of
  `results/v2_patient_clean/systems/failure_analysis_v2.json`, plus
  calibration (10-bin ECE, Brier).
- **Systems evaluation:** latency (10 warmup + 30 measured runs,
  `results/v2_patient_clean/systems/latency_v2.json`) and robustness-lite
  (worst V1 condition only, gaussian noise σ = 5,
  `.../robustness_v2.json`).

## (i) Validation-state results summary (artifact numbers only)

Diagnostic ceiling and baselines (val, 18 labeled volumes, 11 AMD / 7 DME;
`results/v2_patient_clean/baselines/budget_curves_summary.json` and
`.../attention_mil_summary.json`):

| Method | Val accuracy | Notes |
|---|---|---|
| full_volume (dense ceiling) | 12/18 (0.667), AUC 0.857 | DME recall 1/7 pooled |
| central_k K=1 (Central-1) | 11/18 (0.611) | DME recall 0/7 |
| uniform_k K=2 | 13/18 (0.722) | best fixed low-K |
| random_k K=2 | 0.677 (draw expectation) | seed 42, 1000 draws |
| probe_topk (any K) | 11/18 (0.611) | DME recall 0/7 at all K |
| ORACLE_burden_topk K=5 | 12/18 (0.667) | NEVER-DEPLOYABLE upper bound |
| Attention-MIL bag-level | 15/16/15 of 18 per seed (mean 0.852, CI [0.686, 1.0]) | strong competitor |
| MIL attention-topK K=10 | seed-mean 0.907 (range 0.833–0.944) | |
| **DRL R12 (native budget ≈ 3.4–3.9 scans)** | **12/16/13 of 18 per seed** | AUC 0.714/0.883/0.766 |

DRL navigation and behavior (pooled over 162 frozen val episodes;
`results/v2_patient_clean/navigation/navigation_metrics.json`,
`.../finalist_gates.json`, `.../failure_analysis_v2.json`):

| Metric | Value |
|---|---|
| InspectionRatio (pooled mean) | 0.0441 (per-seed 0.0514 / 0.0387 / 0.0421) |
| n_selected (pooled mean) | 3.71 scans/volume (SelectionRatio 0.00725) |
| Lesion coverage advantage vs matched Random-K | **+0.0035 / +0.0045 / +0.0048** per seed (all positive) |
| STOP rate / truncation rate (pooled) | 0.685 / **0.315** |
| Premature-STOP share of episodes | **6.8%** (11/162) |
| Invalid-STOP rate (pooled mean) | 0.0267 |
| Duplicate-SELECT share of SELECT actions | **86.0%** (3702/4303) |
| Immediate-reversal oscillations | 0 (mask blocked 4574 would-be reversals) |
| Calibration | ECE **0.162**; Brier (full vector) 0.400 |
| Wrong predictions | 13/54 seed×volume predictions; all 54 volumes had mean coverage < 0.1 |

Systems (CPU, torch 2.14.1+cpu, 8 threads;
`.../latency_v2.json`, `.../robustness_v2.json`): DRL per-volume total
latency 35.0 / 33.2 / 31.7 ms per seed (≈ 28–32 volumes/s; navigation
component 27–31 ms; full_volume reference 1.25 ms on cached embeddings);
encoder reproduction exact (max abs diff 0.0); under gaussian noise σ = 5,
controlled-start val accuracy moved 10→12 / 15→13 / 14→14 of 18 per seed
(per-condition clean values use the controlled 3-stratum start schedule and
are not the frozen-schedule 12/16/13).

## (j) Honest limitations

1. **Probe-limited DME.** The pinned probe's dense pooled DME recall is
   1/7; slice-level DME accuracy 0.445 on val
   (`saturation_summary.json`). Every downstream DME number is bounded by
   the probe, not by navigation.
2. **MIL is a strong competitor.** Bag-level MIL (15–16/18) and its
   attention-topK curves (up to seed-mean 0.907 at K=10) meet or exceed the
   DRL operating point; DRL's val advantage is not diagnostic.
3. **Duplicate-SELECT budget burning: 86%.** The dominant action
   inefficiency; SELECT share of all actions is 46% while unique selections
   average 3.7 per 64-step budget.
4. **Late STOPs.** Stopped episodes stop at mean 83.7% of the 64-step
   budget (stop_step_norm 0.837); stopping is learned but not early.
5. **Coverage < 0.1 saturation.** Every val volume's mean selected coverage
   is below 0.1 (absolute coverage ~0.010–0.012 of annotated burden); the
   +0.003…+0.005 advantage over matched Random-K is real but small in
   magnitude — not comprehensive lesion capture.
6. **Small n.** 18 val / 21 test volumes; Wilson half-widths ≈ ±15pp on
   TEST (`reports/v2_final_test_protocol.md` §7); seed×volume is never a
   biological sample.
7. **Eye-level grouping caveat.** ≈ 120 true patients behind 135 keys; ~8
   unidentifiable fellow-eye pairs expected to straddle splits
   (`reports/v2_provenance.md`); claims are eye-level clean only.

## (k) Reproducibility

- **Seeds:** DRL training seeds {0, 1, 2} (three equal replicates, no
  selection); probe seed 20261024; baseline seed 42 (1000 draws); bootstrap
  seed 44 (10000 draws); MIL seeds {0, 1, 2}; robustness noise stream seed
  2026; latency DRL reset seed 4502.
- **Code paths:** env `src/env/oct_navigation_env_v2.py`; probe training
  `experiments/v2_patient_clean/train_v2_classifier.py`; stop-economics
  `experiments/v2_patient_clean/analysis/v3_stop_economics.py`; gates
  `.../analysis/{screening,full_budget,amendment_round,finalist,dqn_family}_gates.py`;
  baselines `experiments/v2_patient_clean/eval_baselines_v2.py`; MIL
  `experiments/v2_patient_clean/attention_mil_v2.py`; navigation
  `.../analysis/navigation_quality_v2.py`; failure/systems
  `.../analysis/v2_failure_and_systems.py`.
- **Artifact manifest:** frozen agents
  `runs/v2_patient_clean/R12_lesion5_ptrunc2_gamma099/seed{0,1,2}/checkpoints/agent_final.pt`
  (SHA-256 in `reports/v2_final_test_protocol.md` §3); probe
  `checkpoints/v2/classifier.pt` (MD5 `9fd5392341f14204cb4a7b10e7047af9`) +
  `classifier.sidecar.json`; embeddings `data/embeddings_v2/`; results
  `results/v2_patient_clean/{analysis,baselines,navigation,saturation,systems}/`
  (each JSON carries its own provenance block); frozen val traces
  `runs/v2_patient_clean/R12_lesion5_ptrunc2_gamma099/seed{0,1,2}/val_traces_ep5000.jsonl`
  (SHA-256 recorded in `systems/failure_analysis_v2.json:metadata.traces`).
- **Seal:** `data/splits/v2/test.csv` untouched throughout; first access
  will be logged in `data/splits/v2/TEST_ACCESS_LOG.md` under the frozen
  protocol.
