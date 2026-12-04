# V2.1 Evidence Audit — Independent Verification of Planning Claims

**Auditor:** Evidence Audit Specialist (Phase 1)
**Date:** 2026-10-27
**Scope:** Every quantitative/mechanistic claim in `v21_planning/` checked against primary artifacts in
`workspace/workspace/oct-drl` (frozen V2 @ c752731) and `neh_external_validation/`.
All recomputations read-only (Python, no training, no model evaluation); trace recomputations
re-derived from raw `*.jsonl` traces, not from the planning summaries.

**Classification key:** (a) directly measured observation — recomputed from primary artifacts;
(b) verified implementation mechanism — confirmed in code; (c) plausible explanation — consistent
with evidence but not isolated; (d) untested hypothesis.

---

## Claim-by-claim verdict table

| # | Claim (as planned) | Classification | Primary evidence (file:line / recomputation) | Overstated? | Correction needed |
|---|---|---|---|---|---|
| 1a | Duplicate SELECT = 87.1% of SELECT actions on V2 TEST (4753/5456) | (a) VERIFIED | Recomputed from `results/v2_final/test_traces/seed{0,1,2}_test_traces.jsonl`: 4753/5456 = **0.87115**; per-seed 0.8845 / 0.8826 / 0.8456. Matches `test_diagnostics.json → navigation.pooled.duplicate_select_share_of_select_actions = 0.87115` exactly | No | — |
| 1b | Duplicate SELECT penalty is flat −0.06, never escalates | (b) VERIFIED | `src/env/oct_navigation_env_v2.py:490-496`: `r = −revisit_pen − step_cost` = −(0.05+0.01) = **−0.06**; R12 kwargs pinned in `test_diagnostics.json → provenance.env` | No | — |
| 1c | State contains no selected-set flag | (b) VERIFIED | State = `[z_t(512) | g_t(512) | pos | budget | visited_hist(16)]` (`oct_navigation_env_v2.py:13`, builder `:222-230`). `visited_hist` counts **visits**, not selections; `g_t` (mean-pooled selected features) is the only implicit selection signal; no per-position "already selected" indicator at the current position | No | — |
| 1d | Duplicate SELECT never masked (env or agent) | (b) VERIFIED | `action_mask()` (`:281-293`) masks **only** immediate-reversal movement; SELECT/STOP always True. `train_rl_v2.py:217-263` (`MaskedDQNAgent`) applies only `env.action_mask()` — no duplicate-SELECT masking anywhere | No | — |
| 2a | Truncation 39.2% in-domain TEST | (a) VERIFIED | Recomputed: 74/189 = **0.3915**; matches `test_diagnostics.json navigation.pooled.truncation_rate`. Per-seed spread is large: 0.492 / 0.460 / 0.222 | Slightly (pooled figure masks 2.2× seed spread) | Report per-seed alongside pooled |
| 2b | Truncation 40.2% NEH primary | (a) VERIFIED | Recomputed from NEH traces: pooled (135+87+133)/882 = **0.4025** | No | — |
| 2c | terminated vs truncated semantics | (b) VERIFIED | STOP k≥1 → `terminated=True, truncated=False` (`:411-457`); time limit → `terminated=False, truncated=True` + Pardo forced-terminal value + forced classification (`:525-557`); invalid STOP consumes budget, does **not** terminate (`:411-421`). Eval reconstruction asserts `terminated ⇒ last action == 7` (`eval_final_test_v2.py:437-439`) | No | — |
| 3a | Invalid-STOP ~7.1%/step in-domain; 15.4%/step NEH primary | (a) VERIFIED (±0.1pp rounding) | In-domain: 782 invalid / 11,133 steps = **7.02%**/step (per-episode mean 6.6%). NEH primary pooled: 7955/52,101 = **15.27%**/step; native 17.6%/step | Trivially (7.0 vs 7.1; 15.3 vs 15.4) | Use 7.0% / 15.3% |
| 3b | Premature STOP = valid STOP with <2 selections; 6.3% in-domain → 17.3% NEH | (a)+(b) VERIFIED | Definition: `failure_analysis_test.json metadata.premature_stop_min_selections = 2`; `reports/v2_navigation_quality.md:45`. In-domain: 12/189 = **6.35%** of episodes ✓. NEH primary pooled: 153/882 = **17.35%** ✓; native seed0 0.2381 matches `sensitivity_native/navigation.json` | No | — |
| 4 | Probe dense pooled val DME recall 1/7; TEST DME recall 0.625–0.75 | (a) VERIFIED | 1/7 = 0.142857 stored in `results/v2_patient_clean/analysis/amendment_round_gates.json → dense_dme_ceiling` (also majority-vote 3/7 = 0.4286, slice-level 0.4448; source `results/v2_patient_clean/saturation/`). TEST DME recall 0.625/0.75/0.75 per seed in `test_diagnostics.json → per_seed_diagnostics`. **Storage note:** `checkpoints/v2/classifier.sidecar.json` carries only aggregate val acc 0.667 / AUC 0.933 — per-class dense-probe metrics live only in `amendment_round_gates.json` + saturation outputs | No | — |
| 5 | Seed variance 14/19/19 of 21; same probe ⇒ RL-policy origin | (a)+(b) VERIFIED | Independently recomputed from TEST traces (per-volume argmax of restart-mean `terminal_probs`): **14/21, 19/21, 19/21** exactly. Same probe: single pinned MD5 `9fd53923…` enforced at training (`train_rl_v2.py:79`, `:152-163`) and at TEST (`test_diagnostics.json → integrity.probe_md5`); three distinct agent SHA-256s | No | — |
| 6a | NEH primary DRL 0.680±0.048; native 0.602±0.020 | (a) VERIFIED | Recomputed from `results/*/traces/*.jsonl` with the frozen aggregation (per-volume argmax of restart-mean probs, `src/external_eval.py:228-244`; 98 volumes × 3 restarts): primary **0.6633/0.6429/0.7347 → 0.6803±0.0482**; native **0.5816/0.6020/0.6224 → 0.6020±0.0204** — exact match to `MASTER_NEH_RESULTS.csv` | No | — |
| 6b | Matched-K: native arm loses to matched-K random in 3/3 seeds | (a) VERIFIED | Native DRL 0.5816/0.6020/0.6224 < matched-K random 0.6077/0.6330/0.6241 — 3/3 ✓ (conversely primary arm DRL wins 3/3: 0.663/0.643/0.735 vs 0.602/0.598/0.604) | No | — |
| 6c | Clamped-jump share 96–99% in native arm | (a) VERIFIED — **per-episode** metric | Recomputed (episode contains ≥1 move whose target ≠ clipped landing): native **0.990/0.997/0.973** ✓. Caveat: per-**move** clamp share is only 44–50% native, 3–13% primary — the metric is per-episode, as RCA:35 states | No (metric definition correctly disclosed at RCA:35, but easily misread) | Keep "…of native-depth **episodes**" phrasing everywhere |
| 6d | NEH dense 0.612 < Central-1 0.704 | (a) VERIFIED | `MASTER_NEH_RESULTS.csv`: full_volume 0.6122 vs central_k-1 0.7041 (primary); native 0.6735 vs central_k-8 0.7245 / uniform_k-1 0.7347 | No | — |
| 7a | V1 leakage 29/135 case keys | (a) VERIFIED by independent recount | Reparsed `data/splits/{train,val,test}.csv` with key = disease + first 2 digits: **135 unique keys, 29 span >1 split (21.5%)** — matches `reports/v2_patient_split_audit.md:46-54` | No | — |
| 7b | Premature STOP 84% → 6.3% | (a) VERIFIED with cohort caveat | V1: 136/162 = 84.0% (`reports/system_evaluation/security_safety_audit.md:241`) on **V1 validation**; V2: 12/189 = 6.3% on **V2 TEST**. Verified numbers, but the "→" crosses splits, cohorts, and reward versions | Mildly (presentation) | Label as descriptive cross-split contrast (as `v2_navigation_quality.md:132` already does) |
| 7c | Selections 1.06 → 3.72 per volume | (a) VERIFIED | V1 TEST 1.058 ± 0.020 (`reports/05c_c10_final_test_results.md` §4); V2 TEST mean(3.317, 3.476, 4.365) = **3.72** (`MASTER_RESULTS.csv` DRL rows) | No | — |
| 7d | Oscillation: V1 ±32 ping-pong → V2 "0 episodes (frozen metric)" | (a) VERIFIED but the metric is weak | V1 AMD3702 ±32 oscillation documented (`reports/05d_a2_adaptivity_results.md:159-162`). V2 TEST frozen metric (`eval_final_test_v2.py:442-445`, per-step positions incl. non-moves) recomputed: **0/189** ✓. **But** the frozen metric is trivially zeroed by amendment-7 masking; a moves-only detector finds A→B→A patterns in **66/189** episodes and period-2 (A,B,A,B) cycles in **5/189** (REPOSITORY_AUDIT:217's "2/189" uses a stricter detector — not reproduced). Loop-shaped dithering persists (`v2_navigation_quality.md:116`: 47-revisit episode) | Yes, if read as "oscillation solved" — planning mostly discloses this (REPOSITORY_AUDIT:217, RCA:193-197) | State "frozen A→B→A-on-consecutive-steps metric = 0 **by construction of the mask**; positional dithering persists" |
| 7e | Coverage advantage over matched Random-K "+0.0017…+0.0048" (listed as V2 TEST headline) | (a) — **MISLABELED RANGE** | TEST point estimates are **+0.00245/+0.00304/+0.00171** (`test_diagnostics.json → coverage_matched_random_k`); +0.0048 is the **validation** maximum (`MASTER_RESULTS.md:81`, val row +0.0035/+0.0045/+0.0048). The planning row (`V21_DATASET_AND_EVALUATION_PROTOCOL.md:23`) mixes TEST min with VAL max | **Yes** | Correct to "+0.0017…+0.0030 (TEST); +0.0035…+0.0048 (val)" |
| 8 | "Policy-free dense baseline 0.857→0.612 proves the ENCODER is the largest causal contributor" | (c) plausible — **heading overstates** | See §A below | **Yes** | Reword to "front-end (encoder+probe+pooling+preprocessing+population)" |
| 9 | "Dense probe performance is an upper bound on selected-subset classification" | **REFUTED** by the project's own artifacts | See §B below | **Yes** | Rename "dense ceiling" → "dense reference" in gate language |

---

## A. Claim 8 analysis — does dense 0.857→0.612 isolate the encoder?

**What the evidence actually isolates.** The dense baseline consumes the frozen pipeline with **no
navigation**, so its drop (in-domain TEST 18/21 = 0.857 → NEH primary 0.6122, AUC 0.865 → 0.719)
localizes the degradation to the **front-end stack**: encoder features + linear probe head +
mean-pooling aggregation + NEH preprocessing + population/spectrum differences. It does **not**
isolate the encoder from the probe head, the pooling, or the preprocessing, and a two-dataset
comparison cannot separate vendor/technology/site/population (the RCA itself admits this:
`V21_FAILURE_ROOT_CAUSE_ANALYSIS.md` §3 "Attribution limit … perfectly confounded" and summary
table row 3 "factor attribution confounded").

**Specific alternative explanations still open:**

1. **Probe-head miscalibration, not features.** The probe is weak *in-domain*: slice-level DME
   accuracy 0.445 (**below chance**) and dense pooled val DME recall 1/7
   (`amendment_round_gates.json → dense_dme_ceiling`). A head that is already near-chance per-scan
   in-domain can collapse further under mild feature shift without the encoder features being
   uninformative. NEH ECE 0.15–0.23 (RCA #4) is calibration failure at the head, not the encoder.
2. **Preprocessing contribution is measurable and non-zero.** Within NEH itself, dense full-volume
   accuracy is 0.6735 in the **native** arm vs 0.6122 in the **resampled-512** arm
   (`MASTER_NEH_RESULTS.csv`) — the resampling/preprocessing arm alone accounts for ~6pp of the
   dense drop, with no encoder difference.
3. **Anchors are noisy.** The 0.857 anchor is n=21 (Wilson 95% [0.684, 1.000],
   `MASTER_RESULTS.csv`); the drop's magnitude has wide uncertainty.
4. **Population/spectrum shift** (different severity/referral mix in NEH) changes the operating
   point of a fixed threshold-independent-of-prevalence head.

**Experiment that WOULD isolate the encoder** (all read-only-compatible with frozen features,
small NEH dev split only):

- **Head-refit test:** freeze the encoder, re-fit *only the linear probe head* on a small labeled
  NEH dev split (or cross-fitted). Large recovery ⇒ features adequate, head/pooling was the
  bottleneck (encoder exonerated); no recovery ⇒ encoder features genuinely non-discriminative.
- **Probe-free readout:** k-NN / class-mean (nearest-centroid) classification in the frozen
  embedding space — removes the trained head entirely; measures raw feature geometry.
- **Feature-shift quantification:** MMD/CKA between Huang and NEH embeddings within class
  (already flagged as "missing evidence" in RCA §3).
- **Preprocessing ablation:** native vs resampled dense (partially available, ~6pp above) plus
  intensity-normalization variants.

**Where planning overstated:** `V21_FAILURE_ROOT_CAUSE_ANALYSIS.md:144` heading — "Input domain
shift **at the encoder level** … CONFIRMED, and **the largest single contributor**" — while the
body says "encoder/probe-level degradation" and "contribution size UNTESTABLE" (line 388);
`V21_FINAL_SCIENTIFIC_RECOMMENDATION.md:23` — "**The largest diagnostic contributor externally is
encoder domain shift** (policy-free dense baseline: 0.857 → 0.612)". The flagged methodological
error **is committed** in these two places. Correct classification: (c) plausible explanation —
"front-end domain shift is a confirmed contributor; attribution to the encoder specifically, and
the 'largest' ranking, remain un-isolated."

## B. Claim 9 analysis — is dense probe performance an upper bound on subset classification?

**No — empirically refuted in four evaluation pools by the project's own artifacts.** Mean-pooling
over all scans can be (and is) worse than mean-pooling over a good subset, because uninformative or
misleading scans dilute the pooled feature (slice-level DME accuracy 0.445 < 0.5 means most DME
scans individually vote AMD; dense pooling drowns the few informative ones):

| Pool | Dense pooled | Subset that beats it | Source |
|---|---|---|---|
| NEH primary | 0.6122 | **Central-1 / Uniform-1 0.7041** (+9.2pp, n=98); also Uniform-4/8/16, Random-8/16 | `MASTER_NEH_RESULTS.csv` |
| NEH native | 0.6735 | **Uniform-1 / Central-16 0.7347**, Central-8 0.7245, Central-1/4 0.7143 | `MASTER_NEH_RESULTS.csv` |
| In-domain val | 0.6667 | **Uniform-2 0.7222**, Random-5 0.6962 | `MASTER_RESULTS.csv` (val rows) |
| In-domain TEST | 18/21 = 0.857 | **DRL seeds 1–2: 19/21** | `MASTER_RESULTS.csv` (test rows) |

The owner-flagged counterexample (NEH dense 0.612 < central-1 0.704) is confirmed verbatim.

**Where planning implied the bound.** The phrase "**dense (pooled) ceiling**" is used as a gate
anchor in `V21_DATASET_AND_EVALUATION_PROTOCOL.md:260` and G0a (`:269`,
"accuracy ≥ dense-ceiling − 1 volume-equivalent"), `V21_EXPERIMENTAL_DESIGN.md:124`
("Full dense 512 | reference | ceiling"), and `V21_REPOSITORY_AUDIT.md:213` ("dense ceiling
18/21"); the NEH CSV labels full_volume "ceiling". To the package's credit, the analysis texts
already disclaim the bound: RCA:239 ("that ceiling is **self-sabotaged by pooling**"),
REPOSITORY_AUDIT:409 ("selection can exceed the dense pooled ceiling"), and
`reports/v2_reward_design.md` §8. So the package is **internally inconsistent**: gate language
treats dense as an upper bound while the failure analysis treats it as a diluteable reference.

**Correction required:** rename "dense ceiling" → "**dense reference**" (or "dense pooled
reference") in the V2.1 gate definitions and protocol tables; keep G0a's dense-relative margin
(conservative anchoring is fine) but state explicitly that dense pooling is *not* an upper bound
and that on shifted domains trivial subsets (Central-1) may exceed it — the G1v value gate
(beat Central-1) already partially covers this and should be cited as the guard.

---

## New issues discovered during the audit

1. **"Oscillation 0" is by construction, not by learning.** The frozen metric counts A→B→A on
   *consecutive steps*; amendment-7 masking makes such steps impossible, so 0/189 carries no
   information about policy quality. Moves-only detectors find residual positional dithering in
   66/189 (any A→B→A) and 5/189 (period-2) TEST episodes; the audit's "2/189" figure
   (REPOSITORY_AUDIT:217) was not reproduced under an A,B,A,B detector (definition-sensitive).
2. **Coverage-advantage range mislabeled** (7e above): TEST min mixed with VAL max in the
   DATASET_PROTOCOL headline row.
3. **Aggregation semantics matter for reuse:** all headline per-volume accuracies (in-domain and
   NEH) use argmax of *restart-meaned* terminal probs over 3 restarts (21 or 98 volumes), NOT
   per-episode accuracy (63 or 294 episodes). Per-episode accuracy is materially lower (e.g. NEH
   primary seed0: 0.605 per-episode vs 0.663 per-volume). Anyone recomputing from traces must use
   `external_eval.py:228-244` semantics.
4. **Pooled truncation (39.2%) hides a 2.2× per-seed spread** (49.2/46.0/22.2%) — seed0/1 truncate
   nearly half of episodes; seed2 does not.
5. **Minor rounding drifts:** invalid-STOP 7.1%→7.0%/step in-domain; 15.4%→15.3%/step NEH primary.
6. **classifier.sidecar.json does not contain the DME 1/7 number** — only aggregate val acc/AUC;
   the probe-limitation evidence lives in `results/v2_patient_clean/analysis/amendment_round_gates.json`
   and `results/v2_patient_clean/saturation/`. Pointers in planning docs should name these files.

## Verification environment

All recomputations: `tools/tools/python.exe`, stdlib+numpy+pandas, read-only. Trace sources:
`oct-drl/results/v2_final/test_traces/*.jsonl` (189 episodes = 21 vol × 3 restarts × 3 seeds),
`neh_external_validation/results/{primary_resampled512,sensitivity_native}/traces/*.jsonl`
(294 episodes per seed = 98 vol × 3 restarts). Code anchors verified against
`oct-drl @ c752731` working tree.
