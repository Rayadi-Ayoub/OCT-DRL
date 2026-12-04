# V2 Rebuild — Reward V3 Design, Non-Telescoping Proof Plan, and Validation Experiment Matrix

**Phase:** E (patient-clean rebuild) — reward design documentation.
**Status:** DESIGN + PRE-REGISTRATION. No training performed. No coefficient
tuning. No TEST access (V1 or V2). All selection rules below operate on
train/validation only.
**Amendments covered:** (3) reward terms defined mathematically +
non-telescoping demonstration; (4) γ ∈ {0.99, 0.995, 1.0} swept,
train = learning, validation = selection, never TEST; (6) truncation =
forced final classification + pre-registered explicit penalty, tuned on
validation only; (9) no hard Δ=0.05 NI claim — case-key-clustered CIs and
paired effect sizes (provenance amendment below).

**Coordination note (binding for the implementing sibling):** at authoring
time `src/env/oct_navigation_env_v2.py` does **not** yet exist (verified:
`src/env/` contains only `oct_navigation_env.py`). Section 1 of this
document is therefore written from the approved assignment spec and is the
**normative mathematical specification** the sibling implementation must
match. Any deviation discovered when the env lands must be reconciled
against §1 (or this doc amended) **before** any V3 training run.

**Sources read in full:** `reports/swarm_solution_review.md` (decision
table P3–P5, P9), `experiments/v2_patient_clean/analysis/drl_methodology_report.md`
(telescoping bound, STOP economics inequality, oscillation mechanism),
`reports/05_reward_v2_design.md` (Reward V2 = "V2-old" reference),
`reports/05c_c0_reward_v2_screening_protocol.md` (screening discipline
mirrored here), `reports/v2_experimental_design_specialist.md` (bootstrap
CI / NI-margin conventions), `src/training/baselines.py`,
`src/models/classifier.py`, `experiments/v2_patient_clean/analysis/a2_stop_economics.py`.

**Provenance amendment (per `reports/v2_provenance.md`):** the V2 split unit
is the **case key = one eye** (135 keys; disease + 2-digit case number), not
the patient. The source dataset holds ≈ 120 true patients behind those keys,
with ~16 fellow-eye pairs that cannot be identified from the release and an
expected ~8.3 (~6.6 in the labeled pools) straddling V2 splits. The split is
**case/eye-level clean, not strictly patient-level clean** — a disclosed
limitation; same-eye repeat scans (the catastrophic V1 leakage class) ARE
correctly co-split, and the key never merges two patients. Everywhere this
document names "patient" as a statistical or cohort unit, read **case key
(eye)**; clustering/bootstrapping is case-key-clustered with the fellow-eye
caveat (§4).

---

## 1. Reward V3 — full mathematical definition

### 1.0 Notation and episode semantics

One episode = one **labeled** V2-train volume (see §5-R4: unlabeled volumes
are never episodes). Volume has `N = N_volume` B-scans (512 for 190/192
volumes; 350 for DME0101; 305 for DME1501 — always the actual per-volume
count, never a hardcoded 512). Actions = {±1, ±8, ±32 moves, SELECT, STOP};
step budget `max_steps = 64`; `C = 2` classes.

Per step `t`: `s_t` = slice selected at step `t` (when the action is a novel
SELECT); `S_t` = set of unique selected slices after step `t`; `k = |S_t|`;
`g_t = mean_{i ∈ S_t} z_i` = pooled selected embedding; `z_i` = cached
512-D embedding of scan `i`; `P_true(·)` = true-class probability under the
**pinned V2 probe classifier** (hash pinned before any RL run, C7 pattern).

Two log-probability quantities are used, and must not be conflated:

- **Per-scan evidence** of scan `i`:
  `ℓ_i := log P_true(z_i) − log(1/C) = log(C · p_true(z_i))` — the scan's
  individual log-probability of the true class measured against the
  zero-information uniform prior. **Signed:** `ℓ_i > 0` iff the scan alone
  favors the true class over chance; `ℓ_i < 0` for misleading scans.
- **Pooled decision quality**: `L(S) := log P_true(g(S))`, the probe's
  log-probability of the true class on the mean-pooled selected set. Used
  only in the terminal terms (the actual diagnostic decision).

### 1.1 The V3 reward — per-step decomposition

```
r_t = w_clinical · ℓ_{s_t}                · 1[novel SELECT at t]      (clinical, per-scan evidence)
    + β                                   · 1[novel SELECT at t]      (evidence-count bonus)
    + w_lesion · ΔΦ_t                     · 1[novel SELECT at t]      (lesion PBRS shaping)
    − λ                                   · 1[budget-consuming step]  (step cost)
    − μ · c_t                             · 1[genuine revisit ∨ duplicate SELECT]  (escalating revisit)
    + r_terminal                          · 1[valid STOP at t]        (terminated)
    + r_trunc                             · 1[truncation at t]        (truncated)
    − ι                                   · 1[invalid STOP at t]
```

**Term 1 — Clinical evidence channel (replaces the telescoping V2-old term).**

Define the accumulated independent-evidence state
`E_t := Σ_{s ∈ S_t} ℓ_s`, with `E_0 = 0`. Then

```
r_clinical(t) = w_clinical · (E_t − E_{t−1}) = w_clinical · ℓ_{s_t}
```

i.e. each novel SELECT is credited with **its own scan's** signed evidence
against the uniform prior — in the assignment shorthand
"`logp(S_t) − logp(S_{t−1})`", where `logp(S_t)` denotes the accumulated
per-scan evidence state `E_t`, **not** the pooled `L(S_t)`. This is the
single structural change that breaks telescoping (proof in §2). The V2-old
form `w_clinical·(L(S_t) − L(S_{t−1}))` (baseline `log(1/C)`) is abolished:
pooled logp no longer appears in any per-step shaping term. Note the
channel pays for **true-class** evidence only: a confidently wrong scan
yields strongly negative `ℓ_s`, so the channel is self-taxing against
misleading selections. Reference value `w_clinical = 1.0` (anchor; all
terms in nats).

**Term 2 — Evidence-count bonus.** `r_evidence = +β` per unique SELECT.
A flat payment for each additional piece of acquired evidence, making the
marginal value of an extra scan positive even when its `ℓ` is ≈ 0.
Screened: `β ∈ {0.02, 0.05, 0.10}` (§3). Counterweighted by κ and λ
(§5-R1).

**Term 3 — Lesion coverage, PBRS form.** Potential
`Φ(S_t) = w_lesion · Coverage(S_t)` with
`Coverage(S) = (Σ_{i ∈ S} burden_i) / B_v` clipped to `[0,1]` when
`B_v = Σ_j burden_j > 0`, and

```
r_lesion(t) = w_lesion · (γ · Coverage(S_t) − Coverage(S_{t−1}))
```

the exact γ-aware potential-based reward shaping form (Ng, Harada &
Russell, ICML 1999), which reduces to plain `w_lesion·ΔCoverage` at
γ = 1. **The env must implement the γ-aware form** so the shaping stays
policy-invariant under the γ sweep (amendment 4); with γ < 1 the naive
`ΔCoverage` form is *not* PBRS-exact. Binding caveat carried from the
swarm review (P3): PBRS shaping cannot move a degenerate optimum — it only
speeds learning toward an optimum the extrinsic channels (Terms 1, 2, 6)
have already made non-degenerate. Zero-denominator rule (from Reward-V2
design, carried verbatim): `B_v = 0` → `r_lesion ≡ 0`, coverage logged as
**undefined** ("no positive annotated lesion burden"); no volume ever
fabricates lesion reward. Screened: `w_lesion ∈ {2.0, 5.0}`.

**Term 4 — Step cost.** `r_step = −λ` per budget-consuming step (every
move, every SELECT, every invalid STOP), including boundary-clipped
non-moves (Phase-1.5 fix C preserved). Reference `λ = 0.01`; full-budget
wandering costs `−64λ ≈ −0.64`.

**Term 5 — Escalating revisit penalty.** `r_revisit(t) = −μ · c_t`, where
`c_t` = the visit count of the slice landed on (`c_t ≥ 2` for a genuine
revisit), and duplicate SELECT is charged the same way with `c_t` = visit
count of the current slice (NGU/Bellemare-style episodic count penalty;
counts are already observable via the 16-bin visit histogram in the state,
so the MDP stays Markovian). Boundary-clipped non-moves are exempt (only
−λ there). Reference `μ = 0.05`. This replaces V2-old's flat `−μ` and is
the P5 guardrail-stack component; it ships **only together** with the
extrinsic reward change (guardrail-displacement warning,
`drl_methodology_report.md` §5-I10).

**Term 6 — Terminal on valid STOP (Gymnasium `terminated=True`).**
Valid STOP ⟺ `k ≥ 1` (Phase-1.5 semantics unchanged; STOP never implicitly
SELECTs; zero-vector classification remains unreachable). Then

```
r_terminal = w_q · (L(S_final) − log(1/C)) − κ · k
```

- `w_q · (L(S_final) − log(1/C))`: confidence-graded decision quality of
  the final pooled evidence, in the same nats as the clinical channel.
  Range `≤ w_q·log 2 − κ·k`; **signed** — an uncertain or wrong final
  decision is paid negatively in proportion to its log-evidence, replacing
  V2-old's binary `±1 · max(0.2, 1 − InspectionRatio)`. The per-scan
  inspection-efficiency pressure formerly carried (badly, gradient
  ≈0.002/scan) by the InspectionRatio factor is now carried by `−λ`
  per step and `−κ` per selection.
- `−κ · k`: the **evidence cost** — a real per-selected-scan price charged
  at decision time (swarm review P3b). Screened: `κ ∈ {0.01, 0.03, 0.05}`.
- Reference `w_q = 1.0` (anchor: decision quality is the reference unit).

**Term 7 — Truncation (Gymnasium `terminated=False, truncated=True`;
amendments 5, 6).** Budget exhaustion without a valid STOP triggers a
**forced final classification** from the evidence collected so far
(`k ≥ 1` possible; `k = 0` forced-SELECT-at-position per the P5
oscillation-detector rule is an env-mechanics decision for the
implementing sibling — this document fixes the reward bookkeeping either
way) and emits at the final step:

```
r_trunc = w_q · (L(S_final) − log(1/C)) − κ · k − P_trunc
```

i.e. truncation pays **exactly the valid-STOP terminal at the same
evidence minus the pre-registered penalty** `P_trunc ∈ {0.5, 1.0, 2.0}`
(candidate set frozen in §4; selection on validation only, before any TEST
unseal). Consequences:

- A truncated episode always produces a scored diagnostic prediction; it
  enters every diagnostic metric with denominators preserved (the A1
  incomplete-cohort rule carries to V2: unevaluable volumes count as
  incorrect, never vanish).
- Truncation is strictly worse than STOPping at the same state by exactly
  `P_trunc` — a clean, interpretable margin.
- **Bootstrap-correct replay targets** (Pardo et al. 2018 time-limit
  semantics; closes audit findings R4/R5): for `terminated` transitions,
  `y = r_terminal-inclusive return` with no bootstrap; for `truncated`
  transitions, `y = r_step-wise + γ · V_forced(s_T)` where
  `V_forced(s_T) = w_q·(L(S_final) − log(1/C)) − κ·k − P_trunc` replaces
  `max_a Q(s_T, a)`. Truncation is never treated as MDP-terminal with
  value 0, and the loop-state bootstrapping that sustained Q ≈ +1.2 on
  states worth −4.2 (`drl_methodology_report.md` §4) is severed.
- Logging: `termination_type ∈ {stop, truncated, invalid_stop_cascade}`
  kept separate in every metric; replay buffers record which target type
  each transition used.

**Term 8 — Invalid STOP.** `−ι`, `ι = 0.05` unchanged: no termination, no
classifier call, budget consumed.

### 1.2 Episode return and discounting (amendment 4)

Undiscounted episode return `R = Σ_t r_t` is the evaluation quantity.
The discount factor γ ∈ **{0.99, 0.995, 1.0}** is swept (§3) and affects
**only learning targets**, never the reported returns:
**train = learning, validation = selection, TEST never.** γ = 1.0 is
legitimate at a ≤64-step horizon and removes the structural early-STOP
bonus measured in the methodology report (PV of a +1 terminal: 0.98 at
t=2 vs 0.53 at t=64 under γ = 0.99 — a guaranteed ≈0.45 present-value
bonus for stopping immediately). γ < 1 requires the PBRS-exact lesion
form (Term 3).

### 1.3 Reference configuration R0_ref and fixed anchors

| coefficient | role | R0_ref | screened set |
|---|---|---|---|
| w_clinical | per-scan evidence weight | 1.0 (anchor) | fixed |
| β | evidence-count bonus | 0.05 | {0.02, 0.05, 0.10} |
| w_lesion | lesion PBRS weight | 2.0 | {2.0, 5.0} |
| λ | step cost | 0.01 | fixed (V1/V2-old value) |
| μ | revisit base | 0.05 | fixed |
| κ | terminal evidence cost/scan | 0.03 | {0.01, 0.03, 0.05} |
| w_q | terminal decision-quality weight | 1.0 (anchor) | fixed |
| P_trunc | truncation penalty | 1.0 | {0.5, 1.0, 2.0} (pre-registered, §4) |
| γ | discount (learning only) | 1.0 | {0.99, 0.995, 1.0} |
| ι | invalid-STOP penalty | 0.05 | fixed |

Anchors (`w_clinical`, `w_q`) fix the units: every term is in nats of
true-class log-evidence or a direct multiple thereof; no arbitrary
rescaling anywhere.

---

## 2. Non-telescoping proof plan and analytic demonstration (amendment 3)

### 2.1 Why V2-old telescopes (formal)

V2-old: `r_clin(t) = w_clinical·(L(S_t) − L(S_{t−1}))`, `L(S_0) := log(1/C)`.
The episode sum is a telescoping series:

```
Σ_{t=1..k} r_clin(t) = w_clinical · (L(S_k) − log(1/C))
                     = w_clinical · log(C · P_true(g_k))
                     ≤ w_clinical · log C = w_clinical · log 2 ≈ 0.6932
```

because `P_true ≤ 1`. The bound is **independent of k**: one perfect scan
(`P_true → 1`) exhausts the entire clinical channel. The running-max
variant `Σ_t max(0, logp_t − max_{s<t} logp_s)` is bounded identically
(`≤ log p_max − log p_first ≤ log 2`). Measured on the frozen C4 policies:
observed max episode sum = 0.69315 exactly; 67% of episodes within 0.02 of
the bound (`drl_methodology_report.md` §2). ∎

### 2.2 Why V3 does not telescope (formal)

V3: `Σ_t r_clinical(t) = w_clinical · Σ_{i ∈ S_k} ℓ_i`, a sum over
**per-scan** evidence, not a difference of a bounded state function.

**Claim 1 (unboundedness).** The cumulative clinical reward is not bounded
by any constant. Consider any volume containing scans with true-class
probability bounded below by `p* > 1/C = 0.5` (such scans exist on every
volume on which the task is solvable at all). Each SELECT of such a scan
adds `w_clinical·log(C·p*) > 0`, so

```
Σ_t r_clinical(t) ≥ k · w_clinical · log(C · p*)  →  grows linearly in k
```

up to the volume's supply of informative scans (≤ N). No constant
independent of k bounds the channel. ∎

**Claim 2 (signed, self-taxing).** A scan with `p_true < 1/C` yields
`ℓ_i < 0`; a confidently misleading scan yields `ℓ_i ≪ 0`. The channel
pays only for genuinely informative (true-class-favoring) evidence and
taxes misleading selections without any extra mechanism.

**Claim 3 (growth tracks informativeness).**
`Σ r_clinical = w_clinical · Σ_i log(2·p_i)` is exactly (a monotone
transform of) the total independent log-evidence acquired: cumulative
clinical reward grows iff genuinely informative scans are added, and is
flat for redundant scans whose `p ≈ 0.5`. This is the property V2-old
provably lacks.

### 2.3 The rational-continue condition and the 1-scan optimum

**General condition (V3).** At a state with `k` scans selected, SELECTing
a reachable scan `j` costing `m ≥ 0` moves, then behaving optimally, is
rational in expectation iff

```
w_clinical·E[ℓ_j] + β + w_lesion·E[ΔCov_j] + w_q·E[ΔL_final]
    > λ·(m+1) + κ + μ·E[c_t·1{revisit}]
```

(LHS: per-scan evidence + evidence bonus + lesion shaping + pooled-decision
improvement credited at the terminal; RHS: step costs + the extra terminal
evidence cost κ from raising k by 1 + expected revisit cost.)

**The 1-scan optimum condition (V2-old, why it held identically).** Under
V2-old, after a first SELECT with pooled logp `L₁`, an extra SELECT one
move away was rational iff

```
ΔL > (2λ + μ·1{revisit} + w_q·(1/N)·1{correct}) / w_clinical ≈ 0.042
```

(frozen C4 coefficients, N = 512; `drl_methodology_report.md` §2). But
`ΔL ≤ −L₁ ≈ 0` whenever the first scan is already confident (measured:
median `p_true` = 0.9997 after a central first scan), and only ~22% of
(leaky-split) val volumes had *oracle* `ΔL > 0.042`. Meanwhile STOP paid
≈ +0.99 immediately with an efficiency gradient of ~0.002/scan. Hence
**k = 1 was the rational optimum on ~78% of volumes — an identity of the
reward surface, not an exploration failure** (and ±2× coefficient sweeps
C0/C4/C6 did not escape it). These magnitudes are leaky-split measurements
and are re-measured on V2 by the protocol in §2.4 (amendment 8
cross-reference).

**Why the identity breaks under V3.** Evaluate the V3 condition at R0_ref
for a zero-move SELECT (`m = 0`, `w_clinical = 1`, no revisit,
`w_q·E[ΔL_final] ≥ 0` for any greedily added scan, `E[ΔCov] ≥ 0` always):

```
E[ℓ_j] > λ + κ − β − w_lesion·E[ΔCov] − w_q·E[ΔL]
       ≤ 0.01 + 0.03 − 0.05 = −0.01  <  0
```

so the continue-condition is satisfied by **every scan with
`E[p_true] > 0.5`**, i.e. on any volume containing a not-yet-selected
above-chance scan, k = 1 is strictly suboptimal. The V2-old identity
("STOP after 1 scan is optimal on ~78% of volumes") no longer holds
identically. ∎

**Equilibrium stopping (the new, intended failure-mode boundary).** STOP
at k is optimal once the best reachable next scan satisfies

```
E[ℓ_{k+1}] < λ·(m+1) + κ − β − w_lesion·E[ΔCov] − w_q·E[ΔL]
```

an interpretable, **volume-adaptive** evidence threshold: easy volumes
(high per-scan `p_true` nearly everywhere) stop only because κ − β prices
redundant evidence; hard volumes (AMD3702-class, low-confidence scans,
large `E[ΔL]` from further search) keep acquiring evidence exactly where
adaptivity has value. Note the equilibrium can sit at the cap when
`β > κ + λ·(marginal steps)` and above-chance scans are abundant — this
is the SELECT-spam boundary, quantified in the smoke run (§2.5) and
controlled by the κ/β screening grid plus gate G1 (§3.3, §5-R1).

### 2.4 Numeric demonstration protocol (ready-to-run; NOT yet run on V2)

**Script (written, smoke-tested):**
`experiments/v2_patient_clean/analysis/v3_stop_economics.py`.

What it computes, per labeled volume, with **no rollouts** (exact
arithmetic under a documented idealized navigation model: start at the
first selected position; hops cost `ceil(|Δpos|/32)` steps; each SELECT
1 step; no revisits):

1. Per-scan `log P_true` for all N scans through the pinned probe head.
2. Three deterministic k-scan selection policies, k = 1..20:
   `greedy_pooled` (central first = Central-1, then oracle-greedy on pooled
   logp — an upper bound no navigation policy can exceed),
   `greedy_evidence` (scans ranked by individual logp — the policy the V3
   channel directly pays; also the probe-evidence top-K baseline form),
   `uniform` (k evenly spaced).
3. **Exact returns** of each k-scan-then-STOP policy under both reward
   models: V2-old (frozen C0 coefficients) and V3 R0_ref
   (`R_stop` and `R_trunc` variants), plus the marginal
   `w_clinical·ℓ_k + β − κ` diagnostic per selected scan.
4. Per-volume argmax-k under each reward model, and the cohort-level
   argmax-k distribution, `frac k=1 optimal`, mean argmax-k.

**Run protocol (once V2 embeddings + pinned V2 probe exist):**

```
PYTHONPATH=. ../../../tools/tools/python.exe \
  experiments/v2_patient_clean/analysis/v3_stop_economics.py \
  --embeddings-dir data/embeddings_v2 \
  --classifier   <pinned V2 probe path, hash recorded> \
  --split-csv    data/splits/v2/train.csv \
  --tag V2_TRAIN_FINAL \
  --out experiments/v2_patient_clean/analysis/out/v3_stop_economics_v2_train.json
# repeat with --split-csv data/splits/v2/val.csv (tag V2_VAL_FINAL)
```

The script **refuses `test.csv` by name** (verified, §6). Governance: V2
train for the demonstration, V2 val for the coefficient-context check;
TEST never. All coefficients are read from the in-script `V2_OLD`/`V3_REF`
constants printed into the output JSON; screening-grid variants are
evaluated by editing the constants per run (each run records them).

**Decision criteria for the demonstration (pre-registered):** the
non-telescoping redesign is considered numerically demonstrated on V2 iff

- (D1) under V2-old, the argmax-k distribution is concentrated at k = 1 or
  the V2-old return curve is flat within the telescoping bound across k
  (replicating the degenerate optimum on the clean split), **and**
- (D2) under V3 R0_ref, `frac k=1 optimal` drops materially vs V2-old and
  a substantial fraction of volumes show an **interior** argmax-k
  (`1 < k < k_max`), **and**
- (D3) interior-optimal volumes are enriched for the hard/adaptivity
  subset (low `p_true_central`, AMD lesion-search class), i.e. the extra
  evidence acquisition concentrates where adaptivity has value.

If (D2) instead shows argmax-k pinned at `k_max` on most volumes, that is
the SELECT-spam regime: the demonstration still succeeds mechanically
(telescoping is gone), but R0 coefficients are flagged as spam-prone and
the κ/β screening grid (§3) must find an interior-equilibrium
configuration **before** any DRL retraining conclusions are drawn.

This analysis also feeds amendment 8 (single-scan saturation re-analysis
on clean V2): the same per-scan logp table yields the V2 Central-1
accuracy and the hard-subset size per split — to be cross-checked against
the Phase-F saturation study before DRL retraining conclusions.

### 2.5 Smoke run record (NON-FINAL — proves the script only)

Command (2 labeled V2-train volumes, **V1** embeddings + **V1** probe,
temp dir, explicitly tagged):

```
--embeddings-dir data/embeddings --classifier checkpoints/classifier.pt
--split-csv data/splits/v2/train.csv --limit 2 --tag SMOKE_V1_NONFINAL
--out C:/tmp/v3_smoke/smoke.json
```

Result (2 AMD volumes; **V1 leaky pipeline numbers, non-final, quoted only
as mechanics evidence**):

- V2-old telescoping visible directly: pooled-logp clinical component flat
  at ≈ +0.687 for k = 1..6 on AMD0201 (bound 0.6932); under the `uniform`
  policy, argmax-k = 1 for both volumes (`frac k1_optimal_v2old = 1.0`).
- V3 per-scan channel grows ≈ +0.71/scan on these easy volumes
  (`evidence_sum`: 0.687 → 4.15 over k = 1..6), and argmax-k hit the
  `k_max = 20` cap for both greedy policies under R0 coefficients —
  i.e. the **SELECT-spam boundary is real at β = 0.05 > κ = 0.03** when
  above-chance scans are abundant. This is precisely the regime the κ/β
  screening grid and gate G1 exist to control (§3, §5-R1), and it is
  expected to shrink on the clean split (weaker probe → lower per-scan
  `E[ℓ]` → interior equilibria).
- TEST-refusal check: `--split-csv data/splits/v2/test.csv` →
  `REFUSED: TEST split is sealed.` (no file read, no output written).

---

## 3. Validation experiment matrix (amendments 3, 4, 6 — NO test)

Mirrors the frozen C0-screening discipline
(`reports/05c_c0_reward_v2_screening_protocol.md`): matrix frozen before
results; no additions after outcomes; seed-paired comparisons; lexicographic
gates, no scalar score; "no valid configuration" is an acceptable outcome.

### 3.1 Frozen screening set — exactly 11 configurations

Full factorial of the screened sets (3·3·3·3·2 = 162) is infeasible and
statistically unnecessary; the frozen set is R0_ref plus one-factor-at-a-time
(OFAT) neighbors plus one stress-test interaction:

| config | β | κ | P_trunc | γ | w_lesion | varies |
|---|---|---|---|---|---|---|
| **R0_ref** | 0.05 | 0.03 | 1.0 | 1.0 | 2.0 | — (reference) |
| R1_beta_low | 0.02 | 0.03 | 1.0 | 1.0 | 2.0 | β |
| R2_beta_high | 0.10 | 0.03 | 1.0 | 1.0 | 2.0 | β |
| R3_kappa_low | 0.05 | 0.01 | 1.0 | 1.0 | 2.0 | κ |
| R4_kappa_high | 0.05 | 0.05 | 1.0 | 1.0 | 2.0 | κ |
| R5_ptrunc_low | 0.05 | 0.03 | 0.5 | 1.0 | 2.0 | P_trunc |
| R6_ptrunc_high | 0.05 | 0.03 | 2.0 | 1.0 | 2.0 | P_trunc |
| R7_gamma_099 | 0.05 | 0.03 | 1.0 | 0.99 | 2.0 | γ |
| R8_gamma_0995 | 0.05 | 0.03 | 1.0 | 0.995 | 2.0 | γ |
| R9_lesion_high | 0.05 | 0.03 | 1.0 | 1.0 | 5.0 | w_lesion |
| R10_spam_stress | 0.10 | 0.01 | 1.0 | 1.0 | 2.0 | β×κ interaction (max SELECT-spam pressure; stress test of the counterweights) |

Fixed for all 11: `w_clinical = 1.0, w_q = 1.0, λ = 0.01, μ = 0.05,
ι = 0.05, max_steps = 64`. **No R11. No second manual tuning round.**

### 3.2 Screening execution (frozen)

- Training seed = 0 for all 11 configs (paired on the exogenous seed);
  val_seed = 0; identical validation schedule across configs.
- Screening runs are **short: 2000 episodes** (inside the assigned
  1500–2500 band), validation every 250 episodes → 8 scheduled val events;
  checkpoint selection among scheduled events only (C0 §14 pattern).
- Device CPU; Dueling Double DQN incumbent hyperparameters carried from
  the B2-frozen set (lr 1e-4, batch 64, replay 50k, target sync 500,
  ε 1.0→0.05 decay 0.9995) — not tuned during screening; the DQN-family
  comparison (Exp-V2-A) happens only after the reward configuration is
  fixed.
- **Training set: the 65 labeled V2-train volumes only** (§5-R4).
- Validation: 18 labeled V2-val volumes × 3 deterministic restarts, greedy
  policy, volume = statistical unit (restart probabilities → mean → one
  prediction per volume); matched Random-K / Random-M baselines computed
  post-hoc from saved traces with the frozen constants
  (`BASELINE_SEED = 42`, `N_BASELINE_DRAWS = 1000`).
- R0_ref runs **first, alone**, followed by the C0-style technical sanity
  check (artifacts, finite metrics, reward components logged, truncation
  bookkeeping and replay-target types verified, no TEST access) before
  R1–R10 launch. A bug → STOP and re-audit; a merely poor result → the
  matrix is NOT altered.

### 3.3 Selection gates (validation only; lexicographic; C0/B1-mirrored)

- **G0 — validity / diagnostic acceptability (kill, no ranking):**
  val accuracy ≥ 15/18 on the 18 labeled val volumes; per-class recall
  floors and class-collapse constraints carried from B1 L1; invalid-STOP
  ≤ 5%; truncation rate ≤ 0.50; `diagnostic_complete` required (A1:
  truncated/unevaluable volumes stay in denominators as scored or
  incorrect — with V3 every truncation yields a forced prediction, so the
  denominator is inherently preserved); scripted-collapse rejection.
- **G1 — primary gate (non-degeneracy + lesion relevance):**
  (a) mean `n_unique_selected` on val **strictly > 1** (report the full
  distribution and `frac k ≥ 2`) with diagnosis preserved (G0 holds);
  (b) mean `n_selected` **not at the step-budget cap** (mean n_selected /
  max_steps < 0.5 — the over-selection degeneracy bound, symmetric to the
  1-scan degeneracy; spam is degeneracy too);
  (c) mean selected-lesion coverage above the selection-matched Random-K
  bar on validation (A2 primitive: K = n_selected per restart, 1000 draws).
- **G2 — ranking among G1-passers (lexicographic, no scalar score):**
  (i) coverage-above-Random-K margin; (ii) val accuracy; (iii) inspection
  efficiency (InspectionRatio, contextualized by Random-M); then
  (iv) selection efficiency.
- **G3 — analytic cross-check:** the trained policy's val `n_selected`
  distribution must be qualitatively consistent with the
  `v3_stop_economics.py` argmax-k distribution on val under the same
  coefficients (§2.4): a trained policy far above the analytic interior
  optimum flags reward hacking; one far below flags under-training.
- **Finalists:** ≤ 3 configs → full 5000-episode runs × 3 seeds;
  an advantage present in < 2 of 3 seeds is reported unstable, not
  selected (Level-6 pattern).

---

## 4. Pre-registration block (amendments 4, 6, 9)

**P_trunc candidate set and selection rule (amendment 6).** Candidates are
exactly **{0.5, 1.0, 2.0}** (R5, R0_ref, R6). Selection rule, computed on
validation **before any TEST unseal**: among G1-passing configurations,
choose the **smallest** P_trunc whose val truncation rate is < 0.10; if
none achieves < 0.10, choose the P_trunc minimizing val truncation rate
subject to G1 passing; ties break toward 1.0 (reference). The penalty is
never tuned on TEST, never adjusted after unseal, and its chosen value is
recorded with the validation artifacts that determined it.

**γ candidate set and selection rule (amendment 4).** Candidates exactly
**{0.99, 0.995, 1.0}** (R7, R8, R0_ref). γ affects learning targets only;
all reported returns are undiscounted. Rule: among G1-passing configs, γ
is selected by the G2 ranking; ties break toward **γ = 1.0** (removes the
≈0.45 structural present-value bonus for stopping at t=2 over t=64
measured in the methodology report). Train = learning, validation =
selection, TEST = never.

**Statistical-inference statement (amendment 9).** The Δ = 0.05
non-inferiority margin is a **descriptive proposal only**; no hard
Δ = 0.05 NI claim is pre-registered here or will be made on the basis of
this document. All V2 inferential statements will use:

- **case-key-clustered bootstrap CIs**: resampling unit = case key = eye
  (all of a key's same-eye repeat volumes move together), 10000 draws,
  frozen seed 44, 95% percentile intervals, reported at every operating
  point (every K in the budget curves), never volume/restart/seed×volume as
  the unit. Fellow-eye caveat (provenance amendment): an expected ~8
  unidentifiable fellow-eye pairs straddle V2 splits, so key-level
  clustering slightly under-covers patient-level dependence — stated as a
  limitation; a ground-truth case↔patient mapping, if ever obtained,
  re-opens the clustering unit;
- **paired effect sizes**: paired key-level bootstrap of per-key differences
  between methods (same case keys under every method), plus a standardized
  mean-difference effect size computed at key level; secondary metric
  families get Holm correction within family;
- any NI margin used at TEST time must be fixed from validation data and
  ratified in the frozen TEST protocol before unseal, reconciled with the
  achievable power of the 21-volume labeled V2 TEST cohort (Wilson
  half-widths ±13–17pp; the ≥40-patient power target is infeasible with
  this cohort and must be stated honestly).

**TEST sealing.** Nothing in this document authorizes TEST access.
`data/splits/v2/test.csv` remains sealed for metrics/tuning; the
stop-economics script refuses it by construction (§6). The C7-mirrored
freeze sequence (frozen protocol → frozen configs + SHA-256 per checkpoint
+ classifier hash pin → frozen eval semantics → frozen statistics →
audited evaluator → one-time unseal) governs the final evaluation.

---

## 5. Risks and design mitigations

- **R1 — SELECT-spam from β.** Net marginal incentive per extra scan is
  `w_clinical·E[ℓ] + β − κ − λ·(marginal steps)`; when `β > κ + λ·steps`
  and above-chance scans are abundant, the equilibrium sits at the budget
  cap. **Observed in the NON-FINAL smoke run**: both greedy policies hit
  k_max = 20 under R0_ref on 2 easy V1 volumes (§2.5). Counterweights:
  κ (terminal per-scan evidence cost), λ, the self-taxing signed ℓ for
  below-chance scans, gate G1(b) (cap-occupancy bound), and the κ/β
  screening grid including the R10 stress test. The design intent is an
  **interior, volume-adaptive** equilibrium — not maximal selection.
- **R2 — Burden-chasing from w_lesion on tiny-coverage volumes.** Burden
  is heavy-tailed: top-slice share of volume burden is a median 1.8%
  (per-scan max 0.125); with w_lesion = 5 a single top-slice SELECT earns
  ≈ 5 × 0.018 ≈ 0.09, and on low-`B_v` volumes normalized coverage jumps
  are larger per slice — inviting lesion hunting decoupled from diagnosis.
  Mitigations: lesion reward capped at `w_lesion·1` per episode; binding
  rule that the lesion channel stays ≤ the clinical total (lesion share of
  positive reward > 50% triggers review, V1 pattern); G0 diagnosis gate;
  w_lesion screened at {2.0, 5.0} only.
- **R3 — Per-scan logp noise on hard volumes (AMD3702-class).**
  Individual-scan logp is noisier than pooled; on volumes where the probe
  is erratic (central slice wrong, `p_true` ≈ 0.15, lesion at the
  periphery) the per-scan evidence signal is high-variance and equilibrium
  k will vary widely. Mitigations: the terminal `w_q·(L(S_final) − log(1/C))`
  still prices the *pooled decision*, so net accounting is consistent even
  when individual scans are noisy; per-class reporting of every metric;
  the analytic argmax-k cross-check (G3) specifically stratified by
  hard-subset membership. Note the channel can never pay for *confidently
  wrong* scans (ℓ uses the true class) — the residual risk is variance,
  not perverse incentive.
- **R4 — Unlabeled volumes have no masks → r_lesion undefined (binding
  restriction).** The 88 unlabeled volumes (65 of them outside the labeled
  train cohort; 12 unlabeled in val, 11 in test) have no lesion
  annotation; `B_v` does not exist and coverage is undefined — never
  zero, never fabricated. **V3 RL training is therefore restricted to the
  65 labeled V2-train volumes.** Unlabeled train volumes are never
  episodes; unlabeled val/test volumes are usable at most for
  navigation-level evaluation and never for coverage metrics. This
  shrinks the effective RL training cohort to 65 volumes / 65 case keys
  (eyes) and must be stated in every methods section.
- **R5 — γ = 1.0 and loops.** With γ = 1 a movement loop accumulates
  unbounded negative return, which corrects loop-state Q-values **only if
  visited**; off-distribution extrapolation (the AMD3702 mechanism) is
  otherwise untouched. Immediate-reversal masking (amendment 7) therefore
  remains REQUIRED as a mechanical floor at train and eval time, declared
  as an MDP-support change in methods, and is never claimed to solve
  navigation alone (9/9 masked episodes still truncated in the probe;
  one seed displaced into invalid-STOP spam — each guardrail ships only
  with its paired reward change).
- **R6 — Probe coupling.** The clinical channel credits per-scan
  `log P_true` under the pinned V2 probe; a weaker clean-split probe
  shifts the whole `E[ℓ]` distribution and hence every equilibrium k.
  All coefficient selections are valid only under the hash-pinned V2
  probe; any probe change (retraining, recalibration, evidence-noise
  ablation) re-opens coefficient selection from §3.
- **R7 — Residual telescoping in the terminal.** `w_q·(L(S_final) − log(1/C))`
  is itself bounded by `w_q·log 2`. This is intentional and harmless: it
  is paid **once**, at decision time, and prices decision quality rather
  than shaping acquisition; the per-step acquisition channels (Terms 1, 2)
  are telescope-free by construction (§2.2).

---

## 6. Verification record

- `src/env/oct_navigation_env_v2.py`: **absent at authoring time**
  (`src/env/` = `__init__.py`, `oct_navigation_env.py` only) → §1 written
  as normative spec from the approved assignment parameters.
- Script written: `experiments/v2_patient_clean/analysis/v3_stop_economics.py`
  (this phase). Smoke run: 2 labeled V2-train volumes against V1
  embeddings/probe, tag `SMOKE_V1_NONFINAL`, output in temp dir
  (`C:\tmp\v3_smoke\smoke.json`, not a project artifact) — script
  executes, reward arithmetic verified by hand on the k = 1 row of
  AMD0201 (R_v2old = 0.687 + 2.0×0.0064 − 0.01 + 0.998 ≈ 1.6879 ✓;
  R_v3_stop = 0.687 + 0.05 + 0.0128 − 0.01 + 0.687 − 0.03 ≈ 1.3968 ✓).
  TEST refusal verified (`--split-csv data/splits/v2/test.csv` → refused
  before read).
- Suggested conformance tests for `tests/test_env_v2.py` (for the
  implementing sibling; not yet written): (T1) cumulative clinical reward
  over k informative SELECTs exceeds `w_clinical·log 2` (non-telescoping);
  the equivalent V2-old trace does not; (T2) terminated vs truncated
  replay-target types recorded correctly, truncated target =
  `r + γ·V_forced`; (T3) truncation emits exactly
  `r_terminal(same evidence) − P_trunc`; (T4) PBRS γ-aware lesion form
  reduces to ΔCoverage at γ = 1; (T5) `B_v = 0` → r_lesion ≡ 0, coverage
  undefined; (T6) unlabeled volume never an episode; (T7) escalating
  revisit charges −μ·c_t with c_t from the visit histogram; boundary-clip
  exempt; (T8) invalid STOP semantics unchanged.
- No existing tracked file modified; no V1 artifact touched; no training;
  no TEST access. Only NEW files created (this report + the script).

---

## 7. Reconciliation record (env implementation vs §1 — ENV RECONCILER, Phase E)

`src/env/oct_navigation_env_v2.py` landed after §1 was written and deviated
from the normative spec in three binding ways (plus one default-coefficient
drift). All were reconciled in place against §1 (LEAD DECISION, adopted
exactly); tests updated in `tests/test_env_v2.py` (21/21 green; full suite
444 passed with only the 5 known-stale historical V1 pins in
`tests/test_env_semantics.py` failing, as expected). No V1/tracked file
touched; no TEST access.

**Change 1 — Clinical channel: pooled-difference → per-scan evidence (§1
Term 1).** The env implemented `r_clinical = w_clinical·(L(S_t) − L(S_{t−1}))`
(pooled logp difference, telescoping, bounded by `w_clinical·log 2`). Replaced
with the binding per-scan form `r_clinical = w_clinical·ℓ_{s_t}` where
`ℓ_s = log P(y_true | z_s) − log 0.5` is the newly selected scan's OWN signed
evidence under the frozen probe (new `_logprob_true_scan(pos)`; the pooled
`_logprob_true()` is now used only by the terminal terms). The cumulative
channel `E_t = Σ ℓ_i` is accumulated unboundedly — no max(0,·), no
running-max, no clamp (env tracks it as `clinical_sum`, logged as
`clinical_evidence_sum` in `episode_log()`). Rationale: this is the single
structural change that breaks telescoping (§2.2); pooled logp no longer
appears in any per-step shaping term. The docstring now states explicitly
that per-step clinical (per-scan sum `E_t`) and terminal (pooled
`L(S_final)`) are different quantities, so the V2-old double-count flag is
resolved by construction.

**Change 2 — Lesion channel: naive ΔCoverage → γ-exact PBRS (§1 Term 3,
amendment 4).** The env implemented `r_lesion = w_lesion·(Cov(S_t) −
Cov(S_{t−1}))` only. Replaced with the exact γ-aware PBRS form
`r_lesion = w_lesion·(γ·Cov(S_t) − Cov(S_{t−1}))` (Φ = w_lesion·Cov,
`F = γ·Φ(s') − Φ(s)`), with `gamma` as a constructor kwarg (default 1.0, at
which it reduces to naive ΔCoverage). Rationale: with γ < 1 the naive form is
not PBRS-exact and the shaping would not stay policy-invariant under the
γ ∈ {0.99, 0.995, 1.0} sweep.

**Change 3 — Truncation: flat penalty → Pardo-style forced-terminal value
(§1 Term 7, amendments 5+6).** The truncating transition carried only
`−trunc_pen`. Replaced with `r_forced − trunc_pen` where
`r_forced = w_q·(L(S_final) − log 0.5) − κ·k` is exactly the valid-STOP
terminal computed on the current evidence (with `k = 0 ⇒ r_forced = 0` by the
`L(∅)` convention), still with `terminated=False, truncated=True`
(bootstrap-correct). Truncation is now strictly worse than STOPping at the
same state by exactly `P_trunc`. The forced classification is still computed
and logged for evaluation (`truncation_forced_classification`, now also
carrying `forced_terminal_reward` and `logp_final`); the traced component
keys are unchanged (`r_terminal` carries the forced-terminal value,
`r_trunc` carries `−trunc_pen`, components still sum exactly to the step
reward).

**Change 4 (minor) — Default step cost 0.02 → 0.01.** The env defaulted
`step_cost=0.02`; §1.3 fixes `λ = 0.01` (labeled the V1/V2-old value).
Default aligned to the spec; no test pinned 0.02 implicitly (all tests use
explicit kwargs or `env.step_cost`).

**Conformance tests (§6 suggestions T1–T8, now realized):** per-scan `ℓ_s`
exactness positive AND negative (`test_r_clinical_positive_then_negative`,
incl. the pooled-vs-per-scan distinction at the same step); unbounded
cumulative clinical > 0.6932 with a scripted probe, exact sum, no clamp
(`test_r_clinical_unbounded_cumulative_no_clamp`); γ-exact PBRS identity for
γ = 0.99 and reduction to ΔCoverage at γ = 1.0
(`test_r_lesion_gamma_exact_pbrs`, `test_r_lesion_equals_pbrs_delta_coverage`);
truncation reward = terminal(current evidence) − `P_trunc` exactly with
`terminated=False` (`test_truncation_reward_equals_stop_terminal_minus_trunc_pen`,
`test_truncation_penalty_forced_classification_no_termination`,
`test_truncation_penalty_applies_with_empty_evidence`); all amendment-5/7
tests (termination flags, invalid STOP, duplicate SELECT, reversal masking,
escalating revisit, boundary clip) kept green.

---

## 8. Amendment A2 — ceiling-relative G0 recalibration (ratified by the project owner before finalist runs)

**Status:** RATIFIED by the project owner after the screening (11 configs,
2000 eps, seed 0), full-budget (R6/R7/R9, 5000 eps, seed 0), and amendment
round (R11/R12, 2000 eps, seed 0) evidence, and **before** the finalist
full-budget multi-seed runs were launched. TEST remains sealed; every
quantity below is validation-derived. Evidence artifacts:
`results/v2_patient_clean/analysis/screening_gates.json`,
`results/v2_patient_clean/analysis/full_budget_gates.json`,
`results/v2_patient_clean/analysis/amendment_round_gates.json`.

**Problem.** The original G0 diagnostic anchors (val accuracy ≥ 15/18; DME
recall ≥ 0.50) were calibrated on the **leaky-split V1 probe** (B1 L1,
`reports/05c_b1_validation_gates.md` §4–5). Under the clean hash-pinned V2
probe they are **provably unattainable**: the dense probe — which sees
*every* slice of every volume, the ceiling any selection policy is bounded
by in expectation — reaches on the 18 labeled val volumes only
(`results/v2_patient_clean/saturation/`):

- accuracy **12/18 (0.667)** pooled;
- DME recall **3/7 (0.4286)** majority-vote, **1/7 (0.1429)** pooled,
  **0.4448** slice-level — all below the pre-registered 0.50 floor.

A gate the dense ceiling itself fails measures the probe, not the agent.
Selection can also *exceed* the dense pooled ceiling because mean-pooling
dilutes the few DME-informative slices — observed: R12 reached 15/18 at
ep1000 and ep1500, above the dense pooled 12/18.

**Amended G0 diagnostic sub-gates (validation-derived, effective for the
finalist stage):**

- val accuracy ≥ **11/18** (dense pooled ceiling − 1 volume);
- DME recall ≥ **3/7 (0.4286)** (dense majority-vote ceiling);
- recall gap ≤ 0.50 (unchanged);
- truncation ≤ 0.50 (unchanged);
- invalid-STOP ≤ 0.05 (unchanged);
- all other G0 components unchanged: AMD recall ≥ 0.50, predicted-class
  count ≥ 2 per class, `diagnostic_complete`, scripted-collapse rejection.

G1, G2, G3 are unchanged in form; G1/G2 now operate downstream of the
amended G0.

**Rule-gap resolution.** The §4 P_trunc fallback ("choose the P_trunc
minimizing val truncation rate **subject to G1 passing**") had no applicable
case throughout screening/full-budget/amendment rounds because no config
passed G1 under the original G0. That fallback conditioning is **superseded
by this amendment**: **P_trunc = 2.0 is confirmed as the
truncation-penalty selection** — the only candidate value (pre-registered
set {0.5, 1.0, 2.0}) that produced majority-STOP behavior on validation
(R6@5000: truncation 0.31, STOP 0.69; R12@2000: truncation 0.39, STOP 0.61;
R11@2000: truncation 0.57 and falling; every P_trunc ≤ 1.0 run stayed at
0.57–1.00). Selection made on validation evidence only, recorded here as
the §4-required artifact.

**γ selection (amendment 4, finalist stage).** γ is decided on the
seed-paired finalist data: R11_lesion5_ptrunc2 (γ = 1.0) vs
R12_lesion5_ptrunc2_gamma099 (γ = 0.99), identical coefficients otherwise,
by the G2 lexicographic order per seed, requiring the **≥2/3 seed-stability
rule** (an advantage present in fewer than 2 of 3 seeds is reported
unstable, not selected); ties and unstable outcomes break toward
**γ = 1.0**. Seed-0 screening evidence (R12 > R11 on accuracy, DME recall,
truncation, invalid-STOP, coverage margin) is a decision input only, not a
selection.

**Finalist set (ratified):** R12_lesion5_ptrunc2_gamma099,
R11_lesion5_ptrunc2, R6_ptrunc_high — 5000 episodes × seeds {0, 1, 2}.
All finalists are dueling + double DQN; the DQN-family variant ablation
(Exp-V2-A) follows only after the reward configuration is fixed.
