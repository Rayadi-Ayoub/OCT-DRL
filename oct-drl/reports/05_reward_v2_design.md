# Phase 5A — Reward V2 Design (2026-10-19, refined after review)

> **DESIGN ONLY.** No code changed, no training, no coefficient tuning, no
> test-split use. This document defines Reward V2 mathematically for review
> before any implementation. Sources: reconciled env
> `src/env/oct_navigation_env.py` (original V1 reward + Phase 1.5
> corrections + Phase 2 logging), `reports/01_select_stop_audit.md`,
> `reports/01_5_environment_correction.md`, `reports/03_mask_alignment.md`,
> `reports/04_single_scan_informativeness.md`, `metadata/lesion_burden*.csv`.

> **Revision note (2026-10-19, review round 2):** (i) the terminal
> efficiency factor is now defined on **InspectionRatio =
> n_unique_visited / N_volume** (actual per-volume B-scan count), cleanly
> separated from episode-budget efficiency (§4, §5-E); (ii) the
> zero-total-lesion-burden case (`B_v = 0`) is explicitly defined (§4, §5-B,
> §9, test 14); (iii) the `log(1/2)` first-SELECT baseline is documented as
> a **new Reward-V2 design decision**, not historical V1 behavior (§5-A).

---

## 1. Exact current V1 reward (as coded, reconciled env)

One episode = one labeled volume (env trains on `df[df.labeled]` only).
State = `[z_t (512) | g_t (512) | pos | budget | 16-bin visit hist]`;
actions = {±1, ±8, ±32 moves, SELECT, STOP}; `max_steps = 64` budget.

Weights (env defaults, used by V1 and the σ=1.0 ablation):
`w_clinical=1.0, w_lesion=2.0, step_cost=0.01, revisit_pen=0.05,
w_terminal=1.0, invalid_pen=0.05`.

Per step `t`, with `k = |selected|`, `g = mean of selected embeddings`:

| # | Component | Current formula | When applied |
|---|---|---|---|
| 1 | Movement cost | `r = −step_cost = −0.01` | every move, incl. boundary-clipped non-moves (Phase 1.5 C) |
| 2 | Revisit penalty | `r −= revisit_pen = −0.05` | move lands on an already-visited slice |
| 3 | Clinical gain (SELECT) | `w_clinical · (logp_true(g_after) − prev_logp)`; `prev_logp` init **0.0** at reset, updated after each SELECT | novel SELECT only |
| 4 | Lesion novelty (SELECT) | `w_lesion · max(0, burden[pos] − covered_burden)`, `covered_burden` = running max of selected slice burdens | novel SELECT only |
| 5 | Duplicate SELECT | `−revisit_pen = −0.05`, budget consumed, no state change | SELECT on already-selected slice |
| 6 | Invalid STOP | `−invalid_pen = −0.05`, budget consumed, **no termination** (Phase 1.5 A) | STOP with `selected == []` |
| 7 | Terminal (STOP) | `w_terminal · (±1 correct/wrong) · max(0.2, 1 − k/max_steps)` | valid voluntary STOP (k ≥ 1) |
| 8 | Truncation | no terminal reward, no prediction; `termination_type="truncated"` | `t ≥ max_steps` without STOP |

### Component assessment

| Component | Purpose | Problem | Keep / Modify / Remove |
|---|---|---|---|
| Movement cost (−0.01/step) | Price inspection time | Sound; scale is interpretable (full-budget wandering = −0.64 ≈ a wrong terminal) | **Keep** (as λ) |
| Revisit penalty (−0.05) | Discourage re-inspection | Correct after Phase 1.5 C (boundary clip exempt); keep distinct from step cost | **Keep** (as μ) |
| Clinical gain (Δlogp) | Value new diagnostic information | (a) First-SELECT baseline `prev_logp=0.0` means the first SELECT is *always* non-positive (logp ≤ 0) — mathematically valid but it taxes the mandatory first selection; (b) with the strong frozen classifier one good slice saturates logp, so later SELECTs earn ≈0 — accuracy-only pressure vanishes after slice 1 | **Modify**: baseline → `log(1/C)` (uniform prior); keep delta form |
| Lesion novelty (2.0 · Δrunning-max burden) | Reward finding lesion tissue | Numerically negligible: max slice burden 0.1255, so the entire term ≤ 0.25/episode and typically ≈0.02 (RESULTS.md: "numerically negligible"). Running-max novelty is not volume coverage — it ignores how much lesion remains | **Modify**: replace with normalized volume coverage gain |
| Duplicate SELECT (−0.05) | Prevent reward farming | Works (no double-count in `selected`/`g`) | **Keep** |
| Invalid STOP (−0.05, no termination) | Block zero-select shortcut | Phase 1.5 fix; exactly the "STOP valid only after ≥1 SELECT" constraint the directive mandates | **Keep** |
| Terminal ±1 × efficiency | Score final decision + speed | Efficiency factor `1 − k/64` counts **selections, not inspection** — an agent can visit 64 slices, select 1, and get efficiency 0.98. And dividing by the *budget* (64) is not a statement about the *volume* (305–512 scans). Misaligned with the real cost (fraction of the OCT volume inspected) | **Modify**: efficiency from InspectionRatio = `n_unique_visited / N_volume` |
| Truncation (no terminal) | Separate truncation from learned STOP | Correct since Phase 1.5 D | **Keep** |

## 2. Weaknesses of V1 (summary)

1. **Lesion term is decorative** — 2 orders of magnitude below the terminal
   term; cannot shape behavior (confirmed in RESULTS.md and Ablation 3).
2. **Efficiency mismeasured twice over** — the terminal factor uses
   `n_selected` (selections, not inspection: scanning the whole budget and
   selecting once is scored as "efficient") **and** normalizes by the step
   budget (64) instead of the actual volume depth `N_volume` (305–512).
   `visited ≠ selected`; `budget ≠ volume`.
3. **First-SELECT clinical gain always ≤ 0** — baseline 0.0 instead of an
   information-theoretic zero-information baseline.
4. **Terminal is binary correctness only** — no credit for confidence,
   coverage, or where the agent looked; combined with (2), V1 provably
   admits degenerate attractors (Phase 1 audit; fixed semantically in 1.5,
   but the reward still does not *value* coverage or true efficiency).
5. Historical zero-select shortcut — closed by Phase 1.5 A; **must not be
   reintroduced** (V2 keeps invalid-STOP semantics unchanged).

## 3. Phase-4 implications (binding for the design)

- Central-1 = test 1.000 / val 0.944: a **non-adaptive** single center scan
  nearly solves classification. Accuracy can no longer evidence adaptive
  navigation → Reward V2 must make **inspection efficiency and lesion
  coverage first-class**, and success metrics must beat Central-1/Random-K
  on the efficiency–coverage frontier, not raw accuracy.
- Random-1 ≈ 0.58–0.73 → arbitrary scans are insufficient; genuine search
  has value (for AMD).
- Lesion asymmetry: AMD zero-burden acc 0.327 vs lesion+ 0.908; DME
  zero-burden 0.969 vs lesion+ 0.995. **"No annotated lesion" ≠ "no useful
  information"** (DME is separable from global morphology). The clinical
  and lesion terms must stay separate; lesion coverage must not dominate.
- Spearman(burden, confidence) ≈ 0.69/0.70 → lesion coverage is a
  meaningful, confidence-correlated shaping signal that Central-1 does not
  optimize.
- Top-slice coverage share (from `metadata/lesion_burden.csv`): the
  highest-burden slice holds a median **1.8%** of a volume's total burden
  (AMD p25–p75: 1.1–2.8%; DME: 1.6–2.2%) → per-SELECT coverage gains are
  naturally O(0.01–0.03); full-volume coverage sums to exactly 1.
- Volume depth varies: 512 B-scans for 190/192 volumes, **DME0101 = 350**,
  **DME1501 = 305** (Phase 3). Any per-volume normalized quantity must use
  the actual `N_volume`, never a hardcoded 512 and never the 64-step budget.

## 4. Reward V2 — final formula

```
r_t = α · r_clinical · 1[novel SELECT]
    + β · r_lesion  · 1[novel SELECT]
    − λ · 1[budget-consuming step]
    − μ · 1[genuine revisit ∨ duplicate SELECT]
    + ν · r_terminal · 1[valid STOP]
    − ι · 1[invalid STOP]
```

with

```
r_clinical  = log P_true(g_after) − log P_true(g_before)
              baseline for the first SELECT: log P_true(g_before) := log(1/C) = −log 2

r_lesion    = Coverage_after − Coverage_before          (see B_v rules below)

r_terminal  = ( +1 if correct else −1 ) · max(e_min, 1 − InspectionRatio)
```

where

```
InspectionRatio = n_unique_visited / N_volume        # N_volume = actual B-scan
                                                     # count of this volume
                                                     # (512 for 190/192 vols;
                                                     # 350 for DME0101; 305 for DME1501)

B_v             = Σ_j burden_j                       # total annotated lesion burden
B_v > 0:  Coverage_t = ( Σ_{i ∈ selected_t} burden_i ) / B_v,  clipped to [0,1]
B_v = 0:  r_lesion ≡ 0  and  Coverage := undefined   # "no positive annotated
                                                     #  lesion burden" — never
                                                     #  synthesize lesion reward
```

Two efficiency notions are kept **distinct** by design:

1. **Episode-budget efficiency** = `n_steps / max_steps` — an internal
   bookkeeping quantity, priced linearly by the per-step cost −λ and
   reported in logs as `budget_ratio`. It answers "how much of the allowed
   interaction budget was used?".
2. **InspectionRatio** = `n_unique_visited / N_volume` — the scientifically
   primary measure: "how much of the actual OCT volume was examined?". It
   is the efficiency factor inside `r_terminal` and a first-class metric
   (§12, §14). The reconciled env already computes it exactly this way
   (`_info()`: `n_unique_visited / self.n` with per-volume `n`).

Greek letters are coefficients (§7); `1[·]` are indicators.
Dynamics, action space, state, and stopping constraint are **unchanged**:
a voluntary STOP remains valid only after ≥1 explicit SELECT; STOP never
implicitly SELECTs; truncation stays reward-free and distinct.

## 5. Definition of each term

**A. Clinical information gain — `α · r_clinical`**
- *Formula:* above; `P_true` from the frozen md5-verified classifier on the
  pooled selected vector `g` (evidence-noise path `probe_feats()` retained
  for the σ-ablation line, σ=0 default).
- *First-SELECT baseline — documented status:* `log(1/C)` with C=2 →
  `log(0.5) ≈ −0.693`. **This is a NEW Reward-V2 design decision, not
  historical V1 behavior.** Original V1 used `prev_logp = 0.0` (verified in
  the recovered source), which made every first SELECT non-positive. The
  V2 baseline is the log-probability of an uninformative balanced binary
  prior — the mathematically correct "no evidence yet" reference. It is
  computed as a constant, so the classifier is **never queried on the zero
  vector** (`cls(zeros)` remains unreachable) and STOP with an empty
  selection stays invalid. Chosen on information-theoretic grounds only;
  the test split played no role.
- *Range:* theoretically unbounded below (logp → −∞); in practice bounded
  by classifier confidence. From Phase 4: median true-class p ≈ 0.69
  (logp ≈ −0.37), lesion+ slices p ≈ 0.9–1.0 (logp ≈ −0.1…0). Typical
  first-SELECT gain: +0.3 (random-quality slice) to +0.6 (good slice);
  later SELECTs ≈ 0 once confident — the desired "new information only"
  property (delta of an increasing-but-saturating quantity).
- *Why:* values NEW diagnostic evidence; a useful non-lesion DME slice
  still earns clinical reward (asymmetry-safe, §8).

**B. Lesion coverage gain — `β · r_lesion`**
- *Formula:* `Coverage_after − Coverage_before` with
  `Coverage_t = (Σ_{i ∈ selected_t} burden_i) / B_v` clipped to [0,1] when
  `B_v > 0`. Coverage is a set sum over unique selected slices, so it is
  **monotone non-decreasing**, **novel-only by construction** (duplicates
  never re-enter `selected`), and **≤ 1** always.
- *Zero-denominator safeguard:* if `B_v = 0` (an annotated volume with no
  positive lesion burden), then `r_lesion ≡ 0` for the whole episode and
  coverage is recorded as **undefined — "no positive annotated lesion
  burden"**, not as 0% achieved or 100% achieved. No artificial lesion
  reward is ever created. (Defensive: Phase 3 verified all 104 labeled
  volumes have positive masks, so `B_v > 0` holds everywhere in practice;
  the 88 all-zero-mask volumes are UNLABELED and never episodes — §9.)
- *Range:* per SELECT ∈ [0, ~0.03] typically (top slice ≈ 1.8% median);
  episode total ∈ [0, 1]; with β = 2 the maximum lifetime lesion reward is
  2.0 — comparable to one correct terminal, not dominant.
- *When:* novel SELECT, labeled training volumes only (env trains on
  `df[df.labeled]`; the 88 unlabeled volumes are never episodes and never
  lesion ground truth — §9).
- *Why:* makes lesion discovery a first-class objective that Central-1 does
  not optimize; normalized, no arbitrary ×100 scaling.

**C. Exploration efficiency — `−λ` per budget-consuming step**
- *Applies to:* every move, every SELECT, every invalid STOP — i.e., every
  consumption of the step budget. Inspection is priced per action taken,
  independent of selection. This is where **episode-budget efficiency**
  (`n_steps / max_steps`) enters the reward: linearly, as cost.
- *Range:* [−0.02, −0.005] per step (candidate); worst case −64λ ≈ −0.64
  at λ=0.01 ≈ one wrong terminal — interpretable scale.
- *Why:* `visited ≠ selected`; wandering must accumulate cost (test 11).
  Complemented by the terminal factor (E), which carries the
  volume-relative InspectionRatio signal.

**D. Revisit cost — `−μ`**
- *Applies to:* moving onto an already-visited slice; duplicate SELECT
  (same value, V1 semantics).
- *Explicitly NOT applied to:* boundary-clipped non-moves — Phase 1.5 fix C
  preserved (only −λ there).
- *Why:* distinct, stronger signal than λ against redundant inspection.

**E. Terminal — `ν · r_terminal`**
- *Formula:* `±1 (correct/wrong) · max(e_min, 1 − InspectionRatio)`,
  `InspectionRatio = n_unique_visited / N_volume`, `e_min = 0.2` retained.
  **Changed from V1 in two steps:** selections → unique visited scans
  (inspection, not retention), and step budget → actual volume depth
  (305–512, per volume). 64 is the interaction budget, not the OCT volume
  size; the terminal factor now measures the clinically meaningful
  quantity — what fraction of the volume was examined.
- *Consequence of the budget cap:* with max_steps = 64 and N = 512, an
  episode inspects at most 12.5% of a volume, so the factor spans
  ≈ [0.875, 1.0] under the current budget. That modest spread is
  intentional and honest: continued inspection is already priced linearly
  by −λ (component C), while the terminal factor contributes the
  volume-relative signal and differentiates cleanly between, e.g.,
  8-slice (factor ≈ 0.984) and 64-slice (0.875) inspections. `e_min`
  stays as a robustness floor if `max_steps` or `N_volume` ever change.
- *Range:* [−1, +1] in general; [−1, −0.875] ∪ [+0.875, +1] under the
  current budget on 512-slice volumes (slightly wider on DME0101/DME1501:
  64/350 ≈ 0.183, 64/305 ≈ 0.210 → factors down to ≈ 0.817 / 0.790).
- *Why:* rewards sufficient, correct, *efficiently obtained* information
  and stopping before unnecessary exploration; no fixed-K pressure — the
  agent chooses k freely (the directive's only constraint is k ≥ 1 for a
  valid STOP).

**F. Invalid STOP — `−ι`** (ι = 0.05, unchanged): no termination, no
classifier call, budget consumed. Truncation: unchanged (no terminal
reward, `termination_type="truncated"`).

## 6. Expected reward ranges (per episode)

| component | typical | extreme |
|---|---|---|
| Σ clinical | +0.3 … +0.7 (1–2 good SELECTs) | negative if SELECTs mislead (rare, strong head) |
| Σ lesion (β=2) | +0.02 … +0.2 | +2.0 only at 100% volume coverage |
| Σ step cost (λ=0.01) | −0.05 … −0.20 | −0.64 (full budget) |
| Σ revisit (μ=0.05) | 0 … −0.15 | −3.2 (pathological) |
| terminal (ν=1) | +0.9 … +1.0 correct, low inspection | −1.0 wrong; ±0.79 at full budget on the smallest volume |
| **episode total** | ≈ +1.1 … +1.6 good episode | ≈ −1.7 bad episode |

All components O(0.01–1) — no arbitrary rescaling anywhere.

## 7. Coefficient strategy

Anchors (fixed): **α = 1.0** (logp deltas are naturally scaled),
**ν = 1.0** (correctness is the reference unit of reward), ι = 0.05,
e_min = 0.2.

Initial candidate ranges (to be narrowed on **train + val only**):

| coeff | range | initial | rationale |
|---|---|---|---|
| α | 1.0 (fixed) | 1.0 | reference scale |
| β | [1.0, 5.0] | 2.0 | full coverage worth ≈ 1–2 correct terminals; V1's 2.0 retained but now multiplies a normalized quantity |
| λ | [0.005, 0.02] | 0.01 | V1 value; full-budget wandering ≈ wrong terminal |
| μ | [0.02, 0.10] | 0.05 | V1 value; 5×λ keeps revisits distinctly worse than steps |
| ν | 1.0 (fixed) | 1.0 | anchor |

Selection procedure (later, **not now**): small grid over (β, λ, μ) only —
e.g. β ∈ {1,2,4}, λ ∈ {0.005,0.01,0.02}, μ ∈ {0.02,0.05,0.1} — training on
the train split, selecting by val performance on the Phase-5B metric set
(§14) with priority: efficiency–coverage frontier vs Central-1/Random-K,
then val accuracy. **The test split is never touched by any design or
tuning decision** (binding since Phase 4, §5 there). No large hyperparameter
search is planned; component magnitudes stay interpretable.

## 8. AMD/DME asymmetry handling

- Terms stay **separate**: `r_clinical` (any diagnostic evidence, lesion or
  not) and `r_lesion` (annotated-lesion coverage only). A zero-burden DME
  slice that is diagnostic earns clinical reward and zero lesion reward —
  correct behavior, explicitly testable (anti-hacking test 12).
- No class-conditional coefficients (would double the tuning budget and
  invite test leakage); instead **per-class reporting** of every metric
  (Phase 4 directive) so asymmetric behavior is visible, not hidden.
- Lesion coverage can never dominate: it is capped at β·1 ≈ 2 per episode
  and its per-SELECT increments are ~0.02·β, while clinical+terminal set
  the main scale. Conversely coverage cannot be gamed into negativity
  (monotone, novel-only).
- Expected qualitative difference (accepted, monitored): DME episodes will
  saturate clinical confidence almost anywhere → policy should inspect
  little; AMD episodes require genuine search for PED-bearing central
  slices → more inspection is *correct* there. The reward does not force
  symmetric behavior; the metrics report it per class.

## 9. Lesion ground-truth rules (binding)

1. Burden/masks are used for **training reward shaping only** — never in
   the observation/state (state stays `[z|g|pos|budget|hist]`; test 9).
2. At validation/test, burden is **post-hoc evaluation only**
   (lesion-coverage metric), never reward.
3. The 88 unlabeled volumes have no annotation: excluded from any
   lesion-aware reward or coverage evaluation; their all-zero masks are
   never read as "lesion-free" (transfer correction stands).
4. Burden source = stored npz/embedding burden (verified identical,
   Phase 3); the 128×128 downsampling-loss artifact (≤1.8% of burden) is
   documented and affects nothing the env consumes.
5. **Zero-denominator rule:** for an annotated volume with `B_v = 0`,
   `r_lesion ≡ 0` and coverage is logged as undefined ("no positive
   annotated lesion burden"). No volume — annotated or not — ever
   fabricates lesion reward. (Currently vacuous: all 104 labeled volumes
   have `B_v > 0`, Phase 3; kept as a hard safeguard.)

## 10. Stopping semantics (unchanged from Phase 1.5, restated)

- Valid voluntary STOP ⟺ `n_selected ≥ 1`; otherwise invalid (−ι, no
  termination, budget consumed).
- STOP never implicitly SELECTs the current scan.
- Zero-vector classification is unreachable: the classifier is only called
  on `g` pooled from ≥1 real selected embedding.
- Truncation (budget exhaustion) is a distinct `termination_type`, carries
  no terminal reward and no prediction, and is never counted as learned
  STOP.

## 11. Anti-reward-hacking tests (to implement with V2; not yet written)

1. STOP before any SELECT → invalid, no termination, −ι.
2. STOP does not add the current position to `selected` or `g`.
3. Duplicate SELECT yields no additional `r_lesion` (Coverage unchanged).
4. Re-visiting slices yields ≤ 0 cumulative reward (−λ − μ each time).
5. Boundary-clipped move → −λ only, `n_revisits` unchanged.
6. Coverage monotone non-decreasing across novel lesion-bearing SELECTs.
7. Coverage ≤ 1 for every episode and every volume.
8. Unlabeled volume → lesion term identically 0 / episode impossible
   (env episode set is labeled-only); coverage metric undefined, not 0-reward.
9. Observation vector contains no mask/burden-derived element (state schema
   test on `_state()`).
10. Truncated episode: `termination_type="truncated"`, no terminal
    component in the reward trace.
11. Pure-wander policy (never SELECT) accumulates ≈ −64λ − revisits and
    cannot reach positive reward.
12. On a synthetic zero-burden DME-like volume with a confident classifier,
    a diagnostically useful SELECT earns positive `r_clinical` with
    `r_lesion = 0`.
13. Coefficient-selection code path accepts train/val splits only (a
    `split="test"` argument raises).
14. Synthetic annotated volume with `B_v = 0`: every SELECT yields
    `r_lesion = 0` exactly, no NaN/inf, coverage reported as undefined
    ("not informative"), and total reward is unaffected by the lesion
    channel.
15. Terminal efficiency uses actual volume depth: on a synthetic volume
    with `N_volume = 305`, the same inspection pattern yields
    `InspectionRatio = n_unique_visited / 305` (not /512, not /64), and the
    terminal factor equals `max(e_min, 1 − InspectionRatio)`.

## 12. Required logging (extends Phase 2 instrumentation)

Per step (reward-trace `components` dict): `r_clinical`, `r_lesion`,
`r_step`, `r_revisit`, `r_terminal`, `invalid_stop_penalty`, `r_total`.
Per episode (extend `episode_log()`): `n_steps`, `n_unique_visited`,
`n_selected`, `n_revisits`, **`inspection_ratio = n_unique_visited /
N_volume`** (actual volume depth — already the env's `_info()` definition),
**`budget_ratio = n_steps / max_steps`**, `selection_ratio`,
`lesion_coverage` (final Coverage_t; `null` + flag `"no positive annotated
lesion burden"` when `B_v = 0`), `termination_type`, plus existing
prediction fields. Per-component sums make reward hacking detectable
post-hoc (e.g., lesion share of total reward per class).

## 13. Planned reward ablations (defined, NOT to run yet)

| ablation | α | β | λ | μ | ν | question |
|---|---|---|---|---|---|---|
| A. clinical only | 1 | 0 | 0.01 | 0.05 | 1 | does diagnostic gain alone shape navigation? |
| B. lesion only | 0 | 2 | 0.01 | 0.05 | 1 | does coverage alone produce salience seeking? |
| C. clinical + lesion | 1 | 2 | 0.01 | 0.05 | 1 | complementary or redundant gradients? |
| D. clinical + efficiency | 1 | 0 | 0.01 | 0.05 | 1 (+InspectionRatio efficiency) | isolates the efficiency fix |
| E. full Reward V2 | 1 | 2 | 0.01 | 0.05 | 1 | the proposed reward |

Same DQN config as V1 (Dueling Double DQN, 5000 episodes, max_steps 64),
train split only; selection among ablations by val metrics.

## 14. Validation strategy

- **Splits:** all coefficient/architecture decisions on train + val. Test
  remains sealed for the final evaluation of the frozen chosen
  configuration (one touch).
- **Primary metrics (navigation/efficiency, the contribution):**
  **InspectionRatio** (`n_unique_visited / N_volume`, volume-relative),
  episode-budget ratio (`n_steps / max_steps`, reported alongside but never
  substituted for InspectionRatio), n_unique_visited, episode length,
  n_selected, SelectionRatio, n_revisits, lesion coverage, learned-STOP
  rate and stop position; Precision@K / Recall@K of selected slices vs
  lesion-positive set (post-hoc, labeled volumes).
- **Diagnostic metrics (secondary):** accuracy, sensitivity, specificity,
  precision, F1, ROC-AUC — per class (AMD/DME) and per split.
- **Baselines (eval only):** Random-K, Central-K, Uniform-K, Full-volume
  (dense 512), Oracle-K (post-hoc upper bound, explicitly not deployable).
  Central-K is the key comparator: Reward V2 succeeds by matching/beating
  Central-1 accuracy while showing superior coverage-per-inspection, or
  dominating it on the efficiency–coverage frontier — not by accuracy alone.
- All evaluation episodes: greedy policy, 3 random restarts/volume (V1
  protocol), fixed seeds, per-class reporting.

## 15. Success criteria for Reward V2 (pre-registered)

1. No degenerate policy: zero-select STOP impossible (semantic), pure-wander
   strictly negative, duplicate SELECT non-profitable (tests 1–5, 11).
2. Agent beats Random-K at equal InspectionRatio on val accuracy and val
   lesion coverage; reaches ≥ Central-1 diagnostic performance on val while
   achieving lesion coverage Central-1 cannot (post-hoc coverage of the
   central slice is whatever it is — not optimized).
3. Lesion coverage of selected sets significantly above chance at equal k
   (val, per class).
4. Learned STOP: termination_type="stop" dominant over "truncated"; stop
   occurs before budget exhaustion on most val episodes.
5. Per-class behavior reported and interpretable (AMD search vs DME early
   confidence), consistent with Phase-4 findings.
6. Every reward component logged; no component dominates total reward in a
   way inconsistent with this design (e.g., lesion share >50% of positive
   reward would trigger review).

## Recommendation

**READY TO IMPLEMENT REWARD V2** — pending your review of this design.

The design closes the V1 reward defects (decorative lesion term,
selection-based and budget-referenced efficiency, ill-posed first-SELECT
baseline) with normalized, interpretable, volume-relative quantities;
defines the zero-lesion-burden safeguard explicitly; preserves every
Phase 1.5 semantic correction; respects all constraints (no action-space
change, no min-k gate, no test-set tuning); and is fully testable against
the 15 anti-reward-hacking tests before any training run.
