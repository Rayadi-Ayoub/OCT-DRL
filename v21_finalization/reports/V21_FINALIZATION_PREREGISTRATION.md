# Finalization Pre-Registration — Bounded STOP-Economics Experiment (M4)

Sealed: 2026-10-27, BEFORE any M4 training or results. Equivalent to a
protocol addendum (call it A2); interpretation impact: adds one bounded
screen+final arm to Phase 1; no existing gate is relaxed; the M1-complies
fallback is fixed in advance.

## 1. Why this experiment is essential

The thesis contribution includes *learned stopping*. Phase 1 showed:
- M1 passes all gates but retains V2-era duplicate-SELECT waste and thin
  coverage (+0.010).
- M2/M3 deliver zero waste and a 10× coverage gain (+0.11–0.13) but fail
  gate G4 (truncation 0.665/0.731 vs ≤ 0.25).
- The verified mechanism (Phase-1 results §3): with duplicate SELECTs
  unreachable, the per-scan clinical evidence term (~+0.7/unique selection)
  dominates the terminal −κ·k (κ=0.03) and step costs, so the policy
  acquires until the budget expires. The binding constraint is terminal
  STOP economics, not action validity.

## 2. Hypothesis (falsifiable)

H4: Strengthening the terminal acquisition-cost term κ (and only κ, with
P_trunc restored to the R12 value 2.0) reduces CV truncation to ≤ 0.25
while preserving: zero duplicate/invalid actions (structural), diagnostic
validity (G3), and a coverage advantage over matched-K random whose
clustered-bootstrap CI excludes 0 (G5).

## 3. Task-objective vs shaping (explicit distinction)

κ is part of the TERMINAL OBJECTIVE (net diagnostic value of the selected
set minus acquisition cost) — changing κ changes what is being optimized,
and is declared as such. The PBRS lesion-shaping channel is NOT touched
(policy-invariance discipline preserved; Φ(terminal)=0 stays). No new
reward terms are introduced.

## 4. Configurations (fixed in advance)

Base = M2 (fractional actions + full masking + selection state).
Grid: κ ∈ {0.1, 0.3, 1.0} (R12 κ=0.03 included implicitly via M2/M3
evidence); P_trunc = 2.0; w_lesion = 5.0; step_cost = 0.01; all other
coefficients frozen at R12.1 defaults. No other degrees of freedom.

## 5. Screen and selection rule (gate-aware; fixes the Phase-1 lesson)

Screen: 3 grid points × seed 0 × folds {0,1} × 3000 episodes.
Selection (in order): (i) discard grid points whose mean screen-fold
validation truncation > 0.25; (ii) among the rest, highest mean held-out
validation reward; (iii) ties → lower premature-STOP rate → smaller κ.
If NO grid point passes (i): M4 is marked "screen-failed" and NO final
matrix is run; the fallback (§7) activates.
The Phase-1 lesson (reward-only screen picked the worst-truncation point)
is hereby corrected: the screen is now gate-aware by construction.

## 6. Final matrix and acceptance criteria

If the screen selects a point: final = 3 seeds {0,1,2} × 5 folds × 5000
episodes, fold-specific probes (the sealed Phase-1 fold probes, reused
unchanged — same eligible components across arms).
Acceptance: M4 passes all five sealed gates G1–G5 (protocol v1.0 §8,
unmodified), evaluated on pooled OOF (83 volumes, volume-level), all seeds
reported, headline = 3-seed mean±SD.

## 7. Predeclared fallback

If the screen fails or the final matrix fails any gate: the final V2.1
model is **M1** (the only Phase-1 arm passing all five gates), documented
with its limitations (duplicate waste, thin coverage). No further reward
iterations occur in this finalization.

## 8. Compute budget

Screen: 6 runs / 18k episodes. Final: 15 runs / 75k episodes.
Total ≤ 93k episodes (≈1.2–2.9 h sequential; ≤6 parallel workers).
Hard stop: 120k episodes or 4 h wall; descope = drop to seeds {0,1}
(documented if triggered).

## 9. Protection

Frozen V2 repo, NEH package, v21_planning, and v21_research are read-only.
Code is COPIED into v21_finalization; data reads (fold embeddings/probes)
are read-only from v21_research. All new outputs stay in v21_finalization.
