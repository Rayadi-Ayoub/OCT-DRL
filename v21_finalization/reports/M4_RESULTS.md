# M4 Results — Bounded STOP-Economics Experiment

Sealed pre-registration: reports/V21_FINALIZATION_PREREGISTRATION.md (sealed 2026-10-27, before any M4 training).

## 1. Screen (3 kappa x seed 0 x folds {0,1} x 3000 eps)

| kappa | mean val reward | mean trunc rate | mean premature STOP | gate (i) trunc<=0.25 |
|---|---|---|---|---|
| 0.1 | 10.0973 | 0.7188 | 0.0000 | FAIL |
| 0.3 | 2.1192 | 1.0000 | 0.0000 | FAIL |
| 1 | -8.9082 | 0.6875 | 0.1875 | FAIL |

Selection rule trace (pre-registration section 5, in order): (i) discard mean screen-fold validation truncation > 0.25 -> discarded kappa=0.1 (trunc 0.719), kappa=0.3 (trunc 1.000), kappa=1 (trunc 0.688); (ii) among the rest, highest mean held-out validation reward; (iii) ties -> lower premature-STOP -> smaller kappa.

**SCREEN-FAILED: no kappa passed gate (i). NO final matrix was run; fallback = M1 (pre-registration section 7).**

## 2. Gates (screen-failed branch)

- G1/G2 (correctness/structure): PASS — test suite 78/78 green (incl. zero duplicate-SELECT/invalid-STOP, Phi(terminal)=0, fold-isolation, protected-paths guard); no MaskedActionError in any of the 6 screen runs (enforced masking: any executed duplicate SELECT or invalid STOP would have raised and failed the run; all runs completed).
- G3/G4/G5 (evaluated on the final matrix, pre-registration section 6): NOT RUN — the screen selected no point, so no final matrix exists to evaluate (section 5/§7).
- G4 evidence from the screen itself: every kappa point's mean screen-fold validation truncation exceeded 0.25 (0.719 / 1.000 / 0.688).

**M4 overall: SCREEN-FAILED. Fallback (pre-registration section 7): the final V2.1 model is M1, documented with its limitations (duplicate waste, thin coverage).**