# RECOVERY VERIFICATION (2026-10-19)

Recovery package: `Drlkimi/octdrl-recovery-2026` (206 MB), verified against
the current project. No checkpoints were modified or resaved. A full
pre-reconciliation backup exists at
`workspace/backups/oct-drl_prereconciliation_2026-10-19.tar.gz` (+ patch
series `oct-drl_newsession-patches_2026-10-19.tar.gz`).

## 1. Recovery package inventory

- `checkpoints/`: classifier.pt, agent.pt, agent_noisy.pt, weak_classifier.pt
- `src/`: full original tree (agents, datasets, env, evaluation, models,
  preprocessing, training)
- `scripts/`: audit_select_stop.py, eval_agent.py, train_weak_classifier.py
- `reports/`: 01_select_stop_audit.md, audit_raw.json (151 KB raw traces)
- `results/`: v1_original/ (train_classifier logs ×2, train_rl.log,
  extract logs, verification png), v3_classifier_ablation/
  (train_rl_noisy.log, weak_classifier.json)
- `data/processed/metadata.csv` (original), `data/splits/*.csv`
- `oct-drl.git.bundle` (122 MB, complete history), redundant
  `oct-drl_recovery_2026-10-18.tar.zst` (same package, 62 entries),
  README.md, RESULTS.md, requirements.txt, tests/test_env_semantics.py
- **No MANIFEST file, no npz data, no embeddings in the package.**

## 2. Recovered original artifacts

All of §1 copied into the project (env reconciled, see §9). Checkpoints
copied to `checkpoints/` (git-ignored, as in the original repo).

## 3. Missing artifacts (still)

- The 148 remaining processed npz volumes (package contains none) —
  processed data remains **44/192**.
- Original `metadata.csv` recovered; original virtualenv freeze not needed.
- No Phase-0 `reports/00_*` file existed (Phase-0 records live in
  RESULTS.md + commit 44922ba).

## 4. Checkpoint hashes (recomputed)

| file | size | md5 | historical record | match |
|---|---|---|---|---|
| classifier.pt | 45,024,205 | **76b468f6c769**0f2669bb39de64f77fcd | 76b468f6c769 | ✓ |
| agent.pt | 1,343,665 | **ed2acbd4a4f6**9e9674188fa6dc56506d | ed2acbd4a4f6 | ✓ |
| agent_noisy.pt | 1,344,133 | e9398a181ced5efc04cfc12343fab4bc | — | n/a |
| weak_classifier.pt | 13,229 | 04cf0d19c7d5751db8da1f9be3c12477 | — | n/a |

sha256: classifier b7bc17cb…, agent b60d479d… (recorded for future checks).

## 5. classifier.pt validity

Structure: `{encoder: ResNet18 features (120 tensors), classifier:
head.0/head.3 MLP (512→128→2), val_acc: 0.9655}`. Loads `strict=True` into
the original `VolumeClassifier`. Zero-vector forward → logits
[-0.062, +0.085] → **pred 1 (DME)** — the audited zero-vector→DME bias
confirmed on the genuine checkpoint. val_acc 0.9655 matches RESULTS.md
(0.966).

## 6. agent.pt validity

`{q: DuelingQNet state_dict (body.0/2, value, advantage), eps: 0.05, steps:
52037}` — loads `strict=True` into `DuelingQNet(state_dim=1042,
n_actions=8)`. agent_noisy.pt likewise (steps 61184). weak_classifier.pt:
PCA(4)+logreg probe with acc_by_k, consistent with Ablation-3 notes.

## 7. V1 algorithm reconfirmation — Dueling Double DQN

1. Checkpoint keys `body.*` / `value.*` / `advantage.*` (DuelingQNet layout;
   plain QNet would be `net.*`).
2. `src/models/dqn.py`: DuelingQNet = shared body + value + advantage streams
   with mean-advantage subtraction.
3. `src/agents/dqn_agent.py`: defaults `double=True, dueling=True`.
4. `learn()`: online net argmax selects action, target net evaluates it
   (Double-DQN semantics); smooth-L1 loss; target sync every 500 steps.
5. `src/training/train_rl.py` constructs the agent with those defaults.
6. `scripts/eval_agent.py` loads with `dueling=True`.
**V1 = Dueling Double DQN — reconfirmed from primary sources.**

## 8. Original vs reconstructed source differences

| # | Difference | Class |
|---|---|---|
| 1 | Reconstruction used a plain class; original subclasses `gym.Env` with spaces, `np_random` | E (framework) |
| 2 | Original filters `df[df.labeled]` (env never sees unlabeled volumes); reconstruction kept all rows | E (semantic) |
| 3 | Original first-SELECT clinical baseline: `prev_logp = 0.0`, never calls classifier on empty pool (`_logprob_true` returns 0.0); reconstruction used `cls(zeros)`, then Phase 1.5 changed it to `log(0.5)` | E (accidental) |
| 4 | Original attribute `cls`, `covered_burden` (running max via novelty accumulation), `prev_logp`; reconstruction `classifier`, `_max_burden_selected` (equivalent), per-select baseline | E / F |
| 5 | Original reset returns `{}`; reconstruction returned info dict | F |
| 6 | Original classifier: internal mean-pool, `head` attr, Dropout(0.3), 1-D logits (2,); reconstruction: `net` attr, no dropout, batched (1,2) | E |
| 7 | Zero-selection STOP, boundary false-revisit, truncation-without-label: identical in both (pinned by the 18 historical tests, 18/18 on both) | A |
| 8 | All Phase-1.5 fixes and Phase-2 logging exist only in the corrected code | B / C (approved) |

**Resolution:** original restored as base; classes-E differences removed;
class-B/C approved changes reapplied (§9).

## 9. Reconciliation decisions

`src/env/oct_navigation_env.py` = **original V1 file + approved changes
only**: (a) empty-STOP invalid (-invalid_pen, budget consumed, no classifier
call); (b) STOP stays explicit; (c) boundary clip = step cost only, no false
revisit; (d) termination_type "stop"/"truncated"; (e) unique_visited,
n_revisits, InspectionRatio/SelectionRatio in info; (f) Phase-2 trace +
episode_log(); (g) pred in info at valid STOP. **The original V1 reward
semantics (prev_logp=0.0 baseline, covered_burden novelty, efficiency floor
0.2) are preserved exactly — the reconstruction-era log(0.5) baseline was
reverted as an accidental difference.**

- `src/models/classifier.py`: original restored verbatim (reconstruction
  replaced). `dqn.py`, `encoder.py`, `weak_classifier.py`, `src/agents/`,
  `src/datasets/`, `src/preprocessing/`, `src/training/`: original restored.
- `src/evaluation/`: original `__init__.py` + retained Phase-2/3 modules
  (`navigation_log.py`, `lesion_metadata.py`).
- `scripts/`: 3 originals restored + retained `phase3_mask_audit.py`.
- `reports/`, `results/v1_original`, `results/v3_classifier_ablation`,
  `data/processed/metadata.csv`, `requirements.txt` (original), README
  (original + status banner): restored. `.gitignore`: union of both.

## 10. Code files replaced/restored

See §9. The reconstructed env/classifier survive in the pre-reconciliation
backup and in git history (commit 9be029f and earlier).

## 11-13. Phase 1.5 fixes retained / Phase 2 logging retained / Phase 3 tooling retained

All retained (§9); every Phase-1.5/2/3 test passes on the reconciled base
(§14).

## 14. Test results (reconciled code, actually executed)

`python -m pytest tests/` → **53 passed, 5 failed**:
- Historical V1 suite (`test_env_semantics.py`, md5-identical to original):
  13/18. The 5 failures pin exactly the V1 flaws removed by the approved
  Phase-1.5 fixes (2× boundary false-revisit, zero-vector STOP,
  empty STOP without classifier, empty-STOP budget count).
- Phase 1.5 suite: **20/20** · Phase 2 suite: **8/8** · Phase 3 suite: **11/11**.

**R8 provenance check (original code + genuine checkpoint, read-only):**
zero-selection STOP gave free positive reward on **6/6** DME val volumes;
boundary clamp charged step+revisit (−0.06); duplicate SELECT −0.05;
truncation produced no terminal reward. The recovered V1 reproduces the
audited flaws exactly.

## 15. Full-data status

44/192 processed volumes (package added none). Final training/evaluation
remains **BLOCKED** on the remaining 148 npz.

## 16. Embedding status

104/104 labeled embeddings present locally; IDs exactly match the labeled
split volumes; burden equals npz stored burden (Phase-3 test). Package
contained none to compare; no conflicts.

## 17. Split/leakage status

Splits in package md5-identical to local (train 124 / val 29 / test 39;
labeled 65/18/21). Zero patient-eye overlap re-verified (train∩val=0,
train∩test=0, val∩test=0). No duplicate volume IDs across splits.

## 18. Git-history status

Bundle verified (`git bundle verify`: complete history). All four
historical commits present: `71f4c94` (V1), `9882e60` (Ablation 3),
`44922ba` (Phase 0), `8691175` (Phase 1), plus memory commits `4fb3698`,
`cdfc138`. Fetched **non-destructively** into the current repo as branch
`original-history`; the new-session master history is untouched. Bundle
archived at `workspace/backups/oct-drl.git.bundle`.

## 19. Unresolved conflicts

None. RESULTS.md md5-identical between package and project. No
same-name/different-hash data collisions (no npz/embeddings in package).

## 20. Final verdict

**RECOVERY VERIFIED — READY FOR PHASE 4** (with the genuine frozen
classifier.pt, original source reconciled, all approved phase work retained,
and tests green). Phase 4 itself was NOT run. Final training/evaluation
remains blocked only by the missing 148 processed volumes (not needed for
Phase 4, which runs on the complete 104-embedding set).
