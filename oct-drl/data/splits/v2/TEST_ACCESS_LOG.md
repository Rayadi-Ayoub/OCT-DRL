# V2 TEST ACCESS LOG

Append-only audit log of every access to `data/splits/v2/test.csv`, per
`reports/v2_final_test_protocol.md` (§6). The V2 TEST split was created sealed
on 2026-10-24 and was never read for any metric, tuning, or selection purpose
before the entry below.

| # | UTC timestamp | Access | Purpose | Operator | Scope |
|---|---|---|---|---|---|
| 1 | 2026-10-25T14:31:21Z | **ONE-TIME UNSEAL** (owner-approved) | Final frozen evaluation of the V2 method (Dueling Double DQN, Reward V3 = R12, gamma 0.99, three equal seeds) and frozen baselines under `reports/v2_final_test_protocol.md`; git HEAD `c80cbe7` | Kimi Code agent, on explicit owner approval recorded in session | Diagnostics, navigation metrics, lesion coverage + matched Random-K (seed 42, 1000 draws), budget curves K in {1,2,5,10,20,40} for all frozen baselines incl. never-deployable ORACLE and frozen Attention-MIL, case-key-clustered bootstrap CIs (10000 draws, seed 44), failure taxonomy, test-cohort latency (10 warmup + 30 runs) |

**Decision freeze:** no threshold, coefficient, checkpoint, or split changes are
permitted after this unseal, regardless of outcome. Negative and mixed results
stand. Any later access must be appended below with the same fields.
