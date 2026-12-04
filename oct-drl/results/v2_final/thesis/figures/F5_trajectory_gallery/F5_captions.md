## F5 — Trajectory gallery (frozen VALIDATION trajectories)

Copied verbatim from `results/v2_patient_clean/navigation/figures/` (frozen artifact; no re-rendering). Captions from the frozen `figure_manifest` in `results/v2_patient_clean/navigation/navigation_metrics.json`.

### F5.1 — `traj_amd_success_AMD0401_seed0r0.png`
- **amd_success** — AMD0401 (AMD), seed0 r0: STOP @ step 54, correct terminal prediction, selected 5, unique visited 30, revisits 0, lesion coverage 0.0486, oscillations 0.
- Selection criteria (frozen): correct valid-STOP AMD episode; max burden-mass coverage, tie-break shortest episode, then (seed, volume, restart)

### F5.2 — `traj_dme_success_DME1301_seed2r1.png`
- **dme_success** — DME1301 (DME), seed2 r1: STOP @ step 61, correct terminal prediction, selected 3, unique visited 18, revisits 10, lesion coverage 0.0106, oscillations 0.
- Selection criteria (frozen): correct valid-STOP DME episode; max burden-mass coverage, tie-break shortest episode, then (seed, volume, restart)

### F5.3 — `traj_failure_DME1601_seed1r0.png`
- **failure** — DME1601 (DME), seed1 r0: STOP @ step 45, WRONG terminal prediction, selected 6, unique visited 16, revisits 6, lesion coverage 0.0547, oscillations 0.
- Selection criteria (frozen): wrong terminal prediction; prefer valid-STOP episodes, then highest confidence in the wrong prediction (prob_pred), then (seed, volume, restart)

### F5.4 — `traj_highest_revisit_AMD3002_seed0r1.png`
- **oscillation_fallback_highest_revisit** — AMD3002 (AMD), seed0 r1: truncated at 64, correct terminal prediction, selected 2, unique visited 16, revisits 47, lesion coverage 0.0104, oscillations 0.
- Selection criteria (frozen): NO episode contains an immediate A->B->A reversal (Amendment-7 reversal masking blocked them at action selection); showing the highest-revisit episode instead, tie-break (seed, volume, restart)

### F5.5 — `traj_early_stop_AMD3002_seed1r1.png`
- **early_stop** — AMD3002 (AMD), seed1 r1: STOP @ step 36, correct terminal prediction, selected 4, unique visited 32, revisits 1, lesion coverage 0.0211, oscillations 0.
- Selection criteria (frozen): valid-STOP episode with the smallest stop_step, tie-break fewest selections, then (seed, volume, restart)
