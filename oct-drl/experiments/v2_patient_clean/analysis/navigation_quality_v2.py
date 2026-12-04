"""Phase L: navigation quality + trajectory visualization on the FROZEN V2
final model (Dueling Double DQN, Reward-V3 R12, three equal seeds).

Reads (read-only):
  - runs/v2_patient_clean/R12_lesion5_ptrunc2_gamma099/seed{0,1,2}/
      val_traces_ep5000.jsonl        (18 volumes x 3 restarts x 3 seeds)
  - data/embeddings_v2/<VOLUME>.emb.pt   (per-scan burden only, post-hoc)

NEVER reads any test split (refused by name). No training, no classifier
queries: everything is computed from the frozen trace records plus the
post-hoc burden vectors. Fully deterministic (no RNG at all).

Per-step positions are reconstructed from start_pos + action_sequence under
the env's transition rule (move actions 0..5 = {-32,-8,-1,+1,+8,+32} with
boundary clipping to [0, depth-1]; SELECT/STOP/invalid actions do not move
the agent — src/env/oct_navigation_env_v2.py). Reconstruction is validated
against the logged visited_indices (start + position after each successful
move) for every trace; any mismatch aborts the run.

Metric definitions (plain, documented here and mirrored into the JSON):
  unique_visited    = trace n_unique_visited (positions actually landed on,
                      counting the start; boundary-clipped non-moves do not
                      count, per env semantics)
  InspectionRatio   = unique_visited / volume_depth (env convention)
  selected          = trace n_selected (unique SELECTed scans)
  SelectionRatio    = selected / volume_depth
  revisits          = trace n_revisits (landings on an already-visited
                      position); revisit_rate = revisits / n_steps
  episode_length    = trace n_steps (a valid STOP consumes no budget, so
                      stopped episodes have len(action_sequence) = n_steps+1)
  stop_step_norm    = stop_step / MAX_STEPS (WHEN in the budget the agent
                      stopped; stopped episodes only)
  stop_pos_norm     = stop position / (volume_depth - 1) (WHERE the agent
                      stopped; stopped episodes only)
  truncation_rate   = fraction of episodes with termination_type=truncated
  invalid_stop_rate = invalid_stop_count / n_steps, per episode
  lesion_coverage   = burden-mass coverage = sum(burden[selected]) /
                      sum(burden), capped at 1 (== trace lesion_coverage;
                      verified per trace)
  Precision@K       = fraction of the K selected scans with burden > 0
                      (K = actual selections; undefined -> null when K = 0)
  Recall@K          = fraction of the burden-positive scans that were
                      selected (undefined -> null when no burden-positive
                      scans; never happens on this cohort — all B_v > 0)
  action shares     = executed-action histogram over all 8 actions
                      (-32,-8,-1,+1,+8,+32,SELECT,STOP), including the final
                      STOP of stopped episodes
  premature_stop    = terminated via valid STOP with n_selected < 2
                      (V1 failure-mode definition, security_safety_audit 4b)
  oscillation       = immediate-reversal count: per-step positions with
                      p[i] == p[i+2] and p[i] != p[i+1] (A->B->A)

Outputs:
  results/v2_patient_clean/navigation/navigation_metrics.json
  results/v2_patient_clean/navigation/figures/*.png  (5 panels, dark, 150dpi)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy import stats

ROOT = Path(__file__).resolve().parents[3]
RUN_DIR = ROOT / "runs" / "v2_patient_clean" / "R12_lesion5_ptrunc2_gamma099"
EMB_DIR = ROOT / "data" / "embeddings_v2"
OUT_DIR = ROOT / "results" / "v2_patient_clean" / "navigation"
FIG_DIR = OUT_DIR / "figures"

SEEDS = (0, 1, 2)
MAX_STEPS = 64
# src/env/oct_navigation_env_v2.py:149-152 — action id -> move delta.
MOVE_DELTAS = (-32, -8, -1, +1, +8, +32)
ACTION_NAMES = ("-32", "-8", "-1", "+1", "+8", "+32", "SELECT", "STOP")
DPI = 150


def _refuse_test(path_like) -> None:
    if "test" in Path(path_like).name.lower():
        raise SystemExit(f"REFUSED: TEST split is sealed ({path_like}).")


def load_traces(seed: int) -> list[dict]:
    path = RUN_DIR / f"seed{seed}" / "val_traces_ep5000.jsonl"
    _refuse_test(path)
    traces = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                traces.append(json.loads(line))
    return sorted(traces, key=lambda t: (t["volume_idx"], t["restart_id"]))


def load_burden(volume_id: str) -> np.ndarray:
    blob = torch.load(EMB_DIR / f"{volume_id}.emb.pt", map_location="cpu",
                      weights_only=True)
    return blob["burden"].numpy()


def reconstruct_positions(t: dict) -> list[int]:
    """Per-step positions: positions[0] = start; positions[i] = position
    after action i-1 (i = 1..len(action_sequence))."""
    pos = int(t["start_pos"])
    n = int(t["volume_depth"])
    positions = [pos]
    for a in t["action_sequence"]:
        a = int(a)
        if a < 6:
            pos = int(np.clip(pos + MOVE_DELTAS[a], 0, n - 1))
        positions.append(pos)
    return positions


def validate_trace(t: dict, positions: list[int]) -> None:
    """Cross-check reconstruction against logged fields; abort on mismatch."""
    vid = f"{t['volume_id']} r{t['restart_id']}"
    # visited_indices = start + position after each SUCCESSFUL move.
    successful_moves = [positions[0]]
    for i in range(1, len(positions)):
        if int(t["action_sequence"][i - 1]) < 6 and positions[i] != positions[i - 1]:
            successful_moves.append(positions[i])
    if successful_moves != [int(i) for i in t["visited_indices"]]:
        raise SystemExit(f"RECONSTRUCTION MISMATCH (visited_indices) on {vid}")
    if len(set(positions)) != int(t["n_unique_visited"]):
        raise SystemExit(f"RECONSTRUCTION MISMATCH (n_unique_visited) on {vid}")
    sel = [int(i) for i in t["selected_indices"]]
    if sorted(set(sel)) != sorted(sel) or not set(sel) <= set(positions):
        raise SystemExit(f"RECONSTRUCTION MISMATCH (selected_indices) on {vid}")
    expected_len = int(t["n_steps"]) + (1 if t["terminated"] else 0)
    if len(t["action_sequence"]) != expected_len:
        raise SystemExit(f"RECONSTRUCTION MISMATCH (n_steps) on {vid}")
    if t["terminated"] and int(t["action_sequence"][-1]) != 7:
        raise SystemExit(f"RECONSTRUCTION MISMATCH (final STOP) on {vid}")


def oscillation_count(positions: list[int]) -> int:
    """Immediate A->B->A reversals in the per-step position sequence."""
    p = positions
    return sum(1 for i in range(len(p) - 2)
               if p[i] == p[i + 2] and p[i] != p[i + 1])


def episode_metrics(t: dict, burden: np.ndarray,
                    positions: list[int]) -> dict:
    n = int(t["volume_depth"])
    k = int(t["n_selected"])
    sel = [int(i) for i in t["selected_indices"]]
    b_pos = burden > 0
    n_burden_pos = int(b_pos.sum())
    sel_pos = sum(1 for s in sel if burden[s] > 0)
    b_total = float(burden.sum())
    mass_cov = min(1.0, float(burden[sel].sum()) / b_total) \
        if b_total > 0 and sel else 0.0
    logged_cov = t.get("lesion_coverage")
    if logged_cov is not None and abs(mass_cov - float(logged_cov)) > 1e-6:
        raise SystemExit(
            f"COVERAGE MISMATCH on {t['volume_id']} r{t['restart_id']}: "
            f"recomputed {mass_cov} vs logged {logged_cov}")
    stopped = t["termination_type"] == "stop"
    return {
        "volume_id": t["volume_id"],
        "disease": t["disease"],
        "restart_id": int(t["restart_id"]),
        "true_label": int(t["true_label"]),
        "terminal_pred": int(t["terminal_pred"]),
        "correct": bool(int(t["terminal_pred"]) == int(t["true_label"])),
        "terminated": bool(t["terminated"]),
        "termination_type": t["termination_type"],
        "unique_visited": int(t["n_unique_visited"]),
        "inspection_ratio": int(t["n_unique_visited"]) / n,
        "selected": k,
        "selection_ratio": k / n,
        "revisits": int(t["n_revisits"]),
        "revisit_rate": int(t["n_revisits"]) / int(t["n_steps"]),
        "episode_length": int(t["n_steps"]),
        "stop_step_norm": (int(t["stop_step"]) / MAX_STEPS) if stopped else None,
        "stop_pos_norm": (positions[-1] / (n - 1)) if stopped else None,
        "truncated": bool(t["truncated"]),
        "invalid_stop_count": int(t["invalid_stop_count"]),
        "invalid_stop_rate": int(t["invalid_stop_count"]) / int(t["n_steps"]),
        "lesion_coverage": mass_cov if b_total > 0 else None,
        "precision_at_k": (sel_pos / k) if k > 0 else None,
        "recall_at_k": (sel_pos / n_burden_pos) if n_burden_pos > 0 else None,
        "n_k0": k == 0,
        "premature_stop": bool(stopped and k < 2),
        "first_select_position": (int(t["first_select_position"])
                                  if t["first_select_position"] is not None
                                  else None),
        "max_burden_position": int(np.argmax(burden)),
        "oscillations": oscillation_count(positions),
        "mask_blocked": int(t.get("n_mask_blocked_steps", 0)),
    }


def _summary(vals: list[float]) -> dict:
    a = np.asarray(vals, dtype=float)
    return {"mean": float(a.mean()), "std": float(a.std(ddof=0)),
            "median": float(np.median(a)), "min": float(a.min()),
            "max": float(a.max())}


def aggregate(episodes: list[dict], traces: list[dict]) -> dict:
    def col(name):
        return [e[name] for e in episodes if e[name] is not None]

    actions = np.zeros(8, dtype=np.int64)
    total_steps = 0
    for t in traces:
        for a in t["action_sequence"]:
            actions[int(a)] += 1
        total_steps += int(t["n_steps"])
    n_ep = len(episodes)
    stopped = [e for e in episodes if e["termination_type"] == "stop"]
    first_sel = [e for e in episodes if e["first_select_position"] is not None]
    agg = {
        "n_episodes": n_ep,
        "n_stopped": len(stopped),
        "stop_rate": len(stopped) / n_ep,
        "truncation_rate": sum(e["truncated"] for e in episodes) / n_ep,
        "unique_visited": _summary(col("unique_visited")),
        "inspection_ratio": _summary(col("inspection_ratio")),
        "selected": _summary(col("selected")),
        "selection_ratio": _summary(col("selection_ratio")),
        "k0_episodes": sum(e["n_k0"] for e in episodes),
        "select_actions_total": int(actions[6]),
        "duplicate_select_total": int(actions[6])
        - sum(e["selected"] for e in episodes),
        "duplicate_select_share_of_select_actions":
            float((int(actions[6]) - sum(e["selected"] for e in episodes))
                  / actions[6]) if actions[6] else None,
        "revisits_total": sum(e["revisits"] for e in episodes),
        "revisits": _summary(col("revisits")),
        "revisit_rate": _summary(col("revisit_rate")),
        "episode_length": _summary(col("episode_length")),
        "stop_step_norm": _summary(col("stop_step_norm")) if stopped else None,
        "stop_pos_norm": _summary(col("stop_pos_norm")) if stopped else None,
        "invalid_stop_total": sum(e["invalid_stop_count"] for e in episodes),
        "invalid_stop_rate": _summary(col("invalid_stop_rate")),
        "lesion_coverage": _summary(col("lesion_coverage")),
        "precision_at_k": _summary(col("precision_at_k")),
        "precision_at_k_n_defined": len(col("precision_at_k")),
        "recall_at_k": _summary(col("recall_at_k")),
        "recall_at_k_n_defined": len(col("recall_at_k")),
        "premature_stop_count": sum(e["premature_stop"] for e in episodes),
        "premature_stop_share_of_stops":
            (sum(e["premature_stop"] for e in stopped) / len(stopped))
            if stopped else None,
        "premature_stop_share_of_episodes":
            sum(e["premature_stop"] for e in episodes) / n_ep,
        "accuracy_restarts": float(np.mean([e["correct"] for e in episodes])),
        "oscillation_episodes": sum(e["oscillations"] > 0 for e in episodes),
        "oscillations_total": sum(e["oscillations"] for e in episodes),
        "action_distribution": {
            ACTION_NAMES[i]: {
                "count": int(actions[i]),
                "share": float(actions[i] / actions.sum()),
            } for i in range(8)},
        "mask_blocked_total": sum(e["mask_blocked"] for e in episodes),
        "total_budget_steps": total_steps,
    }
    if len(first_sel) >= 3:
        rho, p = stats.spearmanr(
            [e["first_select_position"] for e in first_sel],
            [e["max_burden_position"] for e in first_sel])
        agg["first_select_vs_max_burden_spearman"] = {
            "rho": float(rho), "p_value": float(p), "n": len(first_sel)}
    else:
        agg["first_select_vs_max_burden_spearman"] = None
    return agg


# ------------------------------------------------------------- figures ----
def pick_figures(episodes: list[dict]) -> list[dict]:
    """Deterministic, documented selection criteria (frozen in this script).
    All picks are over the pooled 162 restarts; ties broken by
    (seed, volume_idx, restart_id) ascending."""
    def key(e):
        return (e["seed"], e["volume_idx"], e["restart_id"])

    picks = []

    amd_ok = [e for e in episodes if e["terminated"] and e["correct"]
              and e["true_label"] == 0]
    amd = min(amd_ok, key=lambda e: (-e["lesion_coverage"],
                                     e["episode_length"], key(e)))
    picks.append({"kind": "amd_success", "ep": amd, "criteria":
                  "correct valid-STOP AMD episode; max burden-mass coverage, "
                  "tie-break shortest episode, then (seed, volume, restart)"})

    dme_ok = [e for e in episodes if e["terminated"] and e["correct"]
              and e["true_label"] == 1]
    dme = min(dme_ok, key=lambda e: (-e["lesion_coverage"],
                                     e["episode_length"], key(e)))
    picks.append({"kind": "dme_success", "ep": dme, "criteria":
                  "correct valid-STOP DME episode; max burden-mass coverage, "
                  "tie-break shortest episode, then (seed, volume, restart)"})

    wrong = [e for e in episodes if not e["correct"]]
    fail = min(wrong, key=lambda e: (not e["terminated"],
                                     -float(e["prob_pred"]), key(e)))
    picks.append({"kind": "failure", "ep": fail, "criteria":
                  "wrong terminal prediction; prefer valid-STOP episodes, "
                  "then highest confidence in the wrong prediction "
                  "(prob_pred), then (seed, volume, restart)"})

    osc = [e for e in episodes if e["oscillations"] > 0]
    if osc:
        o = min(osc, key=lambda e: (-e["oscillations"], key(e)))
        picks.append({"kind": "oscillation", "ep": o, "criteria":
                      "max immediate-reversal (A->B->A) count, tie-break "
                      "(seed, volume, restart)"})
    else:
        o = min(episodes, key=lambda e: (-e["revisits"], key(e)))
        picks.append({"kind": "oscillation_fallback_highest_revisit",
                      "ep": o, "criteria":
                      "NO episode contains an immediate A->B->A reversal "
                      "(Amendment-7 reversal masking blocked them at action "
                      "selection); showing the highest-revisit episode "
                      "instead, tie-break (seed, volume, restart)"})

    early = min((e for e in episodes if e["terminated"]),
                key=lambda e: (e["stop_step"], e["selected"], key(e)))
    picks.append({"kind": "early_stop", "ep": early, "criteria":
                  "valid-STOP episode with the smallest stop_step, tie-break "
                  "fewest selections, then (seed, volume, restart)"})
    return picks


def plot_trajectory(pick: dict, burdens: dict[str, np.ndarray],
                    traces_by_key: dict, out_path: Path) -> None:
    e = pick["ep"]
    t = traces_by_key[(e["seed"], e["volume_idx"], e["restart_id"])]
    positions = reconstruct_positions(t)
    steps = np.arange(len(positions))
    burden = burdens[e["volume_id"]]
    b_norm = burden / burden.max() if burden.max() > 0 else burden
    n = int(t["volume_depth"])
    selected = set(int(i) for i in t["selected_indices"])
    sel_steps = [i for i, p in enumerate(positions)
                 if i > 0 and int(t["action_sequence"][i - 1]) == 6
                 and positions[i] in selected]
    # first successful SELECT at each selected position (markers)
    sel_marks = {}
    for i in sel_steps:
        sel_marks.setdefault(positions[i], i)

    with plt.style.context("dark_background"):
        fig, ax = plt.subplots(figsize=(9, 5))
        xspan = max(len(positions), 8)
        # Burden profile underlay: HORIZONTAL fill (y = B-scan index, shared
        # with the trajectory's position axis; width = normalized burden,
        # scaled to 30% of the episode-length x-span).
        ax.fill_betweenx(np.arange(n), 0, b_norm * xspan * 0.30,
                         color="#8855ff", alpha=0.45, lw=0, zorder=1,
                         label="lesion burden (norm., horiz.)")

        ax.plot(steps, positions, color="#55c1ff", lw=1.4, alpha=0.9,
                marker=".", ms=4, zorder=3, label="position (per step)")
        ax.scatter([0], [positions[0]], marker="o", s=90, color="#ffffff",
                   zorder=5, label=f"start ({positions[0]})")
        if sel_marks:
            ax.scatter(list(sel_marks.values()), list(sel_marks.keys()),
                       marker="*", s=220, color="#39d353", zorder=6,
                       edgecolors="#0a0a0a", linewidths=0.6,
                       label=f"SELECT (k={len(selected)})")
        if t["terminated"]:
            ax.scatter([len(positions) - 1], [positions[-1]], marker="X",
                       s=200, color="#ff5555", zorder=7,
                       edgecolors="#0a0a0a", linewidths=0.6,
                       label=f"STOP (step {t['stop_step']})")
        else:
            ax.scatter([len(positions) - 1], [positions[-1]], marker="D",
                       s=110, color="#ffb454", zorder=7,
                       edgecolors="#0a0a0a", linewidths=0.6,
                       label="truncated @64")
        mb = int(np.argmax(burden))
        ax.axhline(mb, color="#ff77aa", ls="--", lw=1.0, alpha=0.7,
                   label=f"max-burden scan ({mb})")
        ax.set_xlim(-1, xspan)
        ax.set_ylim(-8, n + 8)
        ax.set_xlabel("step")
        ax.set_ylabel("B-scan index")
        outcome = ("correct" if e["correct"] else "WRONG")
        term = "STOP" if t["terminated"] else "TRUNC"
        ax.set_title(
            f"{e['volume_id']} (seed{e['seed']} r{e['restart_id']}) — "
            f"{term}, {outcome} | k={e['selected']}, "
            f"vis={e['unique_visited']}, rev={e['revisits']}, "
            f"cov={e['lesion_coverage']:.2f}")
        ax.legend(loc="upper left", fontsize=8, framealpha=0.4)
        fig.tight_layout()
        fig.savefig(out_path, dpi=DPI, facecolor=fig.get_facecolor())
        plt.close(fig)


def main() -> None:
    for p in (RUN_DIR, EMB_DIR):
        _refuse_test(p)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    burdens: dict[str, np.ndarray] = {}
    all_episodes: list[dict] = []
    per_seed_episodes: dict[int, list[dict]] = {}
    per_seed_traces: dict[int, list[dict]] = {}
    traces_by_key = {}

    for seed in SEEDS:
        traces = load_traces(seed)
        per_seed_traces[seed] = traces
        eps = []
        for t in traces:
            vid = t["volume_id"]
            if vid not in burdens:
                burdens[vid] = load_burden(vid)
            positions = reconstruct_positions(t)
            validate_trace(t, positions)
            e = episode_metrics(t, burdens[vid], positions)
            e["seed"] = seed
            e["volume_idx"] = int(t["volume_idx"])
            e["stop_step"] = (int(t["stop_step"])
                              if t["stop_step"] is not None else None)
            e["prob_pred"] = (float(t["terminal_probs"][int(t["terminal_pred"])])
                              if t.get("terminal_probs") else 0.0)
            eps.append(e)
            all_episodes.append(e)
            traces_by_key[(seed, e["volume_idx"], e["restart_id"])] = t
        per_seed_episodes[seed] = eps

    per_seed = {f"seed{s}": aggregate(per_seed_episodes[s],
                                      per_seed_traces[s]) for s in SEEDS}
    pooled_traces = [t for s in SEEDS for t in per_seed_traces[s]]
    pooled = aggregate(all_episodes, pooled_traces)

    picks = pick_figures(all_episodes)
    manifest = []
    for pick in picks:
        e = pick["ep"]
        fname = f"traj_{pick['kind'].replace('oscillation_fallback_highest_revisit', 'highest_revisit')}_{e['volume_id']}_seed{e['seed']}r{e['restart_id']}.png"
        plot_trajectory(pick, burdens, traces_by_key, FIG_DIR / fname)
        manifest.append({
            "kind": pick["kind"], "file": f"figures/{fname}",
            "selection_criteria": pick["criteria"],
            "volume_id": e["volume_id"], "seed": e["seed"],
            "restart_id": e["restart_id"], "disease": e["disease"],
            "termination_type": e["termination_type"],
            "correct": e["correct"],
            "n_selected": e["selected"],
            "n_unique_visited": e["unique_visited"],
            "n_revisits": e["revisits"],
            "episode_length": e["episode_length"],
            "stop_step": e["stop_step"],
            "lesion_coverage": e["lesion_coverage"],
            "oscillations": e["oscillations"],
        })

    out = {
        "provenance": {
            "script": str(Path(__file__).relative_to(ROOT)),
            "model": "V2 FINAL: Dueling Double DQN, Reward-V3 R12 "
                     "(w_clinical=1.0, w_lesion=5.0, beta=0.05, "
                     "step_cost=0.01, revisit_pen=0.05, w_term_q=1.0, "
                     "kappa=0.03, trunc_pen=2.0, invalid_pen=0.05, "
                     "gamma=0.99, max_steps=64), three equal seeds",
            "reads": [str(RUN_DIR.relative_to(ROOT)) +
                      "/seed{0,1,2}/val_traces_ep5000.jsonl",
                      str(EMB_DIR.relative_to(ROOT)) +
                      "/<VOLUME>.emb.pt (burden only, post-hoc)"],
            "test_access": "none (test.csv refused by name)",
            "rng": "none (fully deterministic)",
            "reconstruction_validation":
                "per-step positions reconstructed from start_pos + "
                "action_sequence under env transition rules; validated "
                "against logged visited_indices, n_unique_visited, "
                "selected_indices, n_steps and final-STOP action on all "
                "162 traces; recomputed burden-mass coverage verified "
                "against logged lesion_coverage (|diff| <= 1e-6)",
        },
        "definitions": {
            "InspectionRatio": "unique_visited / volume_depth",
            "SelectionRatio": "selected / volume_depth",
            "revisit_rate": "n_revisits / n_steps",
            "stop_step_norm": "stop_step / 64 (stopped episodes only)",
            "stop_pos_norm": "stop position / (depth-1) (stopped only)",
            "Precision@K": "fraction of the K selected scans with burden>0; "
                           "null when K=0",
            "Recall@K": "fraction of burden-positive (burden>0) scans "
                        "selected; null when no burden-positive scans",
            "burden_mass_coverage": "sum(burden[selected])/sum(burden), "
                                    "capped at 1 (== env lesion_coverage)",
            "premature_stop": "valid STOP with n_selected<2 (V1 failure-mode "
                              "definition, security_safety_audit.md 4b)",
            "oscillation": "immediate A->B->A reversal in per-step positions",
            "accuracy_restarts": "per-RESTART terminal correctness (the "
                                 "headline 12/16/13-of-18 numbers are "
                                 "per-VOLUME restart-averaged; not recomputed "
                                 "here)",
        },
        "per_seed": per_seed,
        "pooled": pooled,
        "figure_manifest": manifest,
    }

    out_path = OUT_DIR / "navigation_metrics.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"wrote {out_path}")
    for m in manifest:
        print(f"wrote {FIG_DIR / Path(m['file']).name}")

    # Compact stdout table.
    hdr = (f"{'seed':<7}{'stop%':>7}{'trunc%':>7}{'nsel':>6}{'nvis':>6}"
           f"{'IR':>7}{'rev/ep':>7}{'len':>6}{'cov':>7}{'P@K':>6}{'R@K':>6}"
           f"{'invS/k':>7}{'premS':>6}")
    print(hdr)
    for name, agg in [*( (f"seed{s}", per_seed[f"seed{s}"]) for s in SEEDS),
                      ("pooled", pooled)]:
        print(f"{name:<7}{agg['stop_rate']*100:>6.1f}%"
              f"{agg['truncation_rate']*100:>6.1f}%"
              f"{agg['selected']['mean']:>6.2f}"
              f"{agg['unique_visited']['mean']:>6.1f}"
              f"{agg['inspection_ratio']['mean']:>7.3f}"
              f"{agg['revisits']['mean']:>7.2f}"
              f"{agg['episode_length']['mean']:>6.1f}"
              f"{agg['lesion_coverage']['mean']:>7.3f}"
              f"{agg['precision_at_k']['mean']:>6.3f}"
              f"{agg['recall_at_k']['mean']:>6.3f}"
              f"{agg['invalid_stop_rate']['mean']*1000:>7.2f}"
              f"{agg['premature_stop_count']:>6}")


if __name__ == "__main__":
    sys.exit(main())
