"""Episode export for OCT-DRL Studio.

Writes a user-facing bundle (episode JSON + trajectory CSV + human-readable
summary text) into a user-chosen directory. The frozen scientific trees
(``src/``, ``reports/``, ``results/``, ``runs/``, ``checkpoints/``,
``data/`` of this repo, and the whole frozen v21_finalization tree) are
off-limits: any output path inside them is refused.

The reward-component columns follow the exporting result's system: V2 uses
the frozen ``COMPONENT_KEYS`` (imported, never copied); V2.1 adds
``r_evidence``/``r_trunc`` (display copy in ``app/core/models.py`` — the
scientific constant lives in the v21 tree, unimportable here).
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

from src.env.oct_navigation_env import COMPONENT_KEYS

from . import models as _models
from . import v21_client as _v21
from .schemas import AppError, EpisodeResult

_COMPONENT_KEYS = COMPONENT_KEYS  # imported, never copied (no drift)

_FROZEN_TREES = ("src", "reports", "results", "runs", "checkpoints", "data")


def _component_keys(result: EpisodeResult) -> tuple:
    """Reward-component keys of the exporting result's system."""
    if result.model.component_keys:
        return tuple(result.model.component_keys)
    if result.system == "v21":
        return _models.V21_COMPONENT_KEYS
    return _COMPONENT_KEYS


def _check_out_dir(out_dir: str | Path) -> Path:
    """Resolve the output directory; refuse anything inside a frozen tree."""
    root = Path(__file__).resolve().parents[2]
    p = Path(out_dir).resolve()
    for name in _FROZEN_TREES:
        tree = (root / name).resolve()
        if p == tree or tree in p.parents:
            raise AppError(
                f"refusing to export into the frozen scientific tree "
                f"{name}/: {p}")
    v21_root = _v21.resolve_v21_root().resolve()
    if p == v21_root or v21_root in p.parents:
        raise AppError(
            f"refusing to export into the frozen v21_finalization tree: "
            f"{p}")
    return p


def export_episode(result: EpisodeResult, out_dir: str | Path) -> list[Path]:
    """Write episode.json + trajectory.csv + summary.txt into ``out_dir``.

    The directory (including parents) is created if needed. Returns the
    written paths. Never writes into the scientific results/ tree.
    """
    out = _check_out_dir(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    json_path = out / "episode.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(result.to_dict(), f, indent=2)

    csv_path = out / "trajectory.csv"
    component_keys = _component_keys(result)
    fieldnames = (
        ["t", "action", "action_name", "position", "reward"]
        + list(component_keys)
        + [f"q{i}" for i in range(8)]
        + ["revisit", "selected_new", "note"]
    )
    with open(csv_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for s in result.steps:
            row = {
                "t": s.t,
                "action": s.action,
                "action_name": s.action_name,
                "position": s.position,
                "reward": s.reward,
                "revisit": s.revisit,
                "selected_new": s.selected_new,
                "note": s.note,
            }
            for k in component_keys:
                row[k] = s.components.get(k, 0.0)
            for i, q in enumerate(s.q_values):
                row[f"q{i}"] = q
            writer.writerow(row)

    txt_path = out / "summary.txt"
    txt_path.write_text(_summary_text(result), encoding="utf-8")

    return [json_path, csv_path, txt_path]


def _summary_text(result: EpisodeResult) -> str:
    m = result.metrics
    p = result.prediction
    prov = result.provenance
    lines = [
        "OCT-DRL Studio — episode summary",
        "=" * 40,
        "",
        f"Model:        {result.model.model_id} "
        f"(training seed {result.model.training_seed}, "
        f"checkpoint episode {result.model.checkpoint_episode})",
        f"System:       {result.system}",
        f"Dataset:      {result.dataset_id}",
        f"Volume:       {result.volume.volume_id} "
        f"({result.volume.disease or 'unlabeled'}, "
        f"split {result.volume.split})",
        "",
        "Navigation",
        "----------",
        f"Slices in volume (N):   {m.n_slices}",
        f"Start position:         {m.start_pos}",
        f"Steps:                  {m.n_steps}",
        f"Unique visited:         {m.n_unique_visited} "
        f"(InspectionRatio {m.inspection_ratio:.4f})",
        f"Selected (evidence):    {m.n_selected} "
        f"(SelectionRatio {m.selection_ratio:.4f})",
        f"Revisits:               {m.n_revisits} "
        f"(fraction {m.revisit_fraction:.4f})",
        f"Termination:            {m.termination}"
        + (f" at position {m.stop_pos}" if m.stop_pos is not None else ""),
        f"Invalid STOP occurred:  {m.invalid_stop}",
        "",
        "Prediction (evaluation context; from SELECTED evidence only)",
        "-----------------------------------------------------------",
    ]
    if p.probs is None:
        lines.append("No prediction: zero selected evidence "
                     "(zero-select invariant — no diagnosis fabricated).")
    else:
        lines += [
            f"P(AMD) = {p.probs[0]:.4f}   P(DME) = {p.probs[1]:.4f}",
            f"Predicted: {p.predicted_name}",
        ]
        if p.forced_at_truncation:
            lines.append("NOTE: forced classification at the time limit "
                         "(episode truncated without a valid STOP).")
        if p.true_name is not None:
            lines.append(f"True label: {p.true_name} "
                         f"(correct: {p.correct})")
    lines += [
        "",
        "Provenance",
        "----------",
        f"App version:            {prov.app_version}",
        f"Protocol commit:        {prov.protocol_commit}",
        f"Implementation commit:  {prov.implementation_commit}",
        f"Results commit:         {prov.results_commit}",
        f"Classifier:             {prov.classifier_path} "
        f"(MD5 {prov.classifier_md5})",
        f"Checkpoint SHA-256:     {result.model.checkpoint_sha256}",
    ]
    if result.system == "v21":
        lines.append(f"V2.1 provenance:        {_models.V21_PROVENANCE}")
    lines += [
        "",
        "Frozen scientific status:",
    ]
    lines += [f"- {c}" for c in prov.frozen_conclusions]
    lines += ["", prov.disclaimer, ""]
    return "\n".join(lines)
