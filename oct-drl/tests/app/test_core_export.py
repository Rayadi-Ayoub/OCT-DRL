"""Tests for app/core/export.py."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

from app.core import export as export_mod
from app.core import models as models_mod
from app.core.backend import AppServicesImpl
from app.core.schemas import (
    AppError, EpisodeResult, MetricsBlock, Prediction, TrajectoryStep,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


def _sample_result() -> EpisodeResult:
    services = AppServicesImpl(REPO_ROOT)
    card = models_mod.get_model_spec("C4-S1")
    volume = services.get_volume("builtin", "AMD0803")
    steps = (
        TrajectoryStep(t=1, action=3, action_name="+1", position=257,
                       reward=-0.02,
                       components={"r_step": -0.02, "r_clinical": 0.0},
                       q_values=tuple(float(i) for i in range(8)),
                       revisit=False, selected_new=False),
        TrajectoryStep(t=2, action=6, action_name="SELECT", position=257,
                       reward=0.5,
                       components={"r_clinical": 0.5, "r_step": -0.02},
                       q_values=tuple(float(8 - i) for i in range(8)),
                       revisit=False, selected_new=True),
        TrajectoryStep(t=3, action=7, action_name="STOP", position=257,
                       reward=1.0, components={"r_terminal": 1.0},
                       q_values=tuple(0.0 for _ in range(8)),
                       revisit=False, selected_new=False),
    )
    metrics = MetricsBlock(
        n_slices=512, start_pos=256, n_steps=3, n_unique_visited=2,
        inspection_ratio=2 / 512, n_selected=1, selection_ratio=1 / 512,
        n_revisits=0, revisit_fraction=0.0, truncated=False,
        invalid_stop=False, termination="stop", stop_pos=257)
    prediction = Prediction(probs=(0.9, 0.1), predicted_label=0,
                            predicted_name="AMD", true_label=0,
                            true_name="AMD", correct=True)
    return EpisodeResult(
        model=card, volume=volume, dataset_id="builtin", start_pos=256,
        steps=steps, visited_indices=(256, 257), selected_indices=(257,),
        metrics=metrics, prediction=prediction,
        provenance=models_mod.get_provenance())


def test_export_writes_three_files_and_json_roundtrips(tmp_path):
    result = _sample_result()
    services = AppServicesImpl(REPO_ROOT)
    written = services.export_episode(result, tmp_path / "out" / "ep1")
    assert [p.name for p in written] == \
        ["episode.json", "trajectory.csv", "summary.txt"]
    for p in written:
        assert p.is_file()

    payload = json.loads((tmp_path / "out" / "ep1" / "episode.json")
                         .read_text(encoding="utf-8"))
    assert payload == json.loads(json.dumps(result.to_dict()))
    assert payload["model"]["model_id"] == "C4-S1"
    assert payload["metrics"]["termination"] == "stop"

    with open(tmp_path / "out" / "ep1" / "trajectory.csv",
              encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == len(result.steps)
    assert rows[0]["action_name"] == "+1"
    assert rows[1]["selected_new"] == "True"
    assert "q0" in rows[0] and "r_terminal" in rows[0]

    summary = (tmp_path / "out" / "ep1" / "summary.txt") \
        .read_text(encoding="utf-8")
    assert "InspectionRatio" in summary
    assert "P(AMD) = 0.9000" in summary
    assert "0bbc550" in summary and "68d100c" in summary
    assert "Research Prototype — Not for Clinical Diagnostic Use" in summary
    assert "adaptive acquisition not demonstrated" in summary


def test_export_refuses_results_tree(tmp_path):
    result = _sample_result()
    with pytest.raises(AppError):
        export_mod.export_episode(result, REPO_ROOT / "results")
    with pytest.raises(AppError):
        export_mod.export_episode(result,
                                  REPO_ROOT / "results" / "app" / "ep1")
    # a user-chosen directory elsewhere is fine
    written = export_mod.export_episode(result, tmp_path)
    assert len(written) == 3


def test_export_zero_select_summary(tmp_path):
    result = _sample_result()
    zero = EpisodeResult(
        model=result.model, volume=result.volume, dataset_id="builtin",
        start_pos=256, steps=result.steps, visited_indices=(256,),
        selected_indices=(),
        metrics=MetricsBlock(
            n_slices=512, start_pos=256, n_steps=3, n_unique_visited=1,
            inspection_ratio=1 / 512, n_selected=0, selection_ratio=0.0,
            n_revisits=0, revisit_fraction=0.0, truncated=True,
            invalid_stop=True, termination="truncated", stop_pos=None),
        prediction=Prediction(probs=None, predicted_label=None,
                              predicted_name=None, true_label=0,
                              true_name="AMD", correct=None),
        provenance=result.provenance)
    written = export_mod.export_episode(zero, tmp_path / "zero")
    summary = written[2].read_text(encoding="utf-8")
    assert "No prediction: zero selected evidence" in summary
    payload = json.loads(written[0].read_text(encoding="utf-8"))
    assert payload["prediction"]["probs"] is None
