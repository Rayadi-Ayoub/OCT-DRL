"""Offscreen UI tests for the Agent Lab and Results pages.

Runs with QT_QPA_PLATFORM=offscreen against a fake AppServices stub with
tiny synthetic data. Covers a normal episode AND a zero-select episode.
Also renders both pages (1440x900, synthetic data) to %TEMP%/page_agent.png
and %TEMP%/page_results.png.
"""

from __future__ import annotations

import os
import sys
import tempfile
import time
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


import numpy as np
import pytest
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QFileDialog, QLabel, QVBoxLayout, QWidget,
)

from app.core.schemas import (
    ACTION_NAMES, DatasetInfo, EpisodeResult, MetricsBlock, ModelCard,
    Prediction, ProvenanceInfo, TrajectoryStep, VolumeInfo,
)
from app.ui.controllers import AppController
from app.ui.pages.agent import AgentPage
from app.ui.pages.results import ResultsPage

AGENT_PNG = os.path.join(tempfile.gettempdir(), "page_agent.png")
RESULTS_PNG = os.path.join(tempfile.gettempdir(), "page_results.png")

N_SLICES = 49


# ------------------------------------------------------------ synthetic data
# Contract fields the parallel core rewrite will add natively to
# ModelCard / EpisodeResult / Prediction (system, state_dim, action_names,
# component_keys, description, forced_at_truncation). Until core grows
# them, the fakes stub them onto the frozen dataclass instances.
_V21_ACTIONS = ("-1/16", "+1/16", "-1/64", "+1/64", "-1", "+1",
                "SELECT", "STOP")


def _provenance() -> ProvenanceInfo:
    return ProvenanceInfo(
        app_version="0.1.0",
        protocol_commit="0bbc550",
        implementation_commit="f39fe1d",
        results_commit="68d100c",
        classifier_path="checkpoints/classifier.pkl",
        classifier_md5="76b468f6c7690f2669bb39de64f77fcd",
        frozen_conclusions=(
            "Final TEST evaluation is closed (21-volume sealed split).",
            "§14A closed: adaptive acquisition NOT demonstrated.",
            "No diagnostic-superiority claim is made.",
        ),
        disclaimer="Research Prototype — Not for Clinical Diagnostic Use",
    )


def _card(mid: str, seed: int, ep: int, system: str, sha: str) -> ModelCard:
    card = ModelCard(
        model_id=mid, training_seed=seed, checkpoint_episode=ep,
        checkpoint_path=f"checkpoints/{mid}.pt",
        checkpoint_size=5_376_401,
        checkpoint_sha256=sha, config={},
    )
    object.__setattr__(card, "system", system)
    object.__setattr__(card, "state_dim", 1042)
    object.__setattr__(card, "action_names",
                       _V21_ACTIONS if system == "v21" else ACTION_NAMES)
    object.__setattr__(card, "component_keys", ("step_penalty", "select_bonus"))
    object.__setattr__(
        card, "description",
        "Fractional-action navigation (±1/16, ±1/64, ±1) over the 1042-d "
        "state." if system == "v21" else
        "Coarse-action navigation (±32, ±8, ±1) over the 1042-d state.")
    return card


def _models() -> list[ModelCard]:
    """Both systems: V21-S0/S1/S2 (default) and C4-S1/S2/S3 (historical)."""
    specs = (
        ("V21-S0", 0, 1000, "v21"), ("V21-S1", 1, 2000, "v21"),
        ("V21-S2", 2, 1500, "v21"),
        ("C4-S1", 1, 3000, "v2"), ("C4-S2", 2, 4500, "v2"),
        ("C4-S3", 3, 4000, "v2"),
    )
    return [
        _card(mid, seed, ep, system, f"7dd9c569{i:056x}")
        for i, (mid, seed, ep, system) in enumerate(specs, start=1)
    ]


def _stub_result_contract(result: EpisodeResult, system: str,
                          forced: bool = False) -> EpisodeResult:
    object.__setattr__(result, "system", system)
    object.__setattr__(result, "action_names",
                       _V21_ACTIONS if system == "v21" else ACTION_NAMES)
    object.__setattr__(result.prediction, "forced_at_truncation", forced)
    return result


def make_step(t: int, action: int, position: int, reward: float = 0.0,
              note: str = "", selected_new: bool = False,
              revisit: bool = False) -> TrajectoryStep:
    return TrajectoryStep(
        t=t, action=action, action_name=ACTION_NAMES[action],
        position=position, reward=reward,
        components={"step_penalty": -0.01,
                    "select_bonus": 0.5 if selected_new else 0.0},
        q_values=tuple(round(0.1 * (i - 3) + 0.01 * t, 4)
                       for i in range(8)),
        revisit=revisit, selected_new=selected_new, note=note,
    )


def make_normal_result() -> EpisodeResult:
    """5-step episode: 2 selected, 1 revisit, clean STOP, wrong prediction."""
    steps = (
        make_step(0, 4, 25, reward=-0.01),                    # +1
        make_step(1, 6, 25, reward=0.49, selected_new=True),  # SELECT
        make_step(2, 2, 24, reward=-0.03, revisit=True),      # -1
        make_step(3, 6, 24, reward=0.49, selected_new=True),  # SELECT
        make_step(4, 7, 24, reward=0.0),                      # STOP
    )
    result = EpisodeResult(
        model=_models()[3],
        volume=VolumeInfo("AMD0803", "builtin", "AMD", 0, N_SLICES,
                          True, 0.9, 12, "train"),
        dataset_id="builtin",
        start_pos=24,
        steps=steps,
        visited_indices=(24, 25),
        selected_indices=(25, 24),
        metrics=MetricsBlock(
            n_slices=N_SLICES, start_pos=24, n_steps=5, n_unique_visited=2,
            inspection_ratio=2 / N_SLICES, n_selected=2,
            selection_ratio=2 / N_SLICES, n_revisits=1, revisit_fraction=0.2,
            truncated=False, invalid_stop=False, termination="stop",
            stop_pos=24),
        prediction=Prediction(
            probs=(0.42, 0.58), predicted_label=1, predicted_name="DME",
            true_label=0, true_name="AMD", correct=False),
        provenance=_provenance(),
    )
    return _stub_result_contract(result, "v2")


def make_zero_select_result() -> EpisodeResult:
    """Truncated episode: no SELECT, an invalid STOP, no diagnosis."""
    steps = (
        make_step(0, 4, 25, reward=-0.01),
        make_step(1, 7, 25, reward=-0.10, note="invalid_stop_empty_selection"),
        make_step(2, 2, 24, reward=-0.03, revisit=True),
        make_step(3, 5, 30, reward=-0.01),
    )
    result = EpisodeResult(
        model=_models()[4],
        volume=VolumeInfo("AMD0803", "builtin", "AMD", 0, N_SLICES,
                          True, 0.9, 12, "train"),
        dataset_id="builtin",
        start_pos=24,
        steps=steps,
        visited_indices=(24, 25, 30),
        selected_indices=(),
        metrics=MetricsBlock(
            n_slices=N_SLICES, start_pos=24, n_steps=4, n_unique_visited=3,
            inspection_ratio=3 / N_SLICES, n_selected=0, selection_ratio=0.0,
            n_revisits=1, revisit_fraction=0.25, truncated=True,
            invalid_stop=True, termination="truncated", stop_pos=None),
        prediction=Prediction(
            probs=None, predicted_label=None, predicted_name=None,
            true_label=0, true_name="AMD", correct=None),
        provenance=_provenance(),
    )
    return _stub_result_contract(result, "v2")


def make_forced_truncation_result() -> EpisodeResult:
    """Truncated episode whose diagnosis was forced at the step limit."""
    result = make_normal_result()
    object.__setattr__(result.metrics, "truncated", True)
    object.__setattr__(result.metrics, "termination", "truncated")
    object.__setattr__(result.metrics, "stop_pos", None)
    object.__setattr__(result.prediction, "forced_at_truncation", True)
    return result


class FakeServices:
    """Minimal in-memory AppServices stub for the page tests."""

    def __init__(self) -> None:
        self.dataset = DatasetInfo(
            dataset_id="builtin", name="Builtin Research Cohort", root="data",
            n_volumes=1, has_labels=True, has_masks=True, is_builtin=True,
            origin="train+val")
        self.volume = VolumeInfo("AMD0803", "builtin", "AMD", 0, N_SLICES,
                                 True, 0.9, 12, "train")
        self.export_calls: list = []

    def list_datasets(self):
        return [self.dataset]

    def get_dataset(self, dataset_id):
        return self.dataset

    def list_volumes(self, dataset_id):
        return [self.volume]

    def get_volume(self, dataset_id, volume_id):
        return self.volume

    def get_bscan(self, dataset_id, volume_id, index):
        img = np.zeros((32, 32), dtype=np.uint8)
        img[:, :] = int(index) % 256
        img[8:24, 8:24] = 200
        return img

    def get_mask(self, dataset_id, volume_id, index):
        mask = np.zeros((16, 16), dtype=np.uint8)
        mask[4:12, 4:12] = 1
        return mask

    def get_burden_profile(self, dataset_id, volume_id):
        rng = np.random.default_rng(0)
        return rng.random(N_SLICES).astype(np.float32)

    def get_embedding(self, dataset_id, volume_id):
        return np.zeros((N_SLICES, 512), dtype=np.float32)

    def get_stages(self, dataset_id, volume_id):
        return []

    def list_models(self):
        return _models()

    def get_provenance(self):
        return _provenance()

    def run_episode(self, dataset_id, volume_id, model_id, start_pos=None,
                    on_step=None):
        raise AssertionError("tests drive episode signals directly")

    def export_episode(self, result, out_dir):
        self.export_calls.append(Path(out_dir))
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        paths = []
        for name in ("episode.json", "trajectory.csv", "summary.txt"):
            p = out / name
            p.write_text("synthetic", encoding="utf-8")
            paths.append(p)
        return paths


# ------------------------------------------------------------------ fixtures
@pytest.fixture(scope="session")
def qapp():
    from app.ui.app import create_app
    yield create_app([])


@pytest.fixture()
def controller():
    ctl = AppController(FakeServices())
    ctl.set_dataset("builtin")
    yield ctl
    ctl.shutdown()


def _wait_idle(qapp, page, timeout_s: float = 5.0) -> None:
    """Drain the page's background workers (B-scan/evidence fetches)."""
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        qapp.processEvents()
        busy = False
        for attr in ("_bscan_worker", "_evidence_worker", "_export_worker"):
            worker = getattr(page, attr, None)
            if worker is not None and worker.isRunning():
                worker.wait(500)
                busy = True
        if not busy:
            qapp.processEvents()
            return


# --------------------------------------------------------------- AgentPage
@pytest.fixture()
def agent_page(qapp, controller):
    controller.set_volume("builtin", "AMD0803")
    page = AgentPage()
    page.set_controller(controller)
    yield page
    page.close()
    page.deleteLater()


def test_agent_empty_state_without_volume(qapp, controller):
    page = AgentPage()
    page.set_controller(controller)  # controller has dataset, no volume yet
    assert page._stack.currentWidget() is page._empty_state
    page.deleteLater()


def test_agent_model_selector_grouped_by_system(agent_page):
    combo = agent_page.model_combo
    # 2 disabled group headers + 3 V21 seeds + 3 V2 seeds
    assert combo.count() == 8
    assert not combo.model().item(0).isEnabled()
    assert "V2.1 Final (M1)" in combo.itemText(0)
    assert not combo.model().item(4).isEnabled()
    assert "V2 Frozen (historical)" in combo.itemText(4)
    ids = [combo.itemData(i) for i in range(combo.count())
           if combo.itemData(i)]
    assert ids == ["V21-S0", "V21-S1", "V21-S2", "C4-S1", "C4-S2", "C4-S3"]
    # default selection: the first V2.1 seed (never a group header)
    assert combo.currentData() == "V21-S0"
    labels = [lbl.text() for lbl in agent_page.findChildren(QLabel)]
    assert any("equal status" in t for t in labels)
    assert not any("best" in t.lower() for t in labels)
    # honest metric captions under each system
    assert "0.920" in agent_page.system_caption.text()
    assert "not yet measured" in agent_page.system_caption.text()
    # per-model identity: seed / episode / short sha256
    detail = agent_page.model_detail.text()
    assert "seed 0" in detail and "ep1000" in detail
    assert "sha256" in detail and "7dd9c569" in detail
    # Q-value bar labels follow the selected card's action_names
    assert agent_page.qbars.labels() == _V21_ACTIONS
    # switching to a V2 card switches caption, detail and labels
    combo.setCurrentIndex(combo.findData("C4-S1"))
    assert "0.825" in agent_page.system_caption.text()
    assert "historical reference" in agent_page.system_caption.text()
    assert "seed 1" in agent_page.model_detail.text()
    assert agent_page.qbars.labels() == tuple(ACTION_NAMES)


def test_agent_disclaimer_visible(agent_page):
    labels = [lbl.text() for lbl in agent_page.findChildren(QLabel)]
    assert "Research Prototype — Not for Clinical Diagnostic Use" in labels


def test_agent_run_flow_live_updates(qapp, controller, agent_page,
                                     monkeypatch):
    started: list = []

    def fake_start(dataset_id, volume_id, model_id, start_pos=None):
        started.append((dataset_id, volume_id, model_id, start_pos))
        return None

    monkeypatch.setattr(controller, "start_episode", fake_start)
    agent_page.start_spin.setValue(25)  # 1-based UI → 0-based start_pos 24
    agent_page.run_button.click()
    assert started == [("builtin", "AMD0803", "V21-S0", 24)]
    assert not agent_page.run_button.isEnabled()
    assert agent_page.stop_button.isEnabled()

    steps = make_normal_result().steps
    for step in steps:
        controller.episode_step.emit(step)
    qapp.processEvents()

    assert agent_page.status_step.text() == str(steps[-1].t)
    assert agent_page.status_action.text() == "STOP"
    # user-visible position is 1-based
    assert agent_page.status_pos.text() == str(steps[-1].position + 1)
    assert agent_page.status_reward.text() == f"{steps[-1].reward:+.3f}"
    # plain-language live summary
    assert "inspected 2 of 49 scans" in agent_page.summary_label.text()
    assert "selected 2" in agent_page.summary_label.text()
    # decision log: one row per step; SELECT rows highlighted; pos 1-based
    assert agent_page.log.rowCount() == len(steps)
    assert agent_page.log.item(1, 2).text() == "26"  # position 25 → B-scan 26
    select_row = agent_page.log.item(1, 0).background()
    assert select_row.style() != Qt.NoBrush

    result = make_normal_result()
    controller.episode_done.emit(result)
    qapp.processEvents()
    assert controller.last_episode is result
    assert agent_page._result is result
    assert agent_page.run_button.isEnabled()
    assert not agent_page.stop_button.isEnabled()
    assert agent_page.state_badge.text() == "Done"
    assert "stop" in agent_page.status_term.text()
    # final plain-language summary (STOP termination)
    assert agent_page.summary_label.text() == (
        "The agent inspected 2 of 49 scans and selected 2 before deciding "
        "to stop.")
    # action labels follow the result's action_names (V2 card ran here)
    assert agent_page.qbars.labels() == tuple(ACTION_NAMES)
    _wait_idle(qapp, agent_page)


def test_agent_stop_cancels_episode(qapp, controller, agent_page,
                                    monkeypatch):
    monkeypatch.setattr(controller, "start_episode",
                        lambda *a, **k: None)
    cancelled: list = []
    monkeypatch.setattr(controller, "cancel_episode",
                        lambda: cancelled.append(True))
    agent_page.start_run()
    assert agent_page._running
    agent_page.stop_button.click()
    assert cancelled == [True]
    controller.episode_cancelled.emit()
    qapp.processEvents()
    assert not agent_page._running
    assert agent_page.run_button.isEnabled()
    assert agent_page.state_badge.text() == "Cancelled"
    assert agent_page._stack.currentWidget() is agent_page._content


def test_agent_error_state(qapp, agent_page, controller):
    agent_page._on_episode_error("checkpoint hash mismatch")
    qapp.processEvents()
    assert agent_page._stack.currentWidget() is agent_page._error_state
    assert "hash mismatch" in agent_page._error_state.message()
    assert agent_page.state_badge.text() == "Error"


def test_agent_playback_seek_updates_caption(qapp, controller, agent_page,
                                             monkeypatch):
    monkeypatch.setattr(controller, "start_episode",
                        lambda *a, **k: None)
    agent_page.start_run()
    result = make_normal_result()
    for step in result.steps:
        controller.episode_step.emit(step)
    controller.episode_done.emit(result)
    qapp.processEvents()

    agent_page.seek(1)  # SELECT at position 25 (0-based)
    qapp.processEvents()
    assert agent_page.step_slider.value() == 1
    assert agent_page.status_action.text() == "SELECT"
    # The caption is painted only when the B-scan actually arrives
    # (never ahead of the image), and positions are 1-based.
    _wait_idle(qapp, agent_page)
    assert "B-scan 26 / 49" in agent_page.canvas._caption
    assert "t=1" in agent_page.canvas._caption
    agent_page.step_prev()
    assert agent_page.step_slider.value() == 0
    agent_page.step_next()
    agent_page.step_next()
    assert agent_page.step_slider.value() == 2
    _wait_idle(qapp, agent_page)


def test_agent_bscan_fetch_error_shows_canvas_error(qapp, controller,
                                                    agent_page, monkeypatch,
                                                    caplog):
    """A failed B-scan fetch must surface on the canvas, never be
    swallowed silently."""
    monkeypatch.setattr(controller, "start_episode",
                        lambda *a, **k: None)
    agent_page.start_run()
    result = make_normal_result()
    for step in result.steps:
        controller.episode_step.emit(step)
    controller.episode_done.emit(result)
    qapp.processEvents()
    _wait_idle(qapp, agent_page)

    def failing_bscan(dataset_id, volume_id, index):
        raise RuntimeError("simulated decode failure")

    monkeypatch.setattr(controller.services, "get_bscan", failing_bscan)
    with caplog.at_level("ERROR", logger="app.ui.pages.agent"):
        agent_page.seek(2)
        _wait_idle(qapp, agent_page)
    assert agent_page.canvas._qimg is None
    assert "could not be loaded" in agent_page.canvas._error
    assert "simulated decode failure" in caplog.text


def test_agent_zero_select_episode_flow(qapp, controller, agent_page,
                                        monkeypatch):
    monkeypatch.setattr(controller, "start_episode",
                        lambda *a, **k: None)
    agent_page.start_run()
    result = make_zero_select_result()
    for step in result.steps:
        controller.episode_step.emit(step)
    controller.episode_done.emit(result)
    qapp.processEvents()
    assert agent_page.log.rowCount() == 4
    # invalid STOP row rendered with danger foreground
    invalid_item = agent_page.log.item(1, 0)
    assert invalid_item.foreground().color().isValid()
    assert "invalid STOP" in agent_page.status_term.text()
    # truncated, not forced: plain summary says so without diagnosis wording
    assert "step limit" in agent_page.summary_label.text()
    assert "0 scans" in agent_page.summary_label.text()
    _wait_idle(qapp, agent_page)


def test_agent_forced_truncation_summary(qapp, controller, agent_page,
                                         monkeypatch):
    """forced_at_truncation=True must spell out the forced diagnosis."""
    monkeypatch.setattr(controller, "start_episode",
                        lambda *a, **k: None)
    agent_page.start_run()
    result = make_forced_truncation_result()
    for step in result.steps:
        controller.episode_step.emit(step)
    controller.episode_done.emit(result)
    qapp.processEvents()
    text = agent_page.summary_label.text()
    assert "step limit" in text
    assert "diagnosis was computed from the 2 selected scans" in text
    _wait_idle(qapp, agent_page)


def test_agent_decision_log_capped(qapp, controller, agent_page, monkeypatch):
    """The log renders at most _LOG_MAX_ROWS rows; the trajectory itself
    is kept whole (timeline/playback unaffected)."""
    from app.ui.pages.agent import _LOG_MAX_ROWS
    monkeypatch.setattr(controller, "start_episode",
                        lambda *a, **k: None)
    agent_page.start_run()
    for t in range(_LOG_MAX_ROWS + 5):
        controller.episode_step.emit(
            make_step(t, 3, min(24 + t, 48), note="boundary" if t == 3
                      else ""))
    qapp.processEvents()
    assert agent_page.log.rowCount() == _LOG_MAX_ROWS
    assert not agent_page.log_cap_note.isHidden()
    # newest rows are kept
    last = agent_page.log.rowCount() - 1
    assert agent_page.log.item(last, 0).text() == str(_LOG_MAX_ROWS + 4)
    assert len(agent_page._steps) == _LOG_MAX_ROWS + 5
    _wait_idle(qapp, agent_page)


# ------------------------------------------------------------- ResultsPage
@pytest.fixture()
def results_page(qapp, controller):
    page = ResultsPage()
    page.set_controller(controller)
    yield page
    page.close()
    page.deleteLater()


def test_results_empty_state(results_page):
    assert results_page._stack.currentWidget() is results_page._empty_state


def test_results_metrics_exact_text(qapp, controller, results_page):
    controller.last_episode = make_normal_result()
    results_page.refresh()
    cards = results_page.metric_cards
    assert cards["Inspection ratio"]._value.text() == "0.041"
    assert cards["Selection ratio"]._value.text() == "0.041"
    unique_text = cards["Unique visited"]._value.text()
    assert unique_text.startswith("2") and "/ 49" in unique_text
    selected_text = cards["Selected"]._value.text()
    assert selected_text.startswith("2") and "/ 49" in selected_text
    assert cards["Steps"]._value.text() == "5"
    assert cards["Revisits"]._value.text() == "1"
    assert cards["Termination"]._value.text() == "STOP"
    assert cards["Invalid STOP"]._value.text() == "No"
    # user-visible positions are 1-based (start/stop were 24 internally)
    assert "25" in cards["Start position"]._value.text()
    assert "25" in cards["Stop position"]._value.text()


def test_results_plain_language_summary(qapp, controller, results_page):
    controller.last_episode = make_normal_result()
    results_page.refresh()
    assert results_page.summary_label.text() == (
        "The agent inspected 2 of 49 scans and selected 2 before deciding "
        "to stop.")


def test_results_forced_truncation_summary(qapp, controller, results_page):
    controller.last_episode = make_forced_truncation_result()
    results_page.refresh()
    text = results_page.summary_label.text()
    assert "step limit" in text
    assert "diagnosis was computed from the 2 selected scans" in text
    assert results_page.metric_cards["Termination"]._value.text() == \
        "Truncated"


def test_results_disclaimer_visible(qapp, controller, results_page):
    controller.last_episode = make_normal_result()
    results_page.refresh()
    labels = [lbl.text() for lbl in results_page.findChildren(QLabel)]
    assert "Research Prototype — Not for Clinical Diagnostic Use" in labels


def test_results_prediction_bars_and_incorrect_chip(qapp, controller,
                                                    results_page):
    controller.last_episode = make_normal_result()
    results_page.refresh()
    assert results_page.prob_labels["AMD"].text() == "42.0%"
    assert results_page.prob_labels["DME"].text() == "58.0%"
    assert results_page.prob_bars["DME"].value() == 58
    assert results_page.pred_chip.text() == "DME"
    assert results_page.compare_chip.text() == "Incorrect"
    assert results_page.compare_chip.kind() == "danger"
    assert not results_page.no_diagnosis_label.isVisibleTo(
        results_page._content)


def test_results_prediction_correct_chip(qapp, controller, results_page):
    result = make_normal_result()
    correct = EpisodeResult(
        model=result.model, volume=VolumeInfo(
            "DME0901", "builtin", "DME", 1, N_SLICES, True, 0.7, 8, "val"),
        dataset_id=result.dataset_id, start_pos=result.start_pos,
        steps=result.steps, visited_indices=result.visited_indices,
        selected_indices=result.selected_indices, metrics=result.metrics,
        prediction=Prediction(
            probs=(0.31, 0.69), predicted_label=1, predicted_name="DME",
            true_label=1, true_name="DME", correct=True),
        provenance=result.provenance)
    controller.last_episode = correct
    results_page.refresh()
    assert results_page.compare_chip.text() == "Correct"
    assert results_page.compare_chip.kind() == "ok"


def test_results_zero_select_no_diagnosis(qapp, controller, results_page):
    controller.last_episode = make_zero_select_result()
    results_page.refresh()
    assert results_page.no_diagnosis_label.isVisibleTo(results_page._content)
    assert results_page.no_diagnosis_label.text() == \
        "No diagnosis — no B-scan selected"
    assert not results_page._bars_widget.isVisibleTo(results_page._content)
    assert results_page.compare_chip.text() == "No prediction"
    assert results_page.compare_chip.kind() == "neutral"
    assert results_page.gallery_empty.isVisibleTo(results_page._content)
    assert results_page._thumbs == []
    assert results_page.metric_cards["Termination"]._value.text() == \
        "Truncated"
    assert results_page.metric_cards["Invalid STOP"]._value.text() == "Yes"


def test_results_selected_evidence_gallery(qapp, controller, results_page):
    controller.last_episode = make_normal_result()
    results_page.refresh()
    _wait_idle(qapp, results_page)
    assert [t.index for t in results_page._thumbs] == [25, 24]
    assert results_page.mask_toggle.isEnabled()
    results_page.mask_toggle.setChecked(True)
    _wait_idle(qapp, results_page)


def test_results_mask_toggle_reuses_cached_images(qapp, controller,
                                                  results_page, monkeypatch):
    """Toggling the mask overlay must not re-fetch B-scan imagery — the
    gallery cache (keyed per volume) is reused; only masks are fetched."""
    controller.last_episode = make_normal_result()
    results_page.refresh()
    _wait_idle(qapp, results_page)
    services = controller.services
    bscan_calls, mask_calls = [], []
    orig_bscan, orig_mask = services.get_bscan, services.get_mask
    monkeypatch.setattr(
        services, "get_bscan",
        lambda *a: (bscan_calls.append(a), orig_bscan(*a))[1])
    monkeypatch.setattr(
        services, "get_mask",
        lambda *a: (mask_calls.append(a), orig_mask(*a))[1])
    results_page.mask_toggle.setChecked(True)
    _wait_idle(qapp, results_page)
    assert bscan_calls == []          # images came from the cache
    assert len(mask_calls) == 2       # only the two masks were fetched
    results_page.mask_toggle.setChecked(False)
    _wait_idle(qapp, results_page)
    assert bscan_calls == [] and len(mask_calls) == 2  # pure re-apply


def test_results_export_uses_chosen_dir(qapp, controller, results_page,
                                        monkeypatch, tmp_path):
    result = make_normal_result()
    controller.last_episode = result
    results_page.refresh()
    monkeypatch.setattr(
        QFileDialog, "getExistingDirectory",
        staticmethod(lambda *a, **k: str(tmp_path)))
    results_page.export()
    worker = results_page._export_worker
    assert worker is not None
    assert worker.wait(5000)
    qapp.processEvents()
    services = controller.services
    assert services.export_calls == [tmp_path]
    assert "episode.json" in results_page.export_status.text()
    assert "trajectory.csv" in results_page.export_status.text()
    assert results_page.export_error.isHidden()


def test_results_export_cancel_noop(qapp, controller, results_page,
                                    monkeypatch):
    controller.last_episode = make_normal_result()
    results_page.refresh()
    monkeypatch.setattr(
        QFileDialog, "getExistingDirectory",
        staticmethod(lambda *a, **k: ""))
    results_page.export()
    assert controller.services.export_calls == []


def test_results_provenance_footer(qapp, controller, results_page):
    controller.last_episode = make_normal_result()
    results_page.refresh()
    text = results_page.provenance_label.text()
    assert "7dd9c569" in text               # model sha256 short prefix
    assert "76b468f6c769" in text          # classifier md5 short prefix
    assert "0bbc550" in text and "f39fe1d" in text and "68d100c" in text
    assert "Not for Clinical Diagnostic Use" in \
        results_page.disclaimer_label.text()


def test_results_reward_components(qapp, controller, results_page):
    controller.last_episode = make_normal_result()
    results_page.refresh()
    table = results_page.reward_table
    assert table.rowCount() == 2
    entries = {table.item(r, 0).text(): table.item(r, 1).text()
               for r in range(table.rowCount())}
    assert entries["step_penalty"] == "-0.0500"
    assert entries["select_bonus"] == "+1.0000"
    labels = [lbl.text() for lbl in results_page.findChildren(QLabel)]
    assert any("not used at inference" in t for t in labels)


# ---------------------------------------------------------- PNG screenshots
def _render_png(qapp, page, path: str) -> None:
    # Wrap in a "root" container so the dark theme background applies,
    # mirroring how MainWindow hosts pages.
    host = QWidget()
    host.setObjectName("root")
    lay = QVBoxLayout(host)
    lay.setContentsMargins(20, 20, 20, 20)
    lay.addWidget(page)
    host.resize(1440, 900)
    host.show()
    _wait_idle(qapp, page)
    qapp.processEvents()
    pix = host.grab()
    assert not pix.isNull()
    assert pix.save(path, "PNG")
    assert os.path.getsize(path) > 0
    host.close()
    host.deleteLater()


def test_render_page_pngs(qapp, controller, monkeypatch):
    """Render both pages (1440x900, synthetic data) to %TEMP%."""
    from app.ui.theme import qss
    qapp.setStyleSheet(qss())

    controller.set_volume("builtin", "AMD0803")
    monkeypatch.setattr(controller, "start_episode",
                        lambda *a, **k: None)

    agent = AgentPage()
    agent.set_controller(controller)
    agent.start_run()
    result = make_normal_result()
    for step in result.steps:
        controller.episode_step.emit(step)
    controller.episode_done.emit(result)
    qapp.processEvents()
    agent.seek(1)
    _render_png(qapp, agent, AGENT_PNG)
    agent.close()
    agent.deleteLater()

    results = ResultsPage()
    results.set_controller(controller)  # controller.last_episode set above
    _render_png(qapp, results, RESULTS_PNG)
    results.close()
    results.deleteLater()
