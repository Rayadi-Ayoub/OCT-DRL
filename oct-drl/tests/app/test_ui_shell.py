"""Offscreen UI-shell tests for OCT-DRL Studio.

Runs with QT_QPA_PLATFORM=offscreen against a fake AppServices stub with
tiny synthetic data. No scientific artifacts are touched.
"""

from __future__ import annotations

import os
import sys

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from PySide6.QtWidgets import QLabel, QToolButton

from app.core.schemas import (
    DatasetInfo, EpisodeResult, MetricsBlock, ModelCard, Prediction,
    ProvenanceInfo, TrajectoryStep, VolumeInfo,
)

DISCLAIMER = "Research Prototype — Not for Clinical Diagnostic Use"


# ----------------------------------------------------------------- fake core
def _fake_provenance() -> ProvenanceInfo:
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
        disclaimer=DISCLAIMER,
    )


def _fake_models() -> list[ModelCard]:
    """Both systems per the core/UI contract. The new fields (system,
    state_dim, action_names, component_keys, description) are stubbed onto
    the frozen dataclass until core grows them natively."""
    v21_actions = ("-1/16", "+1/16", "-1/64", "+1/64", "-1", "+1",
                   "SELECT", "STOP")
    specs = (
        ("V21-S0", 0, 1000, "v21", v21_actions),
        ("V21-S1", 1, 2000, "v21", v21_actions),
        ("V21-S2", 2, 1500, "v21", v21_actions),
        ("C4-S1", 1, 3000, "v2", None),
        ("C4-S2", 2, 4500, "v2", None),
        ("C4-S3", 3, 4000, "v2", None),
    )
    from app.core.schemas import ACTION_NAMES
    cards = []
    for i, (mid, seed, ep, system, actions) in enumerate(specs, start=1):
        card = ModelCard(
            model_id=mid,
            training_seed=seed,
            checkpoint_episode=ep,
            checkpoint_path=f"checkpoints/{mid}.pt",
            checkpoint_size=5_376_401,
            checkpoint_sha256=f"{i:064x}",
            config={},
        )
        object.__setattr__(card, "system", system)
        object.__setattr__(card, "state_dim", 1042)
        object.__setattr__(card, "action_names", actions or ACTION_NAMES)
        object.__setattr__(card, "component_keys", ())
        object.__setattr__(card, "description", f"{system} test card")
        cards.append(card)
    return cards


class FakeServices:
    """Minimal in-memory AppServices implementation for UI tests."""

    def __init__(self) -> None:
        self.dataset = DatasetInfo(
            dataset_id="builtin",
            name="Builtin Research Cohort",
            root="data",
            n_volumes=2,
            has_labels=True,
            has_masks=True,
            is_builtin=True,
            origin="train+val",
        )
        self.volumes = [
            VolumeInfo("AMD0803", "builtin", "AMD", 0, 49, True, 0.9, 12, "train"),
            VolumeInfo("DME0901", "builtin", "DME", 1, 49, True, 0.7, 8, "val"),
        ]

    def list_datasets(self):
        return [self.dataset]

    def get_dataset(self, dataset_id):
        return self.dataset

    def list_volumes(self, dataset_id):
        return self.volumes

    def get_volume(self, dataset_id, volume_id):
        return self.volumes[0]

    def get_bscan(self, dataset_id, volume_id, index):
        return np.zeros((4, 4), dtype=np.uint8)

    def get_mask(self, dataset_id, volume_id, index):
        return None

    def get_burden_profile(self, dataset_id, volume_id):
        return None

    def get_embedding(self, dataset_id, volume_id):
        return np.zeros((49, 512), dtype=np.float32)

    def get_stages(self, dataset_id, volume_id):
        return []

    def list_models(self):
        return _fake_models()

    def get_provenance(self):
        return _fake_provenance()

    def run_episode(self, dataset_id, volume_id, model_id, start_pos=None,
                    on_step=None):
        steps = []
        for t in range(3):
            step = TrajectoryStep(
                t=t, action=3, action_name="+1", position=24 + t,
                reward=0.0, components={}, q_values=(0.0,) * 8,
                revisit=False, selected_new=False,
            )
            steps.append(step)
            if on_step is not None:
                on_step(step)
        return EpisodeResult(
            model=_fake_models()[0],
            volume=self.volumes[0],
            dataset_id="builtin",
            start_pos=24,
            steps=tuple(steps),
            visited_indices=(24, 25, 26),
            selected_indices=(),
            metrics=MetricsBlock(
                n_slices=49, start_pos=24, n_steps=3, n_unique_visited=3,
                inspection_ratio=3 / 49, n_selected=0, selection_ratio=0.0,
                n_revisits=0, revisit_fraction=0.0, truncated=False,
                invalid_stop=False, termination="stop", stop_pos=26,
            ),
            prediction=Prediction(None, None, None, 0, "AMD", None),
            provenance=_fake_provenance(),
        )


# ------------------------------------------------------------------ fixtures
@pytest.fixture(scope="session")
def qapp():
    from app.ui.app import create_app

    app = create_app([])
    yield app


@pytest.fixture()
def controller():
    from app.ui.controllers import AppController

    ctl = AppController(FakeServices())
    yield ctl
    ctl.shutdown()


@pytest.fixture()
def window(qapp, controller):
    from app.ui.main_window import MainWindow

    win = MainWindow(controller)
    win.show()
    yield win
    win.close()


# ---------------------------------------------------------------------- tests
def test_app_starts_and_nav_switches_all_pages(qapp, window):
    assert window.isVisible()
    assert window.windowTitle() == "OCT-DRL Studio — Research Prototype"
    nav = window.findChildren(QToolButton)
    assert len(nav) == 6
    assert [b.text() for b in nav] == [
        "Dashboard", "Dataset", "Volume Viewer", "Agent Lab", "Results", "About",
    ]
    for i, btn in enumerate(nav):
        btn.click()
        qapp.processEvents()
        assert window.stack.currentIndex() == i
        assert btn.isChecked()


def test_sidebar_disclaimer_chip_present(window):
    assert window.disclaimer_chip.text() == "Research Prototype"


def test_dashboard_pipeline_strip_has_all_ten_stages(window):
    from app.ui.pages.dashboard import PIPELINE_STAGES

    dashboard = window.page("dashboard")
    texts = [lbl.text() for lbl in dashboard.findChildren(QLabel)]
    for stage_title, _kind in PIPELINE_STAGES:
        assert stage_title in texts
    assert len(PIPELINE_STAGES) == 10


def test_dashboard_two_model_systems_honest_labels(window):
    """Dashboard shows both systems, registry-driven, with honest metric
    captions and no hardcoded V2 vocabulary or 'best' language."""
    dashboard = window.page("dashboard")
    texts = [lbl.text() for lbl in dashboard.findChildren(QLabel)]
    assert "Model Systems" in texts
    assert any("V2.1 Final — M1" in t for t in texts)
    assert any("V2 Frozen — historical TEST reference" in t for t in texts)
    assert any("0.920±0.030" in t and "not yet measured" in t for t in texts)
    assert any("0.825±0.137" in t and "historical reference" in t
               for t in texts)
    # registry-driven model lists per system
    assert dashboard.system_model_labels["v21"].text() == \
        "V21-S0 · V21-S1 · V21-S2"
    assert dashboard.system_model_labels["v2"].text() == \
        "C4-S1 · C4-S2 · C4-S3"
    assert not any("best" in t.lower() for t in texts)
    assert not any("C4_step_high" in t for t in texts)


def test_about_disclaimer_and_model_ids(window):
    about = window.page("about")
    texts = [lbl.text() for lbl in about.findChildren(QLabel)]
    assert DISCLAIMER in texts
    table_text = {
        about.checkpoint_table.item(r, c).text()
        for r in range(about.checkpoint_table.rowCount())
        for c in range(about.checkpoint_table.columnCount())
    }
    for model_id in ("C4-S1", "C4-S2", "C4-S3"):
        assert model_id in table_text


def test_controller_episode_signals_fire(qapp, controller):
    steps, done = [], []
    controller.episode_step.connect(lambda s: steps.append(s))
    controller.episode_done.connect(lambda r: done.append(r))
    worker = controller.start_episode("builtin", "AMD0803", "C4-S1")
    assert worker.wait(5000)
    qapp.processEvents()
    assert len(steps) == 3
    assert [s.position for s in steps] == [24, 25, 26]
    assert len(done) == 1
    assert done[0].metrics.n_steps == 3
    assert not controller.episode_running()


def test_superseded_worker_signals_are_filtered(controller):
    """A cancelled/superseded worker's late signals must never reach pages."""
    current, stale = object(), object()
    controller._episode_worker = current
    received = []
    controller.episode_error.connect(received.append)
    # signal from the stale (superseded) worker: dropped
    controller._relay_episode(stale, controller.episode_error, "late cancel")
    # signal from the current worker: relayed
    controller._relay_episode(current, controller.episode_error, "boom")
    assert received == ["boom"]
    # same filtering for the dedicated cancellation relay
    cancelled = []
    controller.episode_cancelled.connect(lambda: cancelled.append(True))
    controller._relay_episode_cancelled(stale)
    controller._relay_episode_cancelled(current)
    assert cancelled == [True]
    controller._episode_worker = None  # leave no dummy behind for teardown


def test_selection_signals_update_status_bar(qapp, window, controller):
    controller.set_dataset("builtin")
    controller.set_volume("builtin", "AMD0803")
    controller.set_model("C4-S2")
    qapp.processEvents()
    assert "Builtin Research Cohort" in window.status_dataset.text()
    assert "AMD0803" in window.status_volume.text()
    assert "C4-S2" in window.status_model.text()


def test_missing_optional_page_falls_back_to_placeholder(
    qapp, controller, monkeypatch
):
    from app.ui import main_window as mw

    real_import = mw.import_module

    def failing_import(name, *args, **kwargs):
        if name == "app.ui.pages.dataset":
            raise ImportError("simulated missing page module")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(mw, "import_module", failing_import)
    win = mw.MainWindow(controller)
    try:
        page = win.page("dataset")
        assert isinstance(page, mw.PlaceholderPage)
        texts = [lbl.text() for lbl in page.findChildren(QLabel)]
        assert "This page is under construction." in texts
        # the failure reason is visible on the page, not console-only
        assert any("simulated missing page module" in t for t in texts)
    finally:
        win.close()


def test_broken_page_import_shows_error_text_in_placeholder(
    qapp, controller, monkeypatch
):
    """A module that exists but raises on import: the placeholder shows
    the error text (a real regression must be visible, never hidden)."""
    from app.ui import main_window as mw

    real_import = mw.import_module

    def failing_import(name, *args, **kwargs):
        if name == "app.ui.pages.viewer":
            raise RuntimeError("boom in page module")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(mw, "import_module", failing_import)
    win = mw.MainWindow(controller)
    try:
        page = win.page("viewer")
        assert isinstance(page, mw.PlaceholderPage)
        texts = [lbl.text() for lbl in page.findChildren(QLabel)]
        assert any("boom in page module" in t for t in texts)
    finally:
        win.close()


def test_launcher_imports_without_starting_anything():
    import app.launcher as launcher

    assert callable(launcher.main)
    parser = launcher._build_parser()
    args = parser.parse_args([])
    assert not args.api and not args.api_also
    assert args.port == launcher.DEFAULT_API_PORT


def test_controller_accepts_any_services_interface():
    """Duck-typed stub (not an AppServices subclass) must bind cleanly."""
    from app.ui.controllers import AppController

    class Duck:
        def list_models(self):
            return _fake_models()

    ctl = AppController(Duck())
    assert [m.model_id for m in ctl.models()] == [
        "V21-S0", "V21-S1", "V21-S2", "C4-S1", "C4-S2", "C4-S3"]
    ctl.shutdown()
