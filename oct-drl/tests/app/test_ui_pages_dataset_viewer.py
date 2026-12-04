"""Offscreen UI tests for the Dataset and Volume Viewer pages.

Runs with QT_QPA_PLATFORM=offscreen against a fake AppServices stub with
tiny synthetic data (8-slice 8x8 uint8 volumes, mask, burden, stages).
No scientific artifacts are touched.
"""

from __future__ import annotations

import os
import sys

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from pathlib import Path


import numpy as np
import pytest
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication, QLabel

from app.core.schemas import (
    AppError, DatasetCompatibilityError, DatasetInfo, StageInfo, VolumeInfo,
)
from app.ui.controllers import AppController
from app.ui.pages.dataset import DatasetPage
from app.ui.pages.viewer import ViewerPage
from app.ui.widgets import InfoBadge

N_SLICES = 8


# ----------------------------------------------------------------- fake core
class FakeServices:
    """Tiny in-memory AppServices: one builtin dataset, optional external."""

    def __init__(self, with_datasets: bool = True) -> None:
        yy, xx = np.mgrid[0:8, 0:8]
        base = ((yy * 24 + xx * 8) % 256).astype(np.uint8)
        self._imgs = np.stack([np.roll(base, i, axis=0)
                               for i in range(N_SLICES)])
        self._mask = np.zeros((N_SLICES, 8, 8), dtype=np.uint8)
        self._mask[:, 2:6, 2:6] = 1
        self._burden = np.linspace(0.0, 1.0, N_SLICES,
                                   dtype=np.float32) ** 2
        self._embedding = np.random.default_rng(1).normal(
            0.0, 1.0, (N_SLICES, 512)).astype(np.float32)

        self.datasets: list[DatasetInfo] = []
        self.volumes: dict[str, list[VolumeInfo]] = {}
        if with_datasets:
            self.datasets.append(DatasetInfo(
                dataset_id="builtin", name="Builtin Research Cohort",
                root="data", n_volumes=2, has_labels=True, has_masks=True,
                is_builtin=True, origin="train+val",
                notes="Labeled train+val volumes only."))
            self.volumes["builtin"] = [
                VolumeInfo("AMD0803", "builtin", "AMD", 0, N_SLICES, True,
                           0.9, 3, "train"),
                VolumeInfo("DME0901", "builtin", "DME", 1, N_SLICES, True,
                           0.7, 2, "val"),
            ]

    def list_datasets(self):
        return list(self.datasets)

    def get_dataset(self, dataset_id):
        for d in self.datasets:
            if d.dataset_id == dataset_id:
                return d
        raise AppError(f"unknown dataset {dataset_id}")

    def register_external_dataset(self, root):
        if "bad" in str(root):
            raise DatasetCompatibilityError(
                f"external dataset {root} failed validation with "
                "2 problem(s):\n"
                "- volA: missing required array 'imgs'\n"
                "- metadata.csv: missing required 'name' column")
        info = DatasetInfo(
            dataset_id="external-1", name="External: demo", root=str(root),
            n_volumes=1, has_labels=False, has_masks=False, is_builtin=False,
            origin="external",
            notes="no diagnostic labels (evaluation-only info unavailable)")
        self.datasets.append(info)
        self.volumes["external-1"] = [
            VolumeInfo("EXT001", "external-1", "", None, N_SLICES, False,
                       None, None, "external"),
        ]
        return info

    def list_volumes(self, dataset_id):
        return list(self.volumes.get(dataset_id, []))

    def get_volume(self, dataset_id, volume_id):
        for v in self.volumes.get(dataset_id, []):
            if v.volume_id == volume_id:
                return v
        raise AppError(f"unknown volume {volume_id}")

    def get_bscan(self, dataset_id, volume_id, index):
        return self._imgs[int(index)]

    def get_mask(self, dataset_id, volume_id, index):
        return self._mask[int(index)]

    def get_burden_profile(self, dataset_id, volume_id):
        return self._burden

    def get_embedding(self, dataset_id, volume_id):
        if dataset_id != "builtin":
            raise AppError("dataset has no frozen embeddings")
        return self._embedding

    def get_stages(self, dataset_id, volume_id):
        has_emb = dataset_id == "builtin"
        return [
            StageInfo("raw", "Raw B-scans", True, True,
                      "Raw OCT B-scan stack (agent-visible content)."),
            StageInfo("mask", "Lesion mask", True, False,
                      "Ground-truth lesion mask. EVALUATION-ONLY."),
            StageInfo("burden", "Lesion burden", True, False,
                      "Per-scan frozen lesion burden. EVALUATION-ONLY."),
            StageInfo("embedding", "Frozen embeddings", has_emb, True,
                      "Frozen encoder embeddings (N, 512)."),
            StageInfo("state", "Agent state vector", has_emb, True,
                      "1042-d agent observation."),
        ]


def _drain_workers(page, qapp, rounds: int = 8) -> None:
    """Wait for every Worker the page started and deliver queued signals."""
    for _ in range(rounds):
        workers = list(page._workers)
        if not workers:
            break
        for worker in workers:
            worker.wait(5000)
        qapp.processEvents()
    qapp.processEvents()


# ------------------------------------------------------------------ fixtures
@pytest.fixture(scope="session")
def qapp():
    app = QApplication.instance() or QApplication(["test"])
    yield app


@pytest.fixture()
def controller():
    ctl = AppController(FakeServices())
    yield ctl
    ctl.shutdown()


@pytest.fixture()
def dataset_page(qapp, controller):
    page = DatasetPage()
    page.set_controller(controller)
    yield page
    page.close()
    page.deleteLater()


# --------------------------------------------------------------- DatasetPage
def test_dataset_page_populates_table(qapp, dataset_page):
    assert dataset_page.table.rowCount() == 2
    assert dataset_page.summary_name.text() == "Builtin Research Cohort"
    ids = {dataset_page.table.item(r, 0).data(Qt.ItemDataRole.UserRole)
           for r in range(dataset_page.table.rowCount())}
    assert ids == {"AMD0803", "DME0901"}
    assert "2 of 2" in dataset_page.count_label.text()
    # provenance context for the data shown
    prov = dataset_page.summary_provenance.text()
    assert prov.startswith("Provenance:")
    assert "sealed TEST split is never exposed" in prov


def test_search_filter_narrows_rows(qapp, dataset_page):
    dataset_page.search_edit.setText("dme")
    visible = [r for r in range(dataset_page.table.rowCount())
               if not dataset_page.table.isRowHidden(r)]
    assert len(visible) == 1
    row = visible[0]
    assert dataset_page.table.item(row, 0).text() == "DME0901"
    dataset_page.search_edit.setText("")
    assert not any(dataset_page.table.isRowHidden(r)
                   for r in range(dataset_page.table.rowCount()))


def test_disease_filter_narrows_rows(qapp, dataset_page):
    dataset_page.disease_combo.setCurrentText("AMD")
    visible = [r for r in range(dataset_page.table.rowCount())
               if not dataset_page.table.isRowHidden(r)]
    assert len(visible) == 1
    assert dataset_page.table.item(visible[0], 1).text() == "AMD"
    dataset_page.disease_combo.setCurrentText("All")


def test_row_selection_binds_volume(qapp, controller, dataset_page):
    row = next(r for r in range(dataset_page.table.rowCount())
               if dataset_page.table.item(r, 0).data(Qt.ItemDataRole.UserRole)
               == "DME0901")
    dataset_page.table.selectRow(row)
    qapp.processEvents()
    volume = controller.current_volume
    assert volume is not None
    assert volume.volume_id == "DME0901"
    assert volume.dataset_id == "builtin"


def test_external_dataset_error_lists_all_problems(qapp, dataset_page):
    dataset_page._open_external("bad_root")
    _drain_workers(dataset_page, qapp)
    dialog = dataset_page.external_error_dialog
    assert dialog is not None
    message = dialog.findChild(type(dataset_page.error_state)).message()
    assert "missing required array 'imgs'" in message
    assert "missing required 'name' column" in message
    assert dataset_page.table.rowCount() == 2  # frozen cohort unchanged
    dialog.close()


def test_external_dataset_success_registers_and_selects(qapp, controller,
                                                        dataset_page):
    dataset_page._open_external("good_root")
    _drain_workers(dataset_page, qapp)
    ids = [dataset_page.dataset_combo.itemData(i)
           for i in range(dataset_page.dataset_combo.count())]
    assert "external-1" in ids
    assert controller.current_dataset.dataset_id == "external-1"
    assert dataset_page.table.rowCount() == 1
    assert dataset_page.split_combo.isVisibleTo(dataset_page) \
        or not dataset_page.split_combo.isHidden()
    # external volume row carries the external split
    assert dataset_page.table.item(0, 6).text() == "external"
    # provenance line flags the external origin explicitly
    assert "external" in dataset_page.summary_provenance.text()
    assert "never mixed into the frozen cohort" in \
        dataset_page.summary_provenance.text()


def test_empty_state_when_no_datasets(qapp):
    ctl = AppController(FakeServices(with_datasets=False))
    try:
        page = DatasetPage()
        page.set_controller(ctl)
        assert page.body_stack.currentWidget() is page.empty_state
        assert page.table.rowCount() == 0
        page.close()
        page.deleteLater()
    finally:
        ctl.shutdown()


# ---------------------------------------------------------------- ViewerPage
@pytest.fixture()
def loaded_viewer(qapp, controller):
    controller.set_dataset("builtin")
    controller.set_volume("builtin", "AMD0803")
    page = ViewerPage()
    page.set_controller(controller)
    _drain_workers(page, qapp)
    yield page
    page.close()
    page.deleteLater()


def test_viewer_empty_state_without_volume(qapp):
    ctl = AppController(FakeServices())
    try:
        page = ViewerPage()
        page.set_controller(ctl)
        assert page.body_stack.currentWidget() is page.empty_state
        page.close()
        page.deleteLater()
    finally:
        ctl.shutdown()


def test_viewer_renders_selected_volume(qapp, loaded_viewer):
    page = loaded_viewer
    assert page.body_stack.currentIndex() == 2  # content
    assert page.canvas._caption == f"B-scan {N_SLICES // 2 + 1} / {N_SLICES}"
    assert page.canvas._qimg is not None
    assert page.stage_stack.count() == 5
    assert page.stage_combo.count() == 5
    assert page.strip._n == N_SLICES
    assert page.strip._burden is not None
    assert "AMD" in page.truth_label.text()


def test_seek_updates_caption_and_controls(qapp, loaded_viewer):
    page = loaded_viewer
    page.seek(2)
    _drain_workers(page, qapp)
    assert page._index == 2
    assert page.canvas._caption == f"B-scan 3 / {N_SLICES}"
    assert page.slice_slider.value() == 2
    assert page.slice_spin.value() == 3
    assert page.strip._current == 2


def test_slider_and_strip_seek(qapp, loaded_viewer):
    page = loaded_viewer
    page.slice_slider.setValue(5)
    _drain_workers(page, qapp)
    assert page._index == 5
    assert page.canvas._caption == f"B-scan 6 / {N_SLICES}"
    page.strip.indexClicked.emit(1)
    _drain_workers(page, qapp)
    assert page._index == 1


def test_mask_toggle_controls_overlay(qapp, loaded_viewer):
    page = loaded_viewer
    assert not page.canvas._mask_visible
    page.mask_toggle.setChecked(True)
    assert page.canvas._mask_visible
    assert page.canvas._mask is not None
    page.mask_toggle.setChecked(False)
    assert not page.canvas._mask_visible


def test_stage_badges_distinguish_agent_and_eval(qapp, loaded_viewer):
    kinds = [b.kind() for b in loaded_viewer.findChildren(InfoBadge)]
    assert "agent" in kinds          # raw / embedding / state tabs
    assert kinds.count("eval") >= 3  # mask + burden tabs + ground truth


def test_embedding_stats_and_interpretability_note(qapp, loaded_viewer):
    text = loaded_viewer.embedding_stats.text()
    assert "(8, 512)" in text
    assert "float32" in text
    notes = [lbl.text() for lbl in loaded_viewer.findChildren(QLabel)]
    assert any("NOT clinically" in t for t in notes)


def test_viewer_provenance_line(qapp, loaded_viewer):
    text = loaded_viewer.provenance_label.text()
    assert text.startswith("Provenance:")
    assert "sealed TEST split is never exposed" in text


def test_viewer_state_text_follows_model_system():
    """The state-vector tab is phrased from the selected model card —
    V21 fractional-action semantics vs V2 coarse actions."""
    from app.ui.pages.viewer import state_composition_text

    class _Card:  # minimal stand-in for the contract's ModelCard fields
        pass

    v21 = _Card()
    v21.system = "v21"
    v21.state_dim = 1042
    v21.description = "fractional-action test card"
    text = state_composition_text(v21)
    assert "1042-d" in text
    assert "1/16" in text and "1/64" in text
    assert "fractional-action test card" in text

    v2 = _Card()
    v2.system = "v2"
    v2.state_dim = 1042
    v2.description = ""
    text = state_composition_text(v2)
    assert "1042-d" in text
    assert "±32" in text
    assert "1/16" not in text

    # no card at all: falls back to a valid (V2) description
    assert "1042-d" in state_composition_text(None)


def test_unlabeled_external_volume_truth_card(qapp, controller):
    controller.services.register_external_dataset("good_root")
    controller.set_dataset("external-1")
    controller.set_volume("external-1", "EXT001")
    page = ViewerPage()
    page.set_controller(controller)
    _drain_workers(page, qapp)
    try:
        assert page.body_stack.currentIndex() == 2
        assert "Unlabeled" in page.truth_label.text()
        assert "unavailable" in page.embedding_stats.text().lower()
    finally:
        page.close()
        page.deleteLater()
