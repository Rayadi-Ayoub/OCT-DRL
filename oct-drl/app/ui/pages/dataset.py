"""Dataset page: dataset selection, summary, and the volume table.

The page lists every registered dataset (builtin frozen cohort plus any
user-registered external datasets), shows a summary card for the current
dataset and a sortable, filterable table of its volumes. Selecting a row
binds the volume on the shared controller; double-clicking a row also
navigates to the Volume Viewer page.

Navigation hook: the shell (``app.ui.main_window``) exposes the public
``show_page(key)`` method; :meth:`DatasetPage._go_to_viewer` prefers it and
falls back to resolving the ``viewer`` page through the window's
``pages``/``stack`` attributes. When neither is present the volume change
still propagates via the controller's ``volume_changed`` signal and the
user can navigate manually.

External datasets are NEW experimental work: they never affect frozen
results and are visually flagged as such.
"""

from __future__ import annotations

from typing import Any, Optional

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QComboBox, QDialog, QFileDialog, QFrame, QHBoxLayout, QHeaderView,
    QLabel, QLineEdit, QPushButton, QStackedWidget, QTableWidget,
    QTableWidgetItem, QVBoxLayout, QWidget,
)

from app.core.schemas import LABEL_NAMES, DatasetInfo, VolumeInfo
from app.ui.controllers import Worker
from app.ui.pages.base import PageBase
from app.ui.theme import METRICS
from app.ui.widgets import EmptyState, ErrorState, InfoBadge

SUBTITLE = (
    "Browse the frozen research cohort or register an external OCT dataset "
    "for inspection."
)

COLUMNS = (
    "Name", "Disease", "Label", "B-scans", "Lesion slices", "Max burden",
    "Split",
)

# Body-stack indices.
_STACK_EMPTY = 0
_STACK_ERROR = 1
_STACK_CONTENT = 2


def _text_item(text: str) -> QTableWidgetItem:
    item = QTableWidgetItem(text)
    item.setFlags(item.flags() & ~Qt.ItemFlag.ItemIsEditable)
    return item


def _number_item(value: Optional[float], fmt: str = "{}") -> QTableWidgetItem:
    """Numeric cell that sorts numerically ('—' placeholder when absent)."""
    item = QTableWidgetItem()
    if value is None:
        item.setData(Qt.ItemDataRole.DisplayRole, "—")
    else:
        item.setData(Qt.ItemDataRole.DisplayRole, value)
        item.setToolTip(fmt.format(value))
    item.setFlags(item.flags() & ~Qt.ItemFlag.ItemIsEditable)
    return item


class DatasetPage(PageBase):
    """Dataset browser: selector, summary card and volume table."""

    title = "Dataset"

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._volumes: list[VolumeInfo] = []
        self._datasets: list[DatasetInfo] = []
        self._updating = False
        self._workers: list[Worker] = []
        self.external_error_dialog: Optional[QDialog] = None

        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(METRICS["gap"])

        # ------------------------------------------------------------ header
        head = QLabel("Dataset")
        head.setProperty("class", "h1")
        root.addWidget(head)
        subtitle = QLabel(SUBTITLE)
        subtitle.setProperty("class", "dim")
        subtitle.setWordWrap(True)
        root.addWidget(subtitle)

        # ---------------------------------------------------- selector row
        selector_card = self._card()
        selector_layout = selector_card.layout()  # _card() pre-installs it
        selector_layout.setSpacing(8)

        row = QHBoxLayout()
        row.setSpacing(8)
        row.addWidget(QLabel("Dataset:"))
        self.dataset_combo = QComboBox()
        self.dataset_combo.setMinimumWidth(300)
        self.dataset_combo.currentIndexChanged.connect(self._on_combo_changed)
        row.addWidget(self.dataset_combo, 1)
        self.open_external_button = QPushButton("Open external dataset…")
        self.open_external_button.clicked.connect(self._choose_external)
        row.addWidget(self.open_external_button)
        selector_layout.addLayout(row)

        note = QLabel(
            "External datasets are new experimental work: they are validated "
            "for structure, never mixed into the frozen cohort, and never "
            "affect any frozen result."
        )
        note.setProperty("class", "faint")
        note.setWordWrap(True)
        selector_layout.addWidget(note)
        root.addWidget(selector_card)

        # ------------------------------------------------------ body stack
        self.body_stack = QStackedWidget()
        root.addWidget(self.body_stack, 1)

        self.empty_state = EmptyState(
            "▦", "No dataset available",
            "No dataset is registered. Use “Open external dataset…” to add "
            "a validated OCT dataset directory.")
        self.body_stack.addWidget(self.empty_state)  # index 0

        self.error_state = ErrorState(
            "Dataset failed to load",
            "The dataset list could not be read.")
        self.body_stack.addWidget(self.error_state)  # index 1

        content = QWidget()
        content_layout = QVBoxLayout(content)
        content_layout.setContentsMargins(0, 0, 0, 0)
        content_layout.setSpacing(METRICS["gap"])
        self.body_stack.addWidget(content)  # index 2

        # ----------------------------------------------------- summary card
        self.summary_card = self._card()
        summary = self.summary_card.layout()  # _card() pre-installs it
        summary.setSpacing(6)
        head_row = QHBoxLayout()
        self.summary_name = QLabel("—")
        self.summary_name.setProperty("class", "h2")
        head_row.addWidget(self.summary_name)
        head_row.addStretch(1)
        self.summary_badges = QHBoxLayout()
        self.summary_badges.setSpacing(6)
        head_row.addLayout(self.summary_badges)
        summary.addLayout(head_row)
        self.summary_meta = QLabel("—")
        self.summary_meta.setProperty("class", "dim")
        summary.addWidget(self.summary_meta)
        self.summary_provenance = QLabel("—")
        self.summary_provenance.setProperty("class", "faint")
        self.summary_provenance.setWordWrap(True)
        summary.addWidget(self.summary_provenance)
        self.summary_notes = QLabel("")
        self.summary_notes.setProperty("class", "faint")
        self.summary_notes.setWordWrap(True)
        summary.addWidget(self.summary_notes)
        content_layout.addWidget(self.summary_card)

        # ----------------------------------------------------- filter row
        filter_row = QHBoxLayout()
        filter_row.setSpacing(8)
        self.search_edit = QLineEdit()
        self.search_edit.setPlaceholderText("Filter by volume name…")
        self.search_edit.textChanged.connect(self._apply_filters)
        filter_row.addWidget(self.search_edit, 1)

        filter_row.addWidget(QLabel("Disease:"))
        self.disease_combo = QComboBox()
        self.disease_combo.addItems(["All", "AMD", "DME"])
        self.disease_combo.currentIndexChanged.connect(self._apply_filters)
        filter_row.addWidget(self.disease_combo)

        self.split_label = QLabel("Split:")
        filter_row.addWidget(self.split_label)
        self.split_combo = QComboBox()
        self.split_combo.addItems(["All splits", "train", "val", "external"])
        self.split_combo.currentIndexChanged.connect(self._apply_filters)
        filter_row.addWidget(self.split_combo)
        content_layout.addLayout(filter_row)

        # ---------------------------------------------------- volume table
        self.table = QTableWidget(0, len(COLUMNS))
        self.table.setHorizontalHeaderLabels(COLUMNS)
        self.table.setAlternatingRowColors(True)
        self.table.setSortingEnabled(True)
        self.table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QTableWidget.SelectionMode.SingleSelection)
        self.table.verticalHeader().setVisible(False)
        header = self.table.horizontalHeader()
        header.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        for col in range(1, len(COLUMNS)):
            header.setSectionResizeMode(col, QHeaderView.ResizeMode.ResizeToContents)
        self.table.itemSelectionChanged.connect(self._on_selection_changed)
        self.table.itemDoubleClicked.connect(self._on_double_clicked)
        content_layout.addWidget(self.table, 1)

        self.count_label = QLabel("")
        self.count_label.setProperty("class", "faint")
        content_layout.addWidget(self.count_label)

        self.body_stack.setCurrentIndex(_STACK_EMPTY)

    # ------------------------------------------------------------ helpers
    def _card(self) -> QFrame:
        card = QFrame(self)
        card.setProperty("class", "card")
        layout_margins = METRICS["card_pad"]
        layout = QVBoxLayout(card)
        layout.setContentsMargins(layout_margins, layout_margins,
                                  layout_margins, layout_margins)
        return card

    def _start_worker(self, fn, on_result, on_error) -> Worker:
        """Run ``fn`` on a Worker thread, keeping the thread alive."""
        worker = Worker(fn, parent=self)
        worker.result.connect(on_result)
        worker.error.connect(on_error)
        worker.finished.connect(lambda: self._discard_worker(worker))
        self._workers.append(worker)
        worker.start()
        return worker

    def _discard_worker(self, worker: Worker) -> None:
        if worker in self._workers:
            self._workers.remove(worker)

    # ---------------------------------------------------------------- hooks
    def refresh(self) -> None:
        """Re-read the dataset list and the current selection."""
        controller = self.controller
        if controller is None:
            return
        try:
            self._datasets = list(controller.datasets())
        except Exception as exc:
            self.error_state.set_message(str(exc))
            self.body_stack.setCurrentIndex(_STACK_ERROR)
            return

        self._updating = True
        try:
            self.dataset_combo.clear()
            for info in self._datasets:
                self.dataset_combo.addItem(
                    f"{info.name} ({info.n_volumes} volumes)", info.dataset_id)
        finally:
            self._updating = False

        if not self._datasets:
            self._volumes = []
            self._populate_table()
            self.body_stack.setCurrentIndex(_STACK_EMPTY)
            return

        self.body_stack.setCurrentIndex(_STACK_CONTENT)
        current = controller.current_dataset
        ids = [d.dataset_id for d in self._datasets]
        if current is not None and current.dataset_id in ids:
            self._select_dataset_in_combo(current.dataset_id)
            self._show_dataset(current)
        else:
            self._select_dataset_in_combo(ids[0])
            info = controller.set_dataset(ids[0])
            self._show_dataset(info)

    def on_show(self) -> None:
        """Refresh when the page becomes visible (new datasets may exist)."""
        self.refresh()

    # ------------------------------------------------------ dataset display
    def _select_dataset_in_combo(self, dataset_id: str) -> None:
        self._updating = True
        try:
            for i in range(self.dataset_combo.count()):
                if self.dataset_combo.itemData(i) == dataset_id:
                    self.dataset_combo.setCurrentIndex(i)
                    break
        finally:
            self._updating = False

    def _show_dataset(self, info: DatasetInfo) -> None:
        """Render the summary card and table for one dataset."""
        self.summary_name.setText(info.name)
        self.summary_meta.setText(
            f"Origin: {info.origin} · {info.n_volumes} volumes · "
            f"Root: {info.root}")
        if info.is_builtin:
            self.summary_provenance.setText(
                "Provenance: frozen research cohort (labeled train+val "
                "only) — the sealed TEST split is never exposed. Research "
                "prototype data, not for clinical diagnostic use.")
        else:
            self.summary_provenance.setText(
                f"Provenance: external dataset registered from {info.root} "
                "— new experimental work, never mixed into the frozen "
                "cohort and never part of any frozen result.")

        # Rebuild the badge row.
        while self.summary_badges.count():
            item = self.summary_badges.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.deleteLater()
        labels_badge = InfoBadge(
            "Labels" if info.has_labels else "No labels",
            kind="ok" if info.has_labels else "neutral")
        masks_badge = InfoBadge(
            "Lesion masks" if info.has_masks else "No masks",
            kind="ok" if info.has_masks else "neutral")
        self.summary_badges.addWidget(labels_badge)
        self.summary_badges.addWidget(masks_badge)
        if info.is_builtin:
            self.summary_badges.addWidget(
                InfoBadge("Frozen cohort", kind="neutral"))
        else:
            self.summary_badges.addWidget(
                InfoBadge("External — experimental", kind="warn"))

        notes = info.notes or ""
        if info.is_builtin:
            notes = (notes + " " if notes else "") + (
                "Labeled train+val only — the sealed TEST split is never "
                "exposed.")
        self.summary_notes.setText(notes)
        self.summary_notes.setVisible(bool(notes))

        controller = self.controller
        try:
            self._volumes = list(controller.volumes(info.dataset_id))
        except Exception as exc:
            self._volumes = []
            self.error_state.set_message(str(exc))
            self.body_stack.setCurrentIndex(_STACK_ERROR)
            return
        self.body_stack.setCurrentIndex(_STACK_CONTENT)

        # The split filter is only meaningful once external volumes exist.
        has_external = any(v.split == "external" for v in self._volumes) \
            or any(not d.is_builtin for d in self._datasets)
        self.split_label.setVisible(has_external)
        self.split_combo.setVisible(has_external)

        self._populate_table()

    # --------------------------------------------------------- volume table
    def _populate_table(self) -> None:
        self._updating = True
        self.table.setSortingEnabled(False)
        try:
            self.table.setRowCount(0)
            for vol in self._volumes:
                row = self.table.rowCount()
                self.table.insertRow(row)
                name = _text_item(vol.volume_id)
                name.setData(Qt.ItemDataRole.UserRole, vol.volume_id)
                self.table.setItem(row, 0, name)
                self.table.setItem(row, 1, _text_item(vol.disease or "—"))
                label = LABEL_NAMES.get(vol.label, "—") \
                    if vol.label is not None else "—"
                self.table.setItem(row, 2, _text_item(label))
                self.table.setItem(row, 3, _number_item(vol.n_slices))
                self.table.setItem(row, 4, _number_item(vol.lesion_slices))
                burden = None if vol.max_burden is None \
                    else round(float(vol.max_burden), 4)
                self.table.setItem(row, 5, _number_item(burden, "{:.4f}"))
                self.table.setItem(row, 6, _text_item(vol.split))
        finally:
            self.table.setSortingEnabled(True)
            self._updating = False
        self._apply_filters()

    def _apply_filters(self) -> None:
        """Hide rows that fail the search / disease / split filters."""
        query = self.search_edit.text().strip().lower()
        disease = self.disease_combo.currentText()
        split = self.split_combo.currentText()
        visible = 0
        for row in range(self.table.rowCount()):
            name = self.table.item(row, 0).text().lower()
            row_disease = self.table.item(row, 1).text()
            row_split = self.table.item(row, 6).text()
            ok = (not query or query in name) \
                and (disease == "All" or row_disease == disease) \
                and (not self.split_combo.isVisible()
                     or split == "All splits" or row_split == split)
            self.table.setRowHidden(row, not ok)
            visible += int(ok)
        self.count_label.setText(
            f"{visible} of {self.table.rowCount()} volumes shown")

    # -------------------------------------------------------- interactions
    def _on_combo_changed(self, index: int) -> None:
        if self._updating or self.controller is None or index < 0:
            return
        dataset_id = self.dataset_combo.itemData(index)
        current = self.controller.current_dataset
        if current is not None and current.dataset_id == dataset_id:
            return
        try:
            info = self.controller.set_dataset(dataset_id)
        except Exception as exc:
            self.error_state.set_message(str(exc))
            self.body_stack.setCurrentIndex(_STACK_ERROR)
            return
        self._show_dataset(info)

    def _row_volume_id(self, row: int) -> Optional[str]:
        item = self.table.item(row, 0)
        if item is None:
            return None
        return item.data(Qt.ItemDataRole.UserRole)

    def _on_selection_changed(self) -> None:
        if self._updating or self.controller is None:
            return
        items = self.table.selectedItems()
        if not items:
            return
        volume_id = self._row_volume_id(items[0].row())
        dataset = self.controller.current_dataset
        if volume_id is None or dataset is None:
            return
        current = self.controller.current_volume
        if current is not None and current.volume_id == volume_id \
                and current.dataset_id == dataset.dataset_id:
            return
        self.controller.set_volume(dataset.dataset_id, volume_id)

    def _on_double_clicked(self, item: QTableWidgetItem) -> None:
        volume_id = self._row_volume_id(item.row())
        dataset = self.controller.current_dataset if self.controller else None
        if volume_id is None or dataset is None or self.controller is None:
            return
        self.controller.set_volume(dataset.dataset_id, volume_id)
        self._go_to_viewer()

    def _go_to_viewer(self) -> None:
        """Navigate to the Volume Viewer page when the shell allows it.

        Prefers a public ``show_page(key)`` on the top-level window; falls
        back to the shell's ``pages``/``stack`` mapping. When neither is
        available the volume_changed signal has already been emitted.
        """
        window = self.window()
        show_page = getattr(window, "show_page", None)
        if callable(show_page):
            show_page("viewer")
            return
        pages = getattr(window, "pages", None)
        stack = getattr(window, "stack", None)
        switch = getattr(window, "_switch_page", None)
        if pages and stack is not None and callable(switch) \
                and "viewer" in pages:
            index = stack.indexOf(pages["viewer"])
            if index >= 0:
                switch(index)

    # ---------------------------------------------------- external datasets
    def _choose_external(self) -> None:
        directory = QFileDialog.getExistingDirectory(
            self, "Open external OCT dataset directory")
        if directory:
            self._open_external(directory)

    def _open_external(self, root: str) -> None:
        """Validate and register an external dataset off the GUI thread."""
        if self.controller is None:
            return
        self.open_external_button.setEnabled(False)
        services = self.controller.services
        self._start_worker(
            lambda: services.register_external_dataset(root),
            self._on_external_registered,
            self._on_external_failed,
        )

    def _on_external_registered(self, info: DatasetInfo) -> None:
        self.open_external_button.setEnabled(True)
        controller = self.controller
        if controller is None:
            return
        # Drop the controller's cached dataset list so the newly registered
        # dataset is picked up.
        invalidate = getattr(controller, "invalidate_datasets", None)
        if callable(invalidate):
            invalidate()
        self.refresh()
        try:
            self.controller.set_dataset(info.dataset_id)
        except Exception:
            return
        self._select_dataset_in_combo(info.dataset_id)
        self._show_dataset(info)

    def _on_external_failed(self, message: str) -> None:
        self.open_external_button.setEnabled(True)
        self.show_external_error(message)

    def show_external_error(self, message: str) -> None:
        """Polished, non-modal dialog listing ALL validation problems."""
        dialog = QDialog(self)
        dialog.setWindowTitle("External dataset rejected")
        dialog.setModal(False)
        dialog.resize(560, 420)
        layout = QVBoxLayout(dialog)
        layout.setContentsMargins(METRICS["page_margin"],
                                  METRICS["page_margin"],
                                  METRICS["page_margin"],
                                  METRICS["page_margin"])
        state = ErrorState(
            "Dataset compatibility check failed",
            message + "\n\nNo data was registered; the frozen cohort is "
            "unchanged.")
        layout.addWidget(state)
        close = QPushButton("Close")
        close.clicked.connect(dialog.close)
        row = QHBoxLayout()
        row.addStretch(1)
        row.addWidget(close)
        layout.addLayout(row)
        self.external_error_dialog = dialog
        dialog.show()

    # ----------------------------------------------------------- controller
    def set_controller(self, controller: Any) -> None:
        super().set_controller(controller)
        if controller is not None and hasattr(controller, "dataset_changed"):
            controller.dataset_changed.connect(self._on_external_dataset_change)

    def _on_external_dataset_change(self, info: DatasetInfo) -> None:
        """Another page changed the dataset: follow it when visible."""
        if self._updating or not self.isVisible():
            return
        ids = [d.dataset_id for d in self._datasets]
        if info.dataset_id in ids:
            self._select_dataset_in_combo(info.dataset_id)
            self._show_dataset(info)
