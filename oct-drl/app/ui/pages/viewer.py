"""Volume Viewer page: B-scan canvas, scan strip and processing stages.

Layout: a large :class:`OctCanvas` on the left (current B-scan with
slice caption, mask overlay, navigation controls and the
:class:`ScanStrip` with the evaluation-only burden heat band) and a stage
panel on the right built from ``services.get_stages``.

Information-provenance rules (frozen contract):

- raw B-scans, encoder embeddings and the agent state vector are
  AGENT-VISIBLE (teal badge);
- lesion masks, the burden profile and ground-truth labels are
  EVALUATION-ONLY (violet badge) — never shown to the agent;
- VISITED != SELECTED vocabulary is left to the episode pages; this page
  only ever shows the CURRENT browsing position.

All volume data is fetched on :class:`~app.ui.controllers.Worker` threads;
a :class:`LoadingState` covers the content while fetching.
"""

from __future__ import annotations

from collections import OrderedDict
from typing import Any, Optional

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, QSize
from PySide6.QtGui import QColor, QPainter
from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QFrame, QHBoxLayout, QLabel, QPushButton, QSlider,
    QSpinBox, QStackedWidget, QVBoxLayout, QWidget,
)

from app.core.schemas import LABEL_NAMES, StageInfo, VolumeInfo
from app.ui.controllers import Worker
from app.ui.model_meta import state_dim_of, system_of
from app.ui.pages.base import PageBase
from app.ui.theme import COLORS, METRICS
from app.ui.widgets import (
    EmptyState, ErrorState, InfoBadge, LoadingState, OctCanvas, ScanStrip,
)

SUBTITLE = (
    "Inspect the raw B-scans of one volume together with the processing "
    "stages the frozen pipeline derives from them."
)

# Body-stack indices.
_STACK_EMPTY = 0
_STACK_LOADING = 1
_STACK_CONTENT = 2
_STACK_ERROR = 3

_SLICE_CACHE_SIZE = 16

_STATE_COMPOSITION_BODY = (
    "  · current-slice embedding        512\n"
    "  · pooled selected-evidence       512\n"
    "  · position (normalized)            1\n"
    "  · remaining budget (normalized)    1\n"
    "  · visit histogram                 16\n"
)

_STATE_ACTION_NOTE = {
    "v21": ("Action space: fractional sub-slice moves (±1/16, ±1/64) and "
            "±1 steps alongside SELECT and STOP — the position block "
            "reflects sub-slice accumulation."),
    "v2": ("Action space: coarse moves (±32, ±8, ±1) alongside SELECT "
           "and STOP."),
}


def state_composition_text(card: Optional[Any]) -> str:
    """State-vector description for the currently selected model system.

    Dimensionality and description come from the model card (never
    hardcoded per-system prose beyond the honest action-space note).
    """
    dim = state_dim_of(card) or 1042
    system = system_of(card) if card is not None else "v2"
    text = (f"Agent state vector ({dim}-d), composed per step:\n"
            + _STATE_COMPOSITION_BODY
            + _STATE_ACTION_NOTE.get(system, _STATE_ACTION_NOTE["v2"])
            + "\nThe pooled-evidence block aggregates SELECTED B-scans "
              "only — visited positions contribute to the visit histogram, "
              "never to evidence.")
    description = (getattr(card, "description", "") or "").strip() \
        if card is not None else ""
    if description:
        text += f"\nModel card: {description}"
    return text


class BurdenPlot(QWidget):
    """Small bar plot of the per-scan lesion burden profile.

    Pure-QPainter, token-colored (evaluation-only amber bars, accent
    current-position line). No matplotlib dependency.
    """

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._profile: Optional[np.ndarray] = None
        self._current: Optional[int] = None
        self.setMinimumHeight(140)

    def set_profile(self, profile: Optional[np.ndarray]) -> None:
        if profile is None:
            self._profile = None
        else:
            arr = np.asarray(profile, dtype=np.float32).ravel()
            self._profile = arr
        self.update()

    def set_current(self, index: Optional[int]) -> None:
        self._current = index
        self.update()

    def sizeHint(self) -> QSize:
        return QSize(320, 160)

    def paintEvent(self, event) -> None:  # noqa: N802 - Qt override
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        painter.fillRect(self.rect(), QColor(COLORS["surface"]))

        if self._profile is None or self._profile.size == 0:
            painter.setPen(QColor(COLORS["text_faint"]))
            painter.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter,
                             "No burden profile available")
            painter.end()
            return

        margin = 6.0
        rect = QRectF(self.rect()).adjusted(margin, margin, -margin, -margin)
        n = int(self._profile.size)
        peak = float(self._profile.max())
        peak = peak if peak > 0.0 else 1.0
        bar_w = rect.width() / n

        # baseline
        painter.setPen(QColor(COLORS["border"]))
        painter.drawLine(QPointF(rect.left(), rect.bottom()),
                         QPointF(rect.right(), rect.bottom()))

        bar = QColor(COLORS["selected"])
        bar.setAlpha(190)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(bar)
        for i in range(n):
            h = float(self._profile[i]) / peak * (rect.height() - 2.0)
            if h <= 0.0:
                continue
            x = rect.left() + i * bar_w
            painter.drawRect(QRectF(x, rect.bottom() - h,
                                    max(1.0, bar_w - 0.5), h))

        if self._current is not None and 0 <= self._current < n:
            cx = rect.left() + (self._current + 0.5) * bar_w
            painter.setPen(QColor(COLORS["current"]))
            painter.drawLine(QPointF(cx, rect.top()),
                             QPointF(cx, rect.bottom()))
        painter.end()


class ViewerPage(PageBase):
    """B-scan viewer with stage panel for the currently selected volume."""

    title = "Volume Viewer"

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._volume: Optional[VolumeInfo] = None
        self._index = 0
        self._stages: list[StageInfo] = []
        self._workers: list[Worker] = []
        self._slice_cache: OrderedDict[int, tuple[np.ndarray,
                                                  Optional[np.ndarray]]] = \
            OrderedDict()
        self._updating = False

        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(METRICS["gap"])

        # ------------------------------------------------------------ header
        head = QLabel("Volume Viewer")
        head.setProperty("class", "h1")
        root.addWidget(head)
        subtitle = QLabel(SUBTITLE)
        subtitle.setProperty("class", "dim")
        subtitle.setWordWrap(True)
        root.addWidget(subtitle)
        self.provenance_label = QLabel(
            "Provenance: — (select a volume on the Dataset page)")
        self.provenance_label.setProperty("class", "faint")
        self.provenance_label.setWordWrap(True)
        root.addWidget(self.provenance_label)

        # -------------------------------------------------------- body stack
        self.body_stack = QStackedWidget()
        root.addWidget(self.body_stack, 1)

        self.empty_state = EmptyState(
            "▦", "No volume selected",
            "Pick a volume on the Dataset page to inspect its B-scans and "
            "processing stages.")
        self.body_stack.addWidget(self.empty_state)  # index 0

        self.loading_state = LoadingState("Loading volume context…")
        self.body_stack.addWidget(self.loading_state)  # index 1

        self.body_stack.addWidget(self._build_content())  # index 2

        self.error_state = ErrorState(
            "Volume failed to load", "The volume could not be read.")
        self.body_stack.addWidget(self.error_state)  # index 3

        self.body_stack.setCurrentIndex(_STACK_EMPTY)

    # ------------------------------------------------------------- content
    def _build_content(self) -> QWidget:
        content = QWidget()
        layout = QHBoxLayout(content)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(METRICS["gap"])

        # ------------------------------------------------- left: scan area
        left = QVBoxLayout()
        left.setSpacing(8)

        self.canvas = OctCanvas()
        left.addWidget(self.canvas, 1)

        nav = QHBoxLayout()
        nav.setSpacing(8)
        self.prev_button = QPushButton("◀")
        self.prev_button.setFixedWidth(40)
        self.prev_button.clicked.connect(lambda: self.seek(self._index - 1))
        nav.addWidget(self.prev_button)
        self.next_button = QPushButton("▶")
        self.next_button.setFixedWidth(40)
        self.next_button.clicked.connect(lambda: self.seek(self._index + 1))
        nav.addWidget(self.next_button)
        self.slice_spin = QSpinBox()
        self.slice_spin.setMinimum(1)
        self.slice_spin.valueChanged.connect(self._on_spin_changed)
        nav.addWidget(self.slice_spin)
        self.slice_slider = QSlider(Qt.Orientation.Horizontal)
        self.slice_slider.valueChanged.connect(self._on_slider_changed)
        nav.addWidget(self.slice_slider, 1)
        left.addLayout(nav)

        self.strip = ScanStrip()
        self.strip.indexClicked.connect(self.seek)
        left.addWidget(self.strip)
        strip_caption = QLabel(
            "Amber heat = per-scan lesion burden (evaluation-only). "
            "Teal marker = current browsing position. Click to seek.")
        strip_caption.setProperty("class", "faint")
        left.addWidget(strip_caption)

        layout.addLayout(left, 1)

        # ------------------------------------------- right: stage side panel
        right = QVBoxLayout()
        right.setSpacing(METRICS["gap"])

        stage_card = QFrame()
        stage_card.setProperty("class", "card")
        pad = METRICS["card_pad"]
        stage_layout = QVBoxLayout(stage_card)
        stage_layout.setContentsMargins(pad, pad, pad, pad)
        stage_layout.setSpacing(8)
        stage_head = QLabel("Pipeline Stages")
        stage_head.setProperty("class", "h2")
        stage_layout.addWidget(stage_head)
        self.stage_combo = QComboBox()
        # A combo + stack (not QTabWidget): QTabBar scroll arrows are
        # QToolButtons and would pollute the shell's sidebar-button count.
        self.stage_stack = QStackedWidget()
        self.stage_combo.currentIndexChanged.connect(
            self.stage_stack.setCurrentIndex)
        stage_layout.addWidget(self.stage_combo)
        stage_layout.addWidget(self.stage_stack, 1)
        right.addWidget(stage_card, 1)

        right.addWidget(self._build_truth_card())

        right_widget = QWidget()
        right_widget.setLayout(right)
        # Minimum-width side panel (never fixed) so small windows don't clip.
        right_widget.setMinimumWidth(320)
        right_widget.setMaximumWidth(420)
        layout.addWidget(right_widget)
        return content

    def _build_truth_card(self) -> QFrame:
        card = QFrame()
        card.setProperty("class", "card")
        pad = METRICS["card_pad"]
        layout = QVBoxLayout(card)
        layout.setContentsMargins(pad, pad, pad, pad)
        layout.setSpacing(6)
        head_row = QHBoxLayout()
        title = QLabel("Ground Truth")
        title.setProperty("class", "h2")
        head_row.addWidget(title)
        head_row.addStretch(1)
        head_row.addWidget(InfoBadge.eval_only())
        layout.addLayout(head_row)
        self.truth_label = QLabel("—")
        self.truth_label.setWordWrap(True)
        layout.addWidget(self.truth_label)
        note = QLabel("Never part of the agent observation.")
        note.setProperty("class", "faint")
        layout.addWidget(note)
        return card

    # ------------------------------------------------------------ stage tabs
    def _stage_shell(self, stage: StageInfo) -> tuple[QWidget, QVBoxLayout]:
        """Panel scaffold: title row with the provenance badge + description."""
        widget = QWidget()
        layout = QVBoxLayout(widget)
        layout.setContentsMargins(METRICS["card_pad"], METRICS["card_pad"],
                                  METRICS["card_pad"], METRICS["card_pad"])
        layout.setSpacing(8)
        head_row = QHBoxLayout()
        title = QLabel(stage.title)
        title.setProperty("class", "h2")
        head_row.addWidget(title)
        head_row.addStretch(1)
        badge = InfoBadge.agent_visible() if stage.agent_visible \
            else InfoBadge.eval_only()
        head_row.addWidget(badge)
        layout.addLayout(head_row)
        description = QLabel(stage.description)
        description.setProperty("class", "dim")
        description.setWordWrap(True)
        layout.addWidget(description)
        return widget, layout

    def _build_stage_tabs(self) -> None:
        """Rebuild the stage selector + stack from the StageInfo list."""
        while self.stage_stack.count():
            widget = self.stage_stack.widget(0)
            self.stage_stack.removeWidget(widget)
            widget.deleteLater()
        self.stage_combo.clear()

        for stage in self._stages:
            builder = {
                "raw": self._build_raw_tab,
                "mask": self._build_mask_tab,
                "burden": self._build_burden_tab,
                "embedding": self._build_embedding_tab,
                "state": self._build_state_tab,
            }.get(stage.stage_id, self._build_generic_tab)
            widget = builder(stage)
            index = self.stage_stack.count()
            self.stage_stack.addWidget(widget)
            self.stage_combo.addItem(stage.title)
            if not stage.available:
                item = self.stage_combo.model().item(index)
                if item is not None:
                    item.setEnabled(False)
                self.stage_combo.setItemData(
                    index, "Not available for this volume/dataset.",
                    Qt.ItemDataRole.ToolTipRole)
        if self.stage_stack.count():
            self.stage_combo.setCurrentIndex(0)
            self.stage_stack.setCurrentIndex(0)

    def _build_raw_tab(self, stage: StageInfo) -> QWidget:
        widget, layout = self._stage_shell(stage)
        note = QLabel(
            "The raw B-scan stack is rendered in the main canvas. This is "
            "exactly the imagery the frozen agent may observe.")
        note.setWordWrap(True)
        layout.addWidget(note)
        layout.addStretch(1)
        return widget

    def _build_mask_tab(self, stage: StageInfo) -> QWidget:
        widget, layout = self._stage_shell(stage)
        self.mask_toggle = QCheckBox("Show lesion overlay on the B-scan")
        self.mask_toggle.toggled.connect(self._on_mask_toggled)
        layout.addWidget(self.mask_toggle)
        note = QLabel("The lesion mask is never shown to the agent.")
        note.setProperty("class", "faint")
        note.setWordWrap(True)
        layout.addWidget(note)
        layout.addStretch(1)
        return widget

    def _build_burden_tab(self, stage: StageInfo) -> QWidget:
        widget, layout = self._stage_shell(stage)
        self.burden_plot = BurdenPlot()
        layout.addWidget(self.burden_plot)
        note = QLabel(
            "Frozen per-scan lesion burden. Evaluation-only context — the "
            "agent never observes this profile.")
        note.setProperty("class", "faint")
        note.setWordWrap(True)
        layout.addWidget(note)
        layout.addStretch(1)
        return widget

    def _build_embedding_tab(self, stage: StageInfo) -> QWidget:
        widget, layout = self._stage_shell(stage)
        self.embedding_stats = QLabel("—")
        self.embedding_stats.setProperty("class", "mono")
        self.embedding_stats.setWordWrap(True)
        self.embedding_stats.setTextInteractionFlags(
            Qt.TextInteractionFlag.TextSelectableByMouse)
        layout.addWidget(self.embedding_stats)
        note = QLabel(
            "Individual embedding dimensions are NOT clinically "
            "interpretable — they are opaque encoder features consumed by "
            "the frozen agent, not biomarkers.")
        note.setProperty("class", "faint")
        note.setWordWrap(True)
        layout.addWidget(note)
        layout.addStretch(1)
        return widget

    def _build_state_tab(self, stage: StageInfo) -> QWidget:
        widget, layout = self._stage_shell(stage)
        self._state_text_label = QLabel(
            state_composition_text(self._current_model_card()))
        self._state_text_label.setProperty("class", "mono")
        self._state_text_label.setWordWrap(True)
        layout.addWidget(self._state_text_label)
        layout.addStretch(1)
        return widget

    def _build_generic_tab(self, stage: StageInfo) -> QWidget:
        widget, layout = self._stage_shell(stage)
        layout.addStretch(1)
        return widget

    # ---------------------------------------------------------------- hooks
    def set_controller(self, controller: Any) -> None:
        super().set_controller(controller)
        if controller is not None and hasattr(controller, "volume_changed"):
            controller.volume_changed.connect(self._on_volume_changed)
        if controller is not None and hasattr(controller, "model_changed"):
            controller.model_changed.connect(self._on_model_changed)

    def _current_model_card(self) -> Optional[Any]:
        controller = self.controller
        if controller is None:
            return None
        current = getattr(controller, "current_model", None)
        return current() if callable(current) else current

    def _on_model_changed(self, _card: Any) -> None:
        """Re-phrase the state-vector tab for the newly selected system."""
        label = getattr(self, "_state_text_label", None)
        if label is not None:
            label.setText(state_composition_text(self._current_model_card()))

    def refresh(self) -> None:
        controller = self.controller
        if controller is None:
            return
        volume = controller.current_volume
        if volume is None:
            self._volume = None
            self.canvas.clear()
            self.body_stack.setCurrentIndex(_STACK_EMPTY)
            return
        if self._volume is None \
                or volume.volume_id != self._volume.volume_id \
                or volume.dataset_id != self._volume.dataset_id:
            self._load_volume(volume)

    def on_show(self) -> None:
        self.refresh()

    def _on_volume_changed(self, volume: Optional[VolumeInfo]) -> None:
        if volume is None:  # selection cleared (dataset switch)
            self.refresh()
            return
        self._load_volume(volume)

    # ------------------------------------------------------------- loading
    def _start_worker(self, fn, on_result, on_error) -> Worker:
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

    def _load_volume(self, volume: VolumeInfo) -> None:
        """Fetch stages/burden/embedding off the GUI thread, then show."""
        self._volume = volume
        self._index = 0
        self._slice_cache.clear()
        self.canvas.clear()
        self.body_stack.setCurrentIndex(_STACK_LOADING)
        services = self.controller.services
        dataset_id, volume_id = volume.dataset_id, volume.volume_id

        def fetch() -> dict:
            payload: dict = {"dataset_id": dataset_id, "volume_id": volume_id}
            payload["stages"] = services.get_stages(dataset_id, volume_id)
            try:
                payload["burden"] = services.get_burden_profile(
                    dataset_id, volume_id)
            except Exception:
                payload["burden"] = None
            try:
                payload["embedding"] = services.get_embedding(
                    dataset_id, volume_id)
                payload["embedding_error"] = ""
            except Exception as exc:
                payload["embedding"] = None
                payload["embedding_error"] = str(exc)
            return payload

        self._start_worker(fetch, self._on_context_loaded,
                           self._on_load_failed)

    def _on_load_failed(self, message: str) -> None:
        self.error_state.set_message(message)
        self.body_stack.setCurrentIndex(_STACK_ERROR)

    def _on_context_loaded(self, payload: dict) -> None:
        volume = self._volume
        if volume is None \
                or payload.get("volume_id") != volume.volume_id \
                or payload.get("dataset_id") != volume.dataset_id:
            return  # stale result for a volume no longer selected
        self._stages = list(payload["stages"])
        self._build_stage_tabs()

        burden = payload["burden"]
        self.strip.set_volume(volume.n_slices)
        self.strip.set_burden(burden)
        if hasattr(self, "burden_plot"):
            self.burden_plot.set_profile(burden)

        embedding = payload["embedding"]
        if hasattr(self, "embedding_stats"):
            if embedding is None:
                reason = payload["embedding_error"] or \
                    "no frozen embeddings for this dataset"
                self.embedding_stats.setText(
                    f"Embeddings unavailable:\n{reason}")
            else:
                arr = np.asarray(embedding)
                self.embedding_stats.setText(
                    f"shape {tuple(arr.shape)} · dtype {arr.dtype}\n"
                    f"min {float(arr.min()):.4f} · max {float(arr.max()):.4f}\n"
                    f"mean {float(arr.mean()):.4f} · std {float(arr.std()):.4f}")

        # Ground truth (evaluation-only).
        if volume.label is not None:
            name = LABEL_NAMES.get(volume.label, str(volume.label))
            self.truth_label.setText(
                f"{name} (label {volume.label}) · disease "
                f"{volume.disease or '—'}")
        else:
            self.truth_label.setText(
                "Unlabeled volume — no diagnostic ground truth available.")

        # Provenance line: where this data comes from, stated up front.
        dataset = getattr(self.controller, "current_dataset", None) \
            if self.controller is not None else None
        origin = getattr(dataset, "origin", None) or volume.split
        if getattr(dataset, "is_builtin", False):
            self.provenance_label.setText(
                f"Provenance: {getattr(dataset, 'name', volume.dataset_id)} "
                f"({origin}) — frozen research cohort; the sealed TEST "
                "split is never exposed. Research prototype data.")
        else:
            self.provenance_label.setText(
                f"Provenance: external dataset {volume.dataset_id} "
                f"({origin}) — new experimental work, never part of the "
                "frozen cohort. Research prototype data.")

        # Navigation ranges.
        self._updating = True
        try:
            n = max(1, volume.n_slices)
            self.slice_slider.setRange(0, n - 1)
            self.slice_spin.setRange(1, n)
            self.slice_spin.setSuffix(f" / {volume.n_slices}")
        finally:
            self._updating = False

        self.body_stack.setCurrentIndex(_STACK_CONTENT)
        self.seek(volume.n_slices // 2 if volume.n_slices else 0)

    # ------------------------------------------------------------ navigation
    def seek(self, index: int) -> None:
        """Move the browsing position to slice ``index`` (0-based)."""
        volume = self._volume
        if volume is None or volume.n_slices <= 0:
            return
        index = int(min(max(index, 0), volume.n_slices - 1))
        self._index = index

        self._updating = True
        try:
            self.slice_slider.setValue(index)
            self.slice_spin.setValue(index + 1)
        finally:
            self._updating = False

        self.strip.set_current(index)
        if hasattr(self, "burden_plot"):
            self.burden_plot.set_current(index)
        self.canvas.set_caption(f"B-scan {index + 1} / {volume.n_slices}")

        cached = self._slice_cache.get(index)
        if cached is not None:
            self._slice_cache.move_to_end(index)
            self._apply_slice(index, cached[0], cached[1])
            return

        services = self.controller.services
        dataset_id, volume_id = volume.dataset_id, volume.volume_id

        def fetch() -> tuple:
            img = services.get_bscan(dataset_id, volume_id, index)
            mask = None
            try:
                mask = services.get_mask(dataset_id, volume_id, index)
            except Exception:
                mask = None
            return volume_id, index, np.asarray(img), mask

        self._start_worker(fetch, self._on_slice_loaded,
                           self._on_load_failed)

    def _on_slice_loaded(self, payload: tuple) -> None:
        volume_id, index, img, mask = payload
        # Discard late results from a previously viewed volume: they must
        # neither paint nor enter the (already cleared) cache.
        if self._volume is None or self._volume.volume_id != volume_id:
            return
        self._slice_cache[index] = (img, mask)
        while len(self._slice_cache) > _SLICE_CACHE_SIZE:
            self._slice_cache.popitem(last=False)
        if index == self._index:
            self._apply_slice(index, img, mask)

    def _apply_slice(self, index: int, img: np.ndarray,
                     mask: Optional[np.ndarray]) -> None:
        self.canvas.set_image(img)
        visible = bool(getattr(self, "mask_toggle", None)
                       and self.mask_toggle.isChecked())
        self.canvas.set_mask(mask, visible=visible and mask is not None)

    def _on_mask_toggled(self, checked: bool) -> None:
        cached = self._slice_cache.get(self._index)
        if cached is not None:
            self.canvas.set_mask(cached[1], visible=checked
                                 and cached[1] is not None)

    def _on_slider_changed(self, value: int) -> None:
        if not self._updating:
            self.seek(value)

    def _on_spin_changed(self, value: int) -> None:
        if not self._updating:
            self.seek(value - 1)

    def keyPressEvent(self, event) -> None:  # noqa: N802 - Qt override
        """Left/Right arrows step through the volume."""
        if self._volume is not None:
            if event.key() == Qt.Key.Key_Left:
                self.seek(self._index - 1)
                return
            if event.key() == Qt.Key.Key_Right:
                self.seek(self._index + 1)
                return
        super().keyPressEvent(event)
