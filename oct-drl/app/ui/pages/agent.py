"""Agent Lab page: live greedy-episode control, playback and decision log.

The centerpiece of the desktop prototype. One frozen model from one of
the two model systems (V2.1 Final — M1 by default, or the historical V2
Frozen reference) runs ONE greedy episode on the currently selected
volume; the UI streams every :class:`TrajectoryStep` live, then offers
step-by-step playback over the recorded trajectory.

Scientific-honesty rules honored here:

- The model selector groups the two systems — "V2.1 Final (M1)" (default)
  and "V2 Frozen (historical)" — with an honest metric caption per system.
  Seeds within one system are *frozen replicates of equal status*; no
  "best" language anywhere.
- VISITED (every position navigated to) and SELECTED (committed evidence)
  are distinct everywhere; a position that is both gets a two-layer
  indicator; the ScanStrip legend stays visible during runs.
- Q-values and the step score are agent-internal and live together in the
  collapsible "Agent internals" section; reward components are
  training-signal context only (surfaced on the Results page).
- All user-visible positions are 1-based (B-scan 5 / 512), matching the
  Volume Viewer; internal indices stay 0-based.
- A persistent note states this is a research prototype running frozen
  models, inference only — not for clinical diagnostic use.

Episode hand-off: on completion the result is stored on the shared
controller as ``controller.last_episode`` (declared on ``AppController``;
ResultsPage reads it back defensively via ``getattr``). When the main
window exposes ``show_page(key)`` the page jumps to Results; otherwise the
page stays put.
"""

from __future__ import annotations

import logging
from typing import Any, Optional, Sequence

from PySide6.QtCore import QRectF, Qt, QTimer, QSize
from PySide6.QtGui import QColor, QFont, QPainter
from PySide6.QtWidgets import (
    QComboBox, QFrame, QHBoxLayout, QHeaderView, QLabel, QPushButton,
    QScrollArea, QSlider, QSpinBox, QStackedLayout, QTableWidget,
    QTableWidgetItem, QVBoxLayout, QWidget,
)

from app.core.schemas import EpisodeResult, TrajectoryStep
from app.ui.controllers import Worker
from app.ui.model_meta import (
    DISCLAIMER_TEXT, action_names_of, episode_summary_text, group_cards,
    system_group_label, system_label, system_metric_caption, system_of,
)
from app.ui.pages.base import PageBase
from app.ui.theme import COLORS, FONTS, METRICS
from app.ui.widgets import (
    EmptyState, ErrorState, InfoBadge, OctCanvas, ScanStrip,
    TrajectoryTimeline,
)

_LOG = logging.getLogger(__name__)

#: Playback tick at 1x speed (ms); the speed combo scales this interval.
_BASE_TICK_MS = 500
_SPEEDS = (("0.5×", 0.5), ("1×", 1.0), ("2×", 2.0), ("4×", 4.0))

#: Decision-log rendering cap — the newest rows are kept when exceeded.
_LOG_MAX_ROWS = 500

_ACTION_CHIP_KIND = {"SELECT": "warn", "STOP": "danger"}


def _card(parent: Optional[QWidget] = None) -> QFrame:
    frame = QFrame(parent)
    frame.setProperty("class", "card")
    return frame


def _card_layout(card: QFrame) -> QVBoxLayout:
    layout = QVBoxLayout(card)
    pad = METRICS["card_pad"]
    layout.setContentsMargins(pad, pad, pad, pad)
    layout.setSpacing(8)
    return layout


def _current(controller: Any, name: str) -> Any:
    """Read a current_* selection attribute (property on AppController,
    possibly a plain method on test stubs)."""
    value = getattr(controller, name, None)
    return value() if callable(value) else value


def _hex_rgba(hex_color: str, alpha: int) -> QColor:
    color = QColor(hex_color)
    color.setAlpha(alpha)
    return color


class QValueBars(QWidget):
    """Mini bar chart of the Q-values the agent saw at one step.

    Horizontal signed bars around a central zero axis, one per action;
    the greedily chosen action is highlighted in accent. Labels come from
    the selected model card / episode result at runtime via
    :meth:`set_labels` — never from a module-level constant. These are
    agent-internal values (frozen Q-network outputs) — display only.
    """

    _ROW_H = 19
    _PAD = 8
    _NAME_W = 56
    _VAL_W = 62

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._q: Optional[tuple] = None
        self._chosen: Optional[int] = None
        self._labels: tuple[str, ...] = tuple(f"A{i}" for i in range(8))
        self.setMinimumHeight(self._content_height())

    def _content_height(self) -> int:
        return 2 * self._PAD + len(self._labels) * self._ROW_H

    def set_labels(self, labels: Sequence[str]) -> None:
        """Set the per-action labels (e.g. from ``ModelCard.action_names``)."""
        labels = tuple(str(label) for label in labels)
        if not labels or labels == self._labels:
            return
        self._labels = labels
        if self._chosen is not None and self._chosen >= len(labels):
            self._chosen = None
        self.setMinimumHeight(self._content_height())
        self.updateGeometry()
        self.update()

    def labels(self) -> tuple[str, ...]:
        return self._labels

    def set_q_values(self, q_values: Optional[Sequence[float]],
                     chosen: Optional[int]) -> None:
        """Show one Q-value vector; ``chosen`` is the argmax action index."""
        self._q = tuple(float(v) for v in q_values) if q_values else None
        self._chosen = chosen if chosen in range(len(self._labels)) else None
        self.update()

    def clear(self) -> None:
        self._q = None
        self._chosen = None
        self.update()

    def sizeHint(self) -> QSize:
        return QSize(280, self._content_height())

    def paintEvent(self, event) -> None:  # noqa: N802 - Qt override
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        painter.fillRect(self.rect(), QColor(COLORS["surface"]))
        font = QFont(FONTS["family"], FONTS["size_small"])
        painter.setFont(font)
        fm = painter.fontMetrics()

        if not self._q:
            painter.setPen(QColor(COLORS["text_faint"]))
            painter.drawText(self.rect(), Qt.AlignCenter,
                             "No Q-values yet — run an episode")
            painter.end()
            return

        max_abs = max(1e-9, max(abs(v) for v in self._q))
        bar_left = self._PAD + self._NAME_W
        bar_right = self.width() - self._PAD - self._VAL_W
        bar_w = max(10.0, bar_right - bar_left)
        axis_x = bar_left + bar_w / 2.0
        half = bar_w / 2.0 - 2.0

        # zero axis
        painter.setPen(QColor(COLORS["border_strong"]))
        painter.drawLine(int(axis_x), self._PAD - 2,
                         int(axis_x), self.height() - self._PAD + 2)

        for i, name in enumerate(self._labels):
            value = self._q[i] if i < len(self._q) else 0.0
            y = self._PAD + i * self._ROW_H
            row_mid = y + self._ROW_H / 2.0
            chosen = i == self._chosen

            painter.setPen(QColor(COLORS["accent"] if chosen
                                  else COLORS["text_dim"]))
            name_font = QFont(font)
            if chosen:
                name_font.setWeight(QFont.DemiBold)
            painter.setFont(name_font)
            painter.drawText(QRectF(self._PAD, y, self._NAME_W - 6,
                                    self._ROW_H),
                             Qt.AlignRight | Qt.AlignVCenter, name)
            painter.setFont(font)

            length = value / max_abs * half
            color = QColor(COLORS["accent"] if chosen
                           else COLORS["accent_dim"])
            painter.setPen(Qt.NoPen)
            painter.setBrush(color)
            x0 = min(axis_x, axis_x + length)
            painter.drawRect(QRectF(x0, y + 4, abs(length),
                                    self._ROW_H - 8))

            painter.setPen(QColor(COLORS["text_dim"]))
            painter.drawText(QRectF(bar_right + 4, y, self._VAL_W - 4,
                                    self._ROW_H),
                             Qt.AlignRight | Qt.AlignVCenter,
                             f"{value:+.3f}")
        painter.end()


class AgentPage(PageBase):
    """Agent Lab: run configuration, live episode view, playback, log."""

    title = "Agent Lab"

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._steps: list[TrajectoryStep] = []
        self._visited: list[int] = []
        self._visited_set: set[int] = set()
        self._selected: list[int] = []
        self._result: Optional[EpisodeResult] = None
        self._running = False
        self._play_index = -1
        self._volume_key: Optional[str] = None
        self._bscan_worker: Optional[Worker] = None
        self._connected_controller: Optional[Any] = None

        self._play_timer = QTimer(self)
        self._play_timer.timeout.connect(self._advance)
        # (volume_id, position, caption) awaiting its B-scan delivery; the
        # caption is painted only when the image actually arrives.
        self._pending_caption: Optional[tuple] = None

        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(METRICS["gap"])

        # ------------------------------------------------------------ header
        header = QHBoxLayout()
        title_col = QVBoxLayout()
        title = QLabel("Agent Lab")
        title.setProperty("class", "h1")
        title_col.addWidget(title)
        subtitle = QLabel(
            "Run one greedy episode of a frozen model on the selected "
            "volume and replay every decision."
        )
        subtitle.setProperty("class", "dim")
        title_col.addWidget(subtitle)
        header.addLayout(title_col, 1)
        note_col = QVBoxLayout()
        note = QLabel("Research prototype — frozen models · inference only")
        note.setProperty("class", "faint")
        note.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        note_col.addWidget(note)
        disclaimer = QLabel(DISCLAIMER_TEXT)
        disclaimer.setProperty("class", "faint")
        disclaimer.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        note_col.addWidget(disclaimer)
        header.addLayout(note_col)
        root.addLayout(header)

        # ------------------------------------------------------------- stack
        self._stack = QStackedLayout()
        root.addLayout(self._stack, 1)

        self._empty_state = EmptyState(
            "▦", "No volume selected",
            "Select a dataset volume on the Dataset page, then return here "
            "to run a frozen model.")
        self._stack.addWidget(self._empty_state)

        self._error_state = ErrorState("Episode failed", "")
        self._stack.addWidget(self._error_state)

        self._content = self._build_content()
        self._stack.addWidget(self._content)
        self._stack.setCurrentWidget(self._empty_state)

    # ------------------------------------------------------------- UI build
    def _build_content(self) -> QWidget:
        content = QWidget()
        layout = QHBoxLayout(content)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(METRICS["gap"])

        # left column: canvas, strip, timeline, playback
        left = QVBoxLayout()
        left.setSpacing(METRICS["gap"])

        canvas_card = _card()
        canvas_layout = _card_layout(canvas_card)
        canvas_head = QHBoxLayout()
        canvas_title = QLabel("Current B-scan")
        canvas_title.setProperty("class", "h2")
        canvas_head.addWidget(canvas_title)
        canvas_head.addStretch(1)
        canvas_head.addWidget(InfoBadge.agent_visible())
        canvas_layout.addLayout(canvas_head)
        self.canvas = OctCanvas()
        canvas_layout.addWidget(self.canvas, 1)
        left.addWidget(canvas_card, 1)

        strip_card = _card()
        strip_layout = _card_layout(strip_card)
        strip_head = QHBoxLayout()
        strip_title = QLabel("Volume Positions — visited ≠ selected")
        strip_title.setProperty("class", "h2")
        strip_head.addWidget(strip_title)
        strip_head.addStretch(1)
        for hex_color, label in ScanStrip.legend_items():
            swatch = QLabel(
                f'<span style="color:{hex_color}">■</span> {label}')
            strip_head.addWidget(swatch)
        self._burden_badge = InfoBadge.eval_only()
        self._burden_badge.setToolTip(
            "The amber heat band is the frozen lesion-burden profile — "
            "evaluation-only context, never shown to the agent.")
        self._burden_badge.hide()
        strip_head.addWidget(self._burden_badge)
        strip_layout.addLayout(strip_head)
        self.strip = ScanStrip()
        self.strip.indexClicked.connect(self._on_strip_clicked)
        strip_layout.addWidget(self.strip)
        left.addWidget(strip_card)

        timeline_card = _card()
        timeline_layout = _card_layout(timeline_card)
        timeline_title = QLabel("Decision Timeline — click a step to seek")
        timeline_title.setProperty("class", "h2")
        timeline_layout.addWidget(timeline_title)
        self.timeline = TrajectoryTimeline()
        self.timeline.stepActivated.connect(self.seek)
        timeline_layout.addWidget(self.timeline)

        playback = QHBoxLayout()
        playback.setSpacing(6)
        self.prev_button = QPushButton("◀ Prev")
        self.prev_button.clicked.connect(self.step_prev)
        playback.addWidget(self.prev_button)
        self.play_button = QPushButton("▶ Play")
        self.play_button.clicked.connect(self.toggle_play)
        playback.addWidget(self.play_button)
        self.next_button = QPushButton("Next ▶")
        self.next_button.clicked.connect(self.step_next)
        playback.addWidget(self.next_button)
        self.step_slider = QSlider(Qt.Horizontal)
        self.step_slider.setRange(0, 0)
        self.step_slider.valueChanged.connect(self._on_slider)
        playback.addWidget(self.step_slider, 1)
        self.speed_combo = QComboBox()
        for label, _factor in _SPEEDS:
            self.speed_combo.addItem(label)
        self.speed_combo.setCurrentIndex(1)
        self.speed_combo.currentIndexChanged.connect(self._on_speed_changed)
        playback.addWidget(self.speed_combo)
        timeline_layout.addLayout(playback)
        left.addWidget(timeline_card)

        layout.addLayout(left, 1)

        # right column (scrollable): config, status, internals, log
        right_scroll = QScrollArea()
        right_scroll.setWidgetResizable(True)
        right_scroll.setFrameShape(QFrame.NoFrame)
        right_scroll.setStyleSheet("background: transparent;")
        right_scroll.viewport().setStyleSheet("background: transparent;")
        right_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        # Minimum-width column (never fixed) so smaller windows don't clip.
        right_scroll.setMinimumWidth(320)
        right_scroll.setMaximumWidth(420)
        right = QWidget()
        right_layout = QVBoxLayout(right)
        right_layout.setContentsMargins(0, 0, 4, 0)
        right_layout.setSpacing(METRICS["gap"])
        right_layout.addWidget(self._build_config_card())
        right_layout.addWidget(self._build_status_card())
        right_layout.addWidget(self._build_internals_card())
        right_layout.addWidget(self._build_log_card(), 1)
        right_scroll.setWidget(right)
        layout.addWidget(right_scroll)
        return content

    def _build_config_card(self) -> QFrame:
        card = _card()
        layout = _card_layout(card)
        head = QLabel("Run Configuration")
        head.setProperty("class", "h2")
        layout.addWidget(head)

        self.dataset_label = self._readout_row(layout, "Dataset")
        self.volume_label = self._readout_row(layout, "Volume")

        model_caption = QLabel("Frozen model (grouped by system)")
        model_caption.setProperty("class", "dim")
        layout.addWidget(model_caption)
        self.model_combo = QComboBox()
        self.model_combo.currentIndexChanged.connect(self._on_model_combo)
        layout.addWidget(self.model_combo)
        self.system_caption = QLabel("—")
        self.system_caption.setProperty("class", "faint")
        self.system_caption.setWordWrap(True)
        layout.addWidget(self.system_caption)
        equal = QLabel("Seeds within one system are frozen replicates of "
                       "equal status (no ranking, none is preferred).")
        equal.setProperty("class", "faint")
        equal.setWordWrap(True)
        layout.addWidget(equal)
        self.model_detail = QLabel("—")
        self.model_detail.setProperty("class", "mono")
        self.model_detail.setStyleSheet(
            f"color: {COLORS['text_dim']}; font-size: {FONTS['size_small']}pt;")
        self.model_detail.setWordWrap(True)
        layout.addWidget(self.model_detail)

        start_row = QHBoxLayout()
        start_caption = QLabel("Start B-scan (1-based)")
        start_caption.setProperty("class", "dim")
        start_row.addWidget(start_caption)
        self.start_spin = QSpinBox()
        self.start_spin.setRange(1, 1)
        start_row.addWidget(self.start_spin, 1)
        self.center_button = QPushButton("Center")
        self.center_button.clicked.connect(self._reset_start_center)
        start_row.addWidget(self.center_button)
        layout.addLayout(start_row)
        default_note = QLabel("Default start: N//2 (application default, "
                              "not a scientific schedule). Positions are "
                              "shown 1-based.")
        default_note.setProperty("class", "faint")
        default_note.setWordWrap(True)
        layout.addWidget(default_note)

        run_row = QHBoxLayout()
        self.run_button = QPushButton("▶ Run Episode")
        self.run_button.setProperty("class", "primary")
        self.run_button.clicked.connect(self.start_run)
        run_row.addWidget(self.run_button, 1)
        self.stop_button = QPushButton("■ Stop")
        self.stop_button.setEnabled(False)
        self.stop_button.clicked.connect(self.stop_run)
        run_row.addWidget(self.stop_button)
        layout.addLayout(run_row)
        return card

    def _build_status_card(self) -> QFrame:
        card = _card()
        layout = _card_layout(card)
        head_row = QHBoxLayout()
        head = QLabel("Live Status")
        head.setProperty("class", "h2")
        head_row.addWidget(head)
        head_row.addStretch(1)
        self.state_badge = InfoBadge("Idle", kind="neutral")
        head_row.addWidget(self.state_badge)
        layout.addLayout(head_row)

        self.status_step = self._readout_row(layout, "Step t")
        action_row = QHBoxLayout()
        action_caption = QLabel("Action")
        action_caption.setProperty("class", "dim")
        action_row.addWidget(action_caption)
        action_row.addStretch(1)
        self.status_action = InfoBadge("—", kind="neutral")
        action_row.addWidget(self.status_action)
        layout.addLayout(action_row)
        self.status_pos = self._readout_row(layout, "Position (1-based)")
        self.status_term = self._readout_row(layout, "Termination")

        self.summary_label = QLabel(
            "No episode yet — the plain-language summary appears here.")
        self.summary_label.setProperty("class", "dim")
        self.summary_label.setWordWrap(True)
        layout.addWidget(self.summary_label)
        return card

    def _build_internals_card(self) -> QFrame:
        """Collapsible agent-internals section: step score + Q-values."""
        card = _card()
        layout = _card_layout(card)
        # A QPushButton (not QToolButton): QToolButtons would pollute the
        # shell's sidebar nav-button enumeration.
        self.internals_toggle = QPushButton("▾ Agent internals")
        self.internals_toggle.setCheckable(True)
        self.internals_toggle.setChecked(True)
        self.internals_toggle.setStyleSheet(
            f"border: none; font-size: {FONTS['size_h2']}pt; "
            "font-weight: 600; text-align: left; padding: 0px;")
        self.internals_toggle.toggled.connect(self._on_internals_toggled)
        layout.addWidget(self.internals_toggle)

        self.internals_body = QWidget()
        body = QVBoxLayout(self.internals_body)
        body.setContentsMargins(0, 0, 0, 0)
        body.setSpacing(8)
        self.status_reward = self._readout_row(body,
                                               "Step score (agent-internal)")
        q_head = QLabel("Q-values (current step)")
        q_head.setProperty("class", "dim")
        body.addWidget(q_head)
        self.qbars = QValueBars()
        body.addWidget(self.qbars)
        note = QLabel("Agent-internal values — frozen Q-network outputs, "
                      "greedy argmax highlighted. Not a clinical quantity.")
        note.setProperty("class", "faint")
        note.setWordWrap(True)
        body.addWidget(note)
        layout.addWidget(self.internals_body)
        return card

    def _on_internals_toggled(self, checked: bool) -> None:
        self.internals_body.setVisible(checked)
        self.internals_toggle.setText(
            "▾ Agent internals" if checked else "▸ Agent internals")

    def _build_log_card(self) -> QFrame:
        card = _card()
        layout = _card_layout(card)
        head = QLabel("Decision Log")
        head.setProperty("class", "h2")
        layout.addWidget(head)
        self.log = QTableWidget(0, 5)
        self.log.setHorizontalHeaderLabels(
            ["t", "action", "pos", "score", "note"])
        self.log.verticalHeader().setVisible(False)
        self.log.setEditTriggers(QTableWidget.NoEditTriggers)
        self.log.setSelectionMode(QTableWidget.NoSelection)
        self.log.setAlternatingRowColors(True)
        self.log.horizontalHeader().setSectionResizeMode(
            4, QHeaderView.Stretch)
        self.log.setMinimumHeight(180)
        layout.addWidget(self.log)
        self.log_cap_note = QLabel(
            f"Showing the latest {_LOG_MAX_ROWS} steps.")
        self.log_cap_note.setProperty("class", "faint")
        self.log_cap_note.hide()
        layout.addWidget(self.log_cap_note)
        return card

    @staticmethod
    def _readout_row(layout: QVBoxLayout, caption: str) -> QLabel:
        row = QHBoxLayout()
        cap = QLabel(caption)
        cap.setProperty("class", "dim")
        row.addWidget(cap)
        row.addStretch(1)
        value = QLabel("—")
        row.addWidget(value)
        layout.addLayout(row)
        return value

    # ------------------------------------------------------- controller glue
    def set_controller(self, controller: Any) -> None:
        super().set_controller(controller)
        if controller is None or controller is self._connected_controller:
            return
        self._connected_controller = controller
        controller.episode_step.connect(self._on_episode_step)
        controller.episode_done.connect(self._on_episode_done)
        controller.episode_error.connect(self._on_episode_error)
        cancelled = getattr(controller, "episode_cancelled", None)
        if cancelled is not None:
            cancelled.connect(self._on_episode_cancelled)
        for signal in ("dataset_changed", "volume_changed", "model_changed"):
            sig = getattr(controller, signal, None)
            if sig is not None:
                sig.connect(self.refresh)

    # -------------------------------------------------------------- refresh
    def refresh(self) -> None:
        """Re-pull selection state from the controller into the widgets."""
        controller = self.controller
        if controller is None:
            self._stack.setCurrentWidget(self._empty_state)
            return
        volume = _current(controller, "current_volume")
        if volume is None:
            self.dataset_label.setText("—")
            self.volume_label.setText("—")
            self._stack.setCurrentWidget(self._empty_state)
            return

        dataset = _current(controller, "current_dataset")
        self.dataset_label.setText(
            f"{dataset.name} ({dataset.dataset_id})" if dataset else
            getattr(volume, "dataset_id", "—"))
        self.volume_label.setText(
            f"{volume.volume_id} · depth {volume.n_slices}")
        self._stack.setCurrentWidget(self._content)

        key = f"{volume.dataset_id}/{volume.volume_id}"
        if key != self._volume_key:
            self._volume_key = key
            self._reset_episode_view()
            self.strip.set_volume(volume.n_slices)
            self.start_spin.setRange(1, max(1, volume.n_slices))
            self.start_spin.setValue(volume.n_slices // 2 + 1)
            self._load_burden()

        self._reload_models()

    def on_show(self) -> None:
        self.refresh()

    def _reload_models(self) -> None:
        controller = self.controller
        if controller is None:
            return
        try:
            cards = controller.models()
        except Exception:
            cards = []
        wanted = None
        current = _current(controller, "current_model")
        if current is not None:
            wanted = current.model_id
        if wanted is None:
            wanted = self.model_combo.currentData()
        self.model_combo.blockSignals(True)
        self.model_combo.clear()
        # Two clearly labelled groups; V2.1 is the default family.
        for system, system_cards in group_cards(cards):
            self.model_combo.addItem(
                f"── {system_group_label(system)} — "
                f"{len(system_cards)} seeds ──")
            header = self.model_combo.model().item(
                self.model_combo.count() - 1)
            if header is not None:
                header.setEnabled(False)
            for card in system_cards:
                self.model_combo.addItem(
                    f"{card.model_id} — frozen replicate (seed "
                    f"{card.training_seed})", userData=card.model_id)
        index = self.model_combo.findData(wanted) if wanted else -1
        if index < 0:
            index = self._first_model_index()
        self.model_combo.setCurrentIndex(index)
        self.model_combo.blockSignals(False)
        self._on_model_combo(self.model_combo.currentIndex())

    def _first_model_index(self) -> int:
        """First enabled combo row (skipping group headers)."""
        for i in range(self.model_combo.count()):
            if self.model_combo.itemData(i):
                return i
        return 0

    def _card_for(self, model_id: Optional[str]) -> Optional[Any]:
        controller = self.controller
        if controller is None or not model_id:
            return None
        try:
            for candidate in controller.models():
                if candidate.model_id == model_id:
                    return candidate
        except Exception:
            return None
        return None

    def _on_model_combo(self, index: int) -> None:
        controller = self.controller
        model_id = self.model_combo.itemData(index)
        if model_id is None:
            return  # a disabled group header can never be a selection
        card = self._card_for(model_id)
        if card is None:
            self.model_detail.setText("—")
            self.system_caption.setText("—")
            return
        system = system_of(card)
        self.system_caption.setText(
            f"{system_label(system)} — {system_metric_caption(system)}")
        sha = card.checkpoint_sha256
        self.model_detail.setText(
            f"{card.model_id} · seed {card.training_seed} · "
            f"checkpoint ep{card.checkpoint_episode} · "
            f"sha256 {sha[:12]}…")
        self.qbars.set_labels(action_names_of(card))
        try:
            if _current(controller, "current_model") is None or \
                    _current(controller, "current_model").model_id != model_id:
                controller.set_model(model_id)
        except Exception:
            pass

    def _load_burden(self) -> None:
        """Fetch the frozen burden profile off the GUI thread
        (evaluation-only strip band)."""
        controller = self.controller
        volume = _current(controller, "current_volume") if controller else None
        if controller is None or volume is None:
            return
        dataset_id, volume_id = volume.dataset_id, volume.volume_id

        def fetch() -> tuple:
            try:
                profile = controller.services.get_burden_profile(
                    dataset_id, volume_id)
            except Exception:
                profile = None
            return volume_id, profile

        worker = Worker(fetch, parent=self)
        worker.result.connect(self._on_burden_loaded)
        worker.start()

    def _on_burden_loaded(self, payload: tuple) -> None:
        volume_id, profile = payload
        volume = _current(self.controller, "current_volume") \
            if self.controller else None
        if volume is None or volume.volume_id != volume_id:
            return  # stale: volume changed while fetching
        self.strip.set_burden(profile)
        self._burden_badge.setVisible(profile is not None)

    def _reset_start_center(self) -> None:
        volume = _current(self.controller, "current_volume") if self.controller else None
        if volume is not None:
            self.start_spin.setValue(volume.n_slices // 2 + 1)

    # --------------------------------------------------------- episode run
    def start_run(self) -> None:
        """Launch one greedy episode via the controller (background thread)."""
        controller = self.controller
        if controller is None or self._running:
            return
        volume = _current(controller, "current_volume")
        model_id = self.model_combo.currentData()
        if volume is None:
            self._stack.setCurrentWidget(self._empty_state)
            return
        if not model_id:
            self._show_error("No model selected.",
                             "Pick one of the frozen models.")
            return
        dataset = _current(controller, "current_dataset")
        dataset_id = dataset.dataset_id if dataset else volume.dataset_id

        self._reset_episode_view()
        self._running = True
        self.run_button.setEnabled(False)
        self.stop_button.setEnabled(True)
        self.state_badge.set_text("Running…")
        self.state_badge.set_kind("warn")
        controller.start_episode(dataset_id, volume.volume_id, model_id,
                                 start_pos=int(self.start_spin.value()) - 1)

    def stop_run(self) -> None:
        """Cooperatively cancel the running episode."""
        controller = self.controller
        if controller is None or not self._running:
            return
        self.state_badge.set_text("Cancelling…")
        self.state_badge.set_kind("warn")
        controller.cancel_episode()

    def shutdown(self) -> None:
        """Stop playback, episode and fetch workers before app exit."""
        self._play_timer.stop()
        super().shutdown()
        worker = self._bscan_worker
        if worker is not None and worker.isRunning():
            worker.cancel()
            worker.wait(2000)

    def _reset_episode_view(self) -> None:
        self._play_timer.stop()
        self.play_button.setText("▶ Play")
        self._steps = []
        self._visited = []
        self._visited_set = set()
        self._selected = []
        self._result = None
        self._play_index = -1
        self._pending_caption = None
        self.canvas.clear()
        volume = _current(self.controller, "current_volume") if self.controller else None
        self.strip.set_volume(volume.n_slices if volume else 0)
        self.strip.set_start(self.start_spin.value() - 1 if volume else None)
        self.timeline.set_steps([])
        self.step_slider.setRange(0, 0)
        self.log.setRowCount(0)
        self.log_cap_note.hide()
        self.qbars.clear()
        for label in (self.status_step, self.status_pos, self.status_reward,
                      self.status_term):
            label.setText("—")
        self.status_action.set_text("—")
        self.status_action.set_kind("neutral")
        if self._running:
            self.summary_label.setText(
                "Episode running — the plain-language summary updates live.")
        else:
            self.summary_label.setText(
                "No episode yet — the plain-language summary appears here.")

    # ------------------------------------------------------- live callbacks
    def _on_episode_step(self, step: TrajectoryStep) -> None:
        self._steps.append(step)
        if step.position not in self._visited_set:
            self._visited_set.add(step.position)
            self._visited.append(step.position)
        if step.selected_new and step.position not in self._selected:
            self._selected.append(step.position)

        # live status (positions are shown 1-based)
        self.status_step.setText(str(step.t))
        self.status_action.set_text(step.action_name)
        self.status_action.set_kind(
            _ACTION_CHIP_KIND.get(step.action_name, "neutral"))
        self.status_pos.setText(str(step.position + 1))
        self.status_reward.setText(f"{step.reward:+.3f}")
        self.qbars.set_q_values(step.q_values, step.action)
        self._update_live_summary()

        # strip + timeline (cheap repaints; the canvas fetch is the
        # expensive part and self-throttles through the busy worker)
        self.strip.set_visited(self._visited)
        self.strip.set_selected(self._selected)
        self.strip.set_current(step.position)
        self.timeline.set_steps(self._steps)
        self.timeline.set_position(len(self._steps) - 1)
        self.step_slider.blockSignals(True)
        self.step_slider.setRange(0, len(self._steps) - 1)
        self.step_slider.setValue(len(self._steps) - 1)
        self.step_slider.blockSignals(False)

        self._append_log_row(step)
        self._set_canvas_for_position(step.position, step.t)

    def _update_live_summary(self) -> None:
        """One-line plain-language summary, refreshed on every step."""
        volume = _current(self.controller, "current_volume") \
            if self.controller else None
        n = volume.n_slices if volume else 0
        self.summary_label.setText(
            f"The agent has inspected {len(self._visited_set)} of {n} "
            f"scans and selected {len(self._selected)} so far.")

    def _append_log_row(self, step: TrajectoryStep) -> None:
        if self.log.rowCount() >= _LOG_MAX_ROWS:
            # Rendering cap: drop the oldest row (the full trajectory stays
            # in self._steps and on the timeline; nothing is lost).
            self.log.removeRow(0)
            self.log_cap_note.show()
        row = self.log.rowCount()
        self.log.insertRow(row)
        cells = (str(step.t), step.action_name, str(step.position + 1),
                 f"{step.reward:+.3f}", step.note or "")
        invalid = "invalid" in (step.note or "").lower()
        for col, text in enumerate(cells):
            item = QTableWidgetItem(text)
            if step.action_name == "SELECT":
                item.setBackground(_hex_rgba(COLORS["selected"], 48))
            elif step.action_name == "STOP":
                item.setBackground(_hex_rgba(COLORS["stop"], 48))
            if invalid:
                item.setForeground(QColor(COLORS["danger"]))
            self.log.setItem(row, col, item)
        self.log.scrollToBottom()

    def _on_episode_done(self, result: EpisodeResult) -> None:
        self._running = False
        self._result = result
        # Hand-off to the Results page (duck-typed; documented above).
        if self.controller is not None:
            self.controller.last_episode = result

        self.run_button.setEnabled(True)
        self.stop_button.setEnabled(False)
        self.state_badge.set_text("Done")
        self.state_badge.set_kind("ok")
        term = result.metrics.termination
        if result.metrics.invalid_stop:
            term += " · invalid STOP attempted"
        self.status_term.setText(term)
        # Action labels come from the result (the model that actually ran).
        self.qbars.set_labels(
            action_names_of(result, self._card_for(result.model.model_id)))
        self.summary_label.setText(episode_summary_text(result))
        self.strip.set_visited(list(result.visited_indices))
        self.strip.set_selected(list(result.selected_indices))
        self.strip.set_start(result.start_pos)
        self.strip.set_stop(result.metrics.stop_pos)
        self.step_slider.blockSignals(True)
        self.step_slider.setRange(0, max(0, len(self._steps) - 1))
        self.step_slider.blockSignals(False)
        if self._steps:
            self.seek(len(self._steps) - 1)

        show_page = getattr(self.window(), "show_page", None)
        if callable(show_page):
            show_page("results")

    def _on_episode_cancelled(self) -> None:
        """Dedicated cancellation path (no error-string matching)."""
        self._running = False
        self.run_button.setEnabled(True)
        self.stop_button.setEnabled(False)
        self.state_badge.set_text("Cancelled")
        self.state_badge.set_kind("neutral")
        self.status_term.setText("cancelled by user")
        self._stack.setCurrentWidget(self._content)

    def _on_episode_error(self, message: str) -> None:
        self._running = False
        self.run_button.setEnabled(True)
        self.stop_button.setEnabled(False)
        self.state_badge.set_text("Error")
        self.state_badge.set_kind("danger")
        self._show_error("Episode failed", message)

    def _show_error(self, title: str, message: str) -> None:
        self._error_state.set_message(message)
        self._stack.setCurrentWidget(self._error_state)

    # -------------------------------------------------------------- playback
    def seek(self, index: int) -> None:
        """Show trajectory step ``index`` on the canvas/strip/timeline."""
        if not self._steps:
            return
        index = max(0, min(index, len(self._steps) - 1))
        self._play_index = index
        step = self._steps[index]
        self.timeline.set_position(index)
        self.strip.set_current(step.position)
        self.step_slider.blockSignals(True)
        self.step_slider.setValue(index)
        self.step_slider.blockSignals(False)
        self.status_step.setText(str(step.t))
        self.status_action.set_text(step.action_name)
        self.status_action.set_kind(
            _ACTION_CHIP_KIND.get(step.action_name, "neutral"))
        self.status_pos.setText(str(step.position + 1))
        self.status_reward.setText(f"{step.reward:+.3f}")
        self.qbars.set_q_values(step.q_values, step.action)
        self._set_canvas_for_position(step.position, step.t)

    def _on_slider(self, value: int) -> None:
        if self._steps:
            # during a live run the slider follows; explicit drags seek too
            self.seek(value)

    def _on_strip_clicked(self, index: int) -> None:
        for i, step in enumerate(self._steps):
            if step.position == index:
                self.seek(i)
                return

    def toggle_play(self) -> None:
        if self._play_timer.isActive():
            self._play_timer.stop()
            self.play_button.setText("▶ Play")
            return
        if not self._steps:
            return
        if self._play_index >= len(self._steps) - 1:
            self.seek(0)
        self._apply_speed()
        self._play_timer.start()
        self.play_button.setText("⏸ Pause")

    def _on_speed_changed(self, _index: int) -> None:
        if self._play_timer.isActive():
            self._apply_speed()
            self._play_timer.start()

    def _apply_speed(self) -> None:
        _label, factor = _SPEEDS[self.speed_combo.currentIndex()]
        self._play_timer.setInterval(int(_BASE_TICK_MS / factor))

    def _advance(self) -> None:
        if self._play_index >= len(self._steps) - 1:
            self._play_timer.stop()
            self.play_button.setText("▶ Play")
            return
        self.seek(self._play_index + 1)

    def step_prev(self) -> None:
        self.seek(self._play_index - 1)

    def step_next(self) -> None:
        self.seek(self._play_index + 1)

    # ----------------------------------------------------------- B-scan I/O
    def _set_canvas_for_position(self, position: int, t: Optional[int]) -> None:
        """Queue a B-scan fetch; the caption is painted only when the
        image actually arrives (never ahead of it)."""
        volume = _current(self.controller, "current_volume") if self.controller else None
        n = volume.n_slices if volume else 0
        caption = f"B-scan {position + 1} / {n}"  # user-visible: 1-based
        if t is not None:
            caption += f" · t={t}"
        if volume:
            caption = f"{volume.volume_id} · " + caption
        self._pending_caption = (
            volume.volume_id if volume else None, int(position), caption)
        self._fetch_bscan(position)

    def _fetch_bscan(self, position: int) -> None:
        """Fetch one B-scan off the GUI thread (busy worker = throttle)."""
        controller = self.controller
        volume = _current(controller, "current_volume") if controller else None
        if controller is None or volume is None:
            return
        if self._bscan_worker is not None and self._bscan_worker.isRunning():
            return  # a fetch is in flight; skip this frame

        def fetch() -> tuple:
            img = controller.services.get_bscan(
                volume.dataset_id, volume.volume_id, int(position))
            return volume.volume_id, int(position), img

        worker = Worker(fetch, parent=self)
        worker.result.connect(self._on_bscan)
        worker.error.connect(self._on_bscan_error)
        self._bscan_worker = worker
        worker.start()

    def _on_bscan(self, payload: Any) -> None:
        try:
            volume_id, position, img = payload
            # Drop frames that no longer match the viewed volume/position
            # (late deliveries after seeking or switching volumes).
            volume = _current(self.controller, "current_volume") \
                if self.controller else None
            if volume is None or volume.volume_id != volume_id:
                return
            current_pos = self._steps[self._play_index].position \
                if 0 <= self._play_index < len(self._steps) else position
            pending = self._pending_caption
            if pending is not None:
                current_pos = pending[1]
            if position != current_pos:
                # A throttled (skipped) frame arrived; catch up with the
                # position the user is actually looking at.
                if pending is not None and pending[0] == volume_id:
                    self._fetch_bscan(pending[1])
                return
            self.canvas.set_image(img)
            if pending is not None and pending[0] == volume_id:
                # Caption only together with its image — never before.
                self.canvas.set_caption(pending[2])
        except Exception:
            _LOG.exception("failed to paint B-scan frame %r", payload)
            self.canvas.show_error(
                "B-scan could not be displayed (internal rendering error).")

    def _on_bscan_error(self, message: str) -> None:
        """Fetch failed: log it and show a clear canvas error state."""
        _LOG.error("B-scan fetch failed: %s", message)
        pending = self._pending_caption
        where = f" (B-scan {pending[1] + 1})" if pending is not None else ""
        self.canvas.show_error(f"B-scan could not be loaded{where}:\n"
                               f"{message}")
