"""Results page: per-episode analysis of one frozen greedy run.

Reads the most recent :class:`EpisodeResult` from the shared controller's
duck-typed ``last_episode`` attribute (written by
:class:`app.ui.pages.agent.AgentPage`; read defensively via ``getattr`` so
the page degrades to an empty state when no episode has run yet).

Scientific-honesty rules honored here:

- VISITED != SELECTED everywhere (strip, metric cards, gallery).
- Ground truth, lesion masks, burden and reward components are
  evaluation-only context and are badged as such; Q-values never appear
  here (agent-internal).
- Zero-select episodes render as "No diagnosis — no B-scan selected";
  a prediction is never fabricated; a prediction computed at the step
  limit (``Prediction.forced_at_truncation``) is spelled out in the
  plain-language summary.
- Seeds within one model system are equals; identity is shown as
  system / seed / checkpoint episode / short SHA-256, never as a ranking.
- All user-visible positions are 1-based, matching the rest of the app.
- Exports go only to a user-chosen directory, never into results/.
"""

from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Any, Optional

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QCheckBox, QFileDialog, QFrame, QHBoxLayout, QLabel,
    QProgressBar, QPushButton, QScrollArea, QStackedLayout, QTableWidget,
    QTableWidgetItem, QVBoxLayout, QWidget, QHeaderView,
)

from app.core.schemas import EpisodeResult
from app.ui.controllers import Worker
from app.ui.model_meta import (
    DISCLAIMER_TEXT, episode_summary_text, system_label, system_of,
)
from app.ui.pages.base import PageBase
from app.ui.theme import COLORS, METRICS
from app.ui.widgets import (
    EmptyState, ErrorState, InfoBadge, MetricCard, MetricGrid, OctCanvas,
    ScanStrip, TrajectoryTimeline,
)

_NO_DIAGNOSIS = "No diagnosis — no B-scan selected"
_COMPONENT_NOTE = ("Training-signal context (reward components, summed "
                   "over the trajectory) — not used at inference.")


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


def _load_evidence(services: Any, dataset_id: str, volume_id: str,
                   indices: tuple, with_mask: bool,
                   cached: Optional[dict] = None) -> list:
    """Fetch (index, bscan, mask) triples for the gallery (worker thread).

    ``cached`` maps index -> (img, mask): entries already held are reused
    instead of re-fetching the image.
    """
    out = []
    for i in indices:
        entry = cached.get(int(i)) if cached else None
        img = entry[0] if entry is not None else \
            services.get_bscan(dataset_id, volume_id, int(i))
        if with_mask:
            mask = services.get_mask(dataset_id, volume_id, int(i))
        else:
            mask = entry[1] if entry is not None else None
        out.append((int(i), img, mask))
    return out


class _Thumb(QFrame):
    """One selected-evidence thumbnail: small OctCanvas + index caption."""

    def __init__(self, index: int, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setProperty("class", "card")
        self.index = index
        layout = QVBoxLayout(self)
        layout.setContentsMargins(6, 6, 6, 6)
        layout.setSpacing(4)
        self.canvas = OctCanvas()
        self.canvas.setFixedSize(168, 168)
        layout.addWidget(self.canvas)
        caption = QLabel(f"B-scan {index + 1}")  # user-visible: 1-based
        caption.setAlignment(Qt.AlignCenter)
        caption.setProperty("class", "dim")
        layout.addWidget(caption)


class ResultsPage(PageBase):
    """Episode analysis: prediction, metrics, evidence, rewards, export."""

    title = "Results"

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._result: Optional[EpisodeResult] = None
        self._export_worker: Optional[Worker] = None
        self._evidence_worker: Optional[Worker] = None
        self._thumbs: list[_Thumb] = []
        # Thumbnail imagery cache, keyed by B-scan index; rebuilt only when
        # the episode's volume changes (mask toggles reuse it).
        self._evidence_cache: dict[int, tuple] = {}
        self._evidence_cache_key: Optional[str] = None

        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        self._stack = QStackedLayout()
        root.addLayout(self._stack)

        self._empty_state = EmptyState(
            "◔", "No episode yet",
            "Run a frozen greedy episode in the Agent Lab — the analysis "
            "appears here.")
        self._stack.addWidget(self._empty_state)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)
        scroll.setStyleSheet("background: transparent;")
        scroll.viewport().setStyleSheet("background: transparent;")
        self._content = self._build_content()
        scroll.setWidget(self._content)
        self._stack.addWidget(scroll)
        self._stack.setCurrentWidget(self._empty_state)

    # ------------------------------------------------------------- UI build
    def _build_content(self) -> QWidget:
        content = QWidget()
        layout = QVBoxLayout(content)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(METRICS["gap"])

        # header / identity
        head_card = _card()
        head = _card_layout(head_card)
        head_row = QHBoxLayout()
        title = QLabel("Episode Results")
        title.setProperty("class", "h1")
        head_row.addWidget(title)
        head_row.addStretch(1)
        note_col = QVBoxLayout()
        note = QLabel("Research prototype — frozen models · inference only")
        note.setProperty("class", "faint")
        note.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        note_col.addWidget(note)
        disclaimer = QLabel(DISCLAIMER_TEXT)
        disclaimer.setProperty("class", "faint")
        disclaimer.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        note_col.addWidget(disclaimer)
        head_row.addLayout(note_col)
        head.addLayout(head_row)
        self.identity_label = QLabel("—")
        self.identity_label.setProperty("class", "h2")
        head.addWidget(self.identity_label)
        self.identity_detail = QLabel("—")
        self.identity_detail.setProperty("class", "mono")
        self.identity_detail.setStyleSheet(f"color: {COLORS['text_dim']};")
        head.addWidget(self.identity_detail)
        self.summary_label = QLabel("—")
        self.summary_label.setProperty("class", "dim")
        self.summary_label.setWordWrap(True)
        head.addWidget(self.summary_label)
        layout.addWidget(head_card)

        layout.addWidget(self._build_prediction_card())
        layout.addWidget(self._build_metrics_card())
        layout.addWidget(self._build_evidence_card())
        layout.addWidget(self._build_summary_card())
        layout.addWidget(self._build_rewards_card())
        layout.addWidget(self._build_export_card())
        layout.addWidget(self._build_provenance_card())
        layout.addStretch(1)
        return content

    def _build_prediction_card(self) -> QFrame:
        card = _card()
        layout = _card_layout(card)
        head_row = QHBoxLayout()
        head = QLabel("Prediction")
        head.setProperty("class", "h2")
        head_row.addWidget(head)
        head_row.addStretch(1)
        head_row.addWidget(InfoBadge.eval_only())
        layout.addLayout(head_row)

        self.no_diagnosis_label = QLabel(_NO_DIAGNOSIS)
        self.no_diagnosis_label.setStyleSheet(
            f"color: {COLORS['warn']}; font-weight: 600;")
        self.no_diagnosis_label.hide()
        layout.addWidget(self.no_diagnosis_label)

        self._bars_widget = QWidget()
        bars = QVBoxLayout(self._bars_widget)
        bars.setContentsMargins(0, 0, 0, 0)
        bars.setSpacing(6)
        self.prob_bars: dict[str, QProgressBar] = {}
        self.prob_labels: dict[str, QLabel] = {}
        self.prob_names: dict[str, QLabel] = {}
        for name in ("AMD", "DME"):
            row = QHBoxLayout()
            name_label = QLabel(name)
            name_label.setFixedWidth(44)
            row.addWidget(name_label)
            bar = QProgressBar()
            bar.setRange(0, 100)
            bar.setValue(0)
            bar.setTextVisible(False)
            bar.setFixedHeight(12)
            row.addWidget(bar, 1)
            pct = QLabel("—")
            pct.setFixedWidth(52)
            pct.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
            row.addWidget(pct)
            self.prob_names[name] = name_label
            self.prob_bars[name] = bar
            self.prob_labels[name] = pct
            bars.addLayout(row)
        layout.addWidget(self._bars_widget)

        chips = QHBoxLayout()
        chips.addWidget(QLabel("Predicted:"))
        self.pred_chip = InfoBadge("—", kind="neutral")
        chips.addWidget(self.pred_chip)
        chips.addSpacing(12)
        chips.addWidget(QLabel("vs ground truth:"))
        self.compare_chip = InfoBadge("—", kind="neutral")
        chips.addWidget(self.compare_chip)
        self.truth_label = QLabel("")
        self.truth_label.setProperty("class", "dim")
        chips.addWidget(self.truth_label)
        chips.addStretch(1)
        layout.addLayout(chips)
        return card

    def _build_metrics_card(self) -> QFrame:
        card = _card()
        layout = _card_layout(card)
        head = QLabel("Episode Metrics")
        head.setProperty("class", "h2")
        layout.addWidget(head)
        self.metric_grid = MetricGrid()
        self.metric_cards: dict[str, MetricCard] = {}
        specs = (
            ("Inspection ratio", 0, 0), ("Selection ratio", 0, 1),
            ("Unique visited", 0, 2), ("Selected", 0, 3),
            ("Steps", 0, 4),
            ("Revisits", 1, 0), ("Termination", 1, 1),
            ("Invalid STOP", 1, 2), ("Start position", 1, 3),
            ("Stop position", 1, 4),
        )
        for title, row, col in specs:
            metric = MetricCard(title)
            self.metric_cards[title] = metric
            self.metric_grid.add_card(metric, row, col)
        layout.addWidget(self.metric_grid)
        return card

    def _build_evidence_card(self) -> QFrame:
        card = _card()
        layout = _card_layout(card)
        head_row = QHBoxLayout()
        head = QLabel("Selected Evidence")
        head.setProperty("class", "h2")
        head_row.addWidget(head)
        head_row.addStretch(1)
        self.mask_toggle = QCheckBox("Lesion-mask overlay")
        self.mask_toggle.toggled.connect(self._on_mask_toggled)
        head_row.addWidget(self.mask_toggle)
        head_row.addWidget(InfoBadge.eval_only())
        layout.addLayout(head_row)

        self.gallery_empty = QLabel("No B-scans were selected in this "
                                    "episode — there is no evidence pool.")
        self.gallery_empty.setProperty("class", "dim")
        self.gallery_empty.hide()
        layout.addWidget(self.gallery_empty)

        self.gallery_scroll = QScrollArea()
        self.gallery_scroll.setWidgetResizable(True)
        self.gallery_scroll.setFrameShape(QFrame.NoFrame)
        self.gallery_scroll.setStyleSheet("background: transparent;")
        self.gallery_scroll.viewport().setStyleSheet(
            "background: transparent;")
        self.gallery_scroll.setVerticalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.gallery_scroll.setFixedHeight(226)
        self.gallery_host = QWidget()
        self.gallery_layout = QHBoxLayout(self.gallery_host)
        self.gallery_layout.setContentsMargins(0, 0, 0, 0)
        self.gallery_layout.setSpacing(8)
        self.gallery_layout.addStretch(1)
        self.gallery_scroll.setWidget(self.gallery_host)
        layout.addWidget(self.gallery_scroll)
        return card

    def _build_summary_card(self) -> QFrame:
        card = _card()
        layout = _card_layout(card)
        head_row = QHBoxLayout()
        head = QLabel("Episode Coverage")
        head.setProperty("class", "h2")
        head_row.addWidget(head)
        head_row.addStretch(1)
        for hex_color, label in ScanStrip.legend_items():
            head_row.addWidget(QLabel(
                f'<span style="color:{hex_color}">■</span> {label}'))
        layout.addLayout(head_row)
        self.strip = ScanStrip()
        layout.addWidget(self.strip)
        timeline_head = QLabel("Trajectory (read-only review)")
        timeline_head.setProperty("class", "dim")
        layout.addWidget(timeline_head)
        self.timeline = TrajectoryTimeline()
        self.timeline.stepActivated.connect(self.timeline.set_position)
        layout.addWidget(self.timeline)
        return card

    def _build_rewards_card(self) -> QFrame:
        card = _card()
        layout = _card_layout(card)
        head_row = QHBoxLayout()
        head = QLabel("Reward Components")
        head.setProperty("class", "h2")
        head_row.addWidget(head)
        head_row.addStretch(1)
        head_row.addWidget(InfoBadge.eval_only())
        layout.addLayout(head_row)
        self.reward_table = QTableWidget(0, 2)
        self.reward_table.setHorizontalHeaderLabels(["component", "Σ over episode"])
        self.reward_table.verticalHeader().setVisible(False)
        self.reward_table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.reward_table.setSelectionMode(QTableWidget.NoSelection)
        self.reward_table.horizontalHeader().setSectionResizeMode(
            0, QHeaderView.Stretch)
        self.reward_table.setMaximumHeight(180)
        layout.addWidget(self.reward_table)
        note = QLabel(_COMPONENT_NOTE)
        note.setProperty("class", "faint")
        note.setWordWrap(True)
        layout.addWidget(note)
        return card

    def _build_export_card(self) -> QFrame:
        card = _card()
        layout = _card_layout(card)
        head = QLabel("Export")
        head.setProperty("class", "h2")
        layout.addWidget(head)
        row = QHBoxLayout()
        self.export_button = QPushButton("Export Analysis…")
        self.export_button.clicked.connect(self.export)
        row.addWidget(self.export_button)
        self.export_status = QLabel("episode.json + trajectory.csv + "
                                    "summary.txt → a directory you choose.")
        self.export_status.setProperty("class", "dim")
        self.export_status.setWordWrap(True)
        row.addWidget(self.export_status, 1)
        layout.addLayout(row)
        self.export_error = ErrorState("Export failed", "")
        self.export_error.hide()
        layout.addWidget(self.export_error)
        return card

    def _build_provenance_card(self) -> QFrame:
        card = _card()
        layout = _card_layout(card)
        head = QLabel("Provenance")
        head.setProperty("class", "h2")
        layout.addWidget(head)
        self.provenance_label = QLabel("—")
        self.provenance_label.setProperty("class", "mono")
        self.provenance_label.setStyleSheet(f"color: {COLORS['text_dim']};")
        self.provenance_label.setWordWrap(True)
        layout.addWidget(self.provenance_label)
        self.disclaimer_label = QLabel("")
        self.disclaimer_label.setStyleSheet(f"color: {COLORS['warn']};")
        self.disclaimer_label.setWordWrap(True)
        layout.addWidget(self.disclaimer_label)
        return card

    # -------------------------------------------------------------- refresh
    def refresh(self) -> None:
        """Render the controller's latest episode result, if any."""
        controller = self.controller
        result = getattr(controller, "last_episode", None) \
            if controller is not None else None
        if result is None:
            self._result = None
            self._stack.setCurrentWidget(self._empty_state)
            return
        if result is self._result:
            self._stack.setCurrentIndex(1)
            return
        self._result = result
        self._render(result)
        self._stack.setCurrentIndex(1)

    def on_show(self) -> None:
        self.refresh()

    # -------------------------------------------------------------- render
    def _render(self, result: EpisodeResult) -> None:
        self._render_identity(result)
        self._render_prediction(result)
        self._render_metrics(result)
        self._render_gallery(result)
        self._render_summary(result)
        self._render_rewards(result)
        self._render_provenance(result)
        self.export_status.setText(
            "episode.json + trajectory.csv + summary.txt → a directory "
            "you choose.")
        self.export_error.hide()

    def _render_identity(self, result: EpisodeResult) -> None:
        model, volume = result.model, result.volume
        system = system_of(model)
        self.identity_label.setText(
            f"{system_label(system)} · {model.model_id} · "
            f"{volume.volume_id} · {result.dataset_id}")
        disease = volume.disease or "unlabeled"
        self.identity_detail.setText(
            f"seed {model.training_seed} · checkpoint "
            f"ep{model.checkpoint_episode} · sha256 "
            f"{model.checkpoint_sha256[:12]}… · volume label: {disease} "
            f"(evaluation-only)")
        self.summary_label.setText(episode_summary_text(result))

    def _render_prediction(self, result: EpisodeResult) -> None:
        pred = result.prediction
        zero_select = pred.probs is None

        self.no_diagnosis_label.setVisible(zero_select)
        self._bars_widget.setVisible(not zero_select)
        if zero_select:
            self.pred_chip.set_text("—")
            self.pred_chip.set_kind("neutral")
        else:
            p_amd, p_dme = float(pred.probs[0]), float(pred.probs[1])
            self.prob_bars["AMD"].setValue(int(round(p_amd * 100)))
            self.prob_bars["DME"].setValue(int(round(p_dme * 100)))
            self.prob_labels["AMD"].setText(f"{p_amd * 100:.1f}%")
            self.prob_labels["DME"].setText(f"{p_dme * 100:.1f}%")
            for name in ("AMD", "DME"):
                predicted = name == pred.predicted_name
                font = self.prob_names[name].font()
                font.setBold(predicted)
                self.prob_names[name].setFont(font)
                self.prob_names[name].setStyleSheet(
                    f"color: {COLORS['accent'] if predicted else COLORS['text']};")
            self.pred_chip.set_text(pred.predicted_name or "—")
            self.pred_chip.set_kind("warn")

        if zero_select:
            self.compare_chip.set_text("No prediction")
            self.compare_chip.set_kind("neutral")
        elif pred.true_label is None:
            self.compare_chip.set_text("Unlabeled")
            self.compare_chip.set_kind("neutral")
        elif pred.correct:
            self.compare_chip.set_text("Correct")
            self.compare_chip.set_kind("ok")
        else:
            self.compare_chip.set_text("Incorrect")
            self.compare_chip.set_kind("danger")

        truth = pred.true_name if pred.true_name else "unlabeled"
        self.truth_label.setText(f"(ground truth: {truth} — evaluation-only)")

    def _render_metrics(self, result: EpisodeResult) -> None:
        m = result.metrics
        cards = self.metric_cards
        cards["Inspection ratio"].set_value(
            f"{m.inspection_ratio:.3f}",
            note=f"{m.n_unique_visited} of {m.n_slices} positions visited — "
                 "visited ≠ selected")
        cards["Selection ratio"].set_value(
            f"{m.selection_ratio:.3f}",
            note=f"{m.n_selected} of {m.n_slices} committed as evidence")
        cards["Unique visited"].set_value(
            str(m.n_unique_visited), unit=f"/ {m.n_slices}")
        cards["Selected"].set_value(str(m.n_selected), unit=f"/ {m.n_slices}")
        cards["Steps"].set_value(str(m.n_steps))
        cards["Revisits"].set_value(
            str(m.n_revisits),
            note=f"fraction {m.revisit_fraction:.3f} of steps")
        cards["Termination"].set_value(
            "STOP" if m.termination == "stop" else "Truncated",
            tone="neutral" if m.termination == "stop" else "warn")
        cards["Invalid STOP"].set_value(
            "Yes" if m.invalid_stop else "No",
            tone="danger" if m.invalid_stop else "neutral")
        cards["Start position"].set_value(
            str(m.start_pos + 1), unit=f"/ {m.n_slices}")
        cards["Stop position"].set_value(
            str(m.stop_pos + 1) if m.stop_pos is not None else "—",
            unit=f"/ {m.n_slices}" if m.stop_pos is not None else "")

    def _render_gallery(self, result: EpisodeResult) -> None:
        for thumb in self._thumbs:
            self.gallery_layout.removeWidget(thumb)
            thumb.deleteLater()
        self._thumbs = []

        has_selection = bool(result.selected_indices)
        self.gallery_empty.setVisible(not has_selection)
        self.gallery_scroll.setVisible(has_selection)
        self.mask_toggle.setEnabled(
            has_selection and bool(result.volume.has_mask))
        if not has_selection:
            return

        # Imagery is cached per volume: re-running on the same volume (or
        # toggling the mask overlay) never re-fetches what we already hold.
        key = f"{result.dataset_id}/{result.volume.volume_id}"
        if key != self._evidence_cache_key:
            self._evidence_cache_key = key
            self._evidence_cache.clear()

        for index in result.selected_indices:
            thumb = _Thumb(index)
            self._thumbs.append(thumb)
            self.gallery_layout.insertWidget(self.gallery_layout.count() - 1,
                                             thumb)
        self._load_evidence(result)

    def _load_evidence(self, result: EpisodeResult) -> None:
        # Epoch-tag the fetch: a late delivery from a superseded episode is
        # discarded instead of painted into the rebuilt gallery. The old
        # worker is cancelled cooperatively — never wait() on the GUI thread.
        self._evidence_epoch = getattr(self, "_evidence_epoch", 0) + 1
        epoch = self._evidence_epoch
        want_mask = bool(self.mask_toggle.isChecked())
        missing = [int(i) for i in result.selected_indices
                   if int(i) not in self._evidence_cache
                   or (want_mask and self._evidence_cache[int(i)][1] is None)]
        if not missing:
            self._apply_evidence_from_cache()
            return
        old = self._evidence_worker
        if old is not None and old.isRunning():
            old.cancel()
        worker = Worker(_load_evidence, self.controller.services,
                        result.dataset_id, result.volume.volume_id,
                        tuple(missing), want_mask,
                        dict(self._evidence_cache), parent=self)
        worker.result.connect(
            lambda items, e=epoch: self._on_evidence(items, e))
        self._evidence_worker = worker
        worker.start()

    def _on_evidence(self, items: list, epoch: int) -> None:
        if epoch != self._evidence_epoch:
            return  # superseded by a newer episode's fetch
        for index, img, mask in items:
            if mask is None:
                cached = self._evidence_cache.get(index)
                mask = cached[1] if cached is not None else None
            self._evidence_cache[index] = (img, mask)
        self._apply_evidence_from_cache()

    def _apply_evidence_from_cache(self) -> None:
        by_index = {thumb.index: thumb for thumb in self._thumbs}
        show_mask = self.mask_toggle.isChecked()
        for index, (img, mask) in self._evidence_cache.items():
            thumb = by_index.get(index)
            if thumb is None:
                continue
            try:
                thumb.canvas.set_image(img)
                thumb.canvas.set_mask(mask, visible=show_mask
                                      and mask is not None)
            except Exception:
                continue

    def _on_mask_toggled(self, checked: bool) -> None:
        if self._result is None or not self._thumbs:
            return
        # Cached imagery is reused in place; only genuinely missing masks
        # trigger a (partial) re-fetch.
        if checked and any(
                self._evidence_cache.get(t.index, (None, None))[1] is None
                for t in self._thumbs):
            self._load_evidence(self._result)
        else:
            self._apply_evidence_from_cache()

    def shutdown(self) -> None:
        """Stop evidence/export workers before app exit."""
        super().shutdown()
        for attr in ("_evidence_worker", "_export_worker"):
            worker = getattr(self, attr, None)
            if worker is not None and worker.isRunning():
                worker.cancel()
                worker.wait(2000)

    def _render_summary(self, result: EpisodeResult) -> None:
        m = result.metrics
        self.strip.set_volume(m.n_slices)
        self.strip.set_visited(list(result.visited_indices))
        self.strip.set_selected(list(result.selected_indices))
        self.strip.set_start(result.start_pos)
        self.strip.set_stop(m.stop_pos)
        self.strip.set_current(None)
        self.timeline.set_steps(list(result.steps))
        self.timeline.set_position(len(result.steps) - 1
                                   if result.steps else -1)

    def _render_rewards(self, result: EpisodeResult) -> None:
        sums: dict[str, float] = {}
        for step in result.steps:
            for key, value in (step.components or {}).items():
                sums[key] = sums.get(key, 0.0) + float(value)
        self.reward_table.setRowCount(0)
        for key in sorted(sums):
            row = self.reward_table.rowCount()
            self.reward_table.insertRow(row)
            self.reward_table.setItem(row, 0, QTableWidgetItem(key))
            value_item = QTableWidgetItem(f"{sums[key]:+.4f}")
            value_item.setTextAlignment(Qt.AlignRight | Qt.AlignVCenter)
            self.reward_table.setItem(row, 1, value_item)
        self.reward_table.setVisible(bool(sums))

    def _render_provenance(self, result: EpisodeResult) -> None:
        prov = result.provenance
        self.provenance_label.setText(
            f"model sha256 {result.model.checkpoint_sha256[:12]}… · "
            f"classifier md5 {prov.classifier_md5[:12]}… · "
            f"protocol {prov.protocol_commit} · "
            f"implementation {prov.implementation_commit} · "
            f"results {prov.results_commit} · app v{prov.app_version}")
        self.disclaimer_label.setText(prov.disclaimer)

    # -------------------------------------------------------------- export
    def export(self) -> None:
        """Export the current episode into a user-chosen directory."""
        controller = self.controller
        result = self._result
        if controller is None or result is None:
            return
        out_dir = QFileDialog.getExistingDirectory(
            self, "Choose export directory",
            str(Path(tempfile.gettempdir())))
        if not out_dir:
            return
        # Never default into the scientific results/ tree: the user picks.
        self.export_error.hide()
        self.export_status.setText("Exporting…")
        worker = Worker(controller.services.export_episode, result, out_dir,
                        parent=self)
        worker.result.connect(self._on_exported)
        worker.error.connect(self._on_export_error)
        self._export_worker = worker
        worker.start()

    def _on_exported(self, paths: list) -> None:
        names = ", ".join(Path(p).name for p in paths)
        self.export_status.setText(f"Exported: {names}")
        self.export_status.setStyleSheet(f"color: {COLORS['ok']};")

    def _on_export_error(self, message: str) -> None:
        self.export_status.setText(
            "episode.json + trajectory.csv + summary.txt → a directory "
            "you choose.")
        self.export_status.setStyleSheet("")
        self.export_error.set_message(message)
        self.export_error.show()
