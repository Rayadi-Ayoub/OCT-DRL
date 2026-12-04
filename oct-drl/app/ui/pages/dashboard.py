"""Dashboard page: pipeline overview and frozen-system status."""

from __future__ import annotations

from typing import Optional

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QFrame, QHBoxLayout, QLabel, QScrollArea, QVBoxLayout, QWidget,
)

from app.ui.model_meta import (
    SYSTEM_ORDER, group_cards, system_label, system_metric_caption,
)
from app.ui.pages.base import PageBase
from app.ui.theme import COLORS, FONTS, METRICS

SUBTITLE = (
    "Deep Reinforcement Learning for Efficient Sequential B-Scan Selection "
    "in 3D Retinal OCT Volumes"
)

# (stage title, badge kind) — badge kind: "agent" | "eval".
# The agent sees raw B-scans, preprocessing, encoder features, its state,
# navigation, SELECT and STOP. Evidence pooling, the classifier and the
# resulting diagnosis are strictly evaluation-only.
PIPELINE_STAGES = (
    ("OCT Volume", "agent"),
    ("Preprocessing", "agent"),
    ("Encoder Features", "agent"),
    ("DRL State", "agent"),
    ("Agent Navigation", "agent"),
    ("B-Scan Selection", "agent"),
    ("STOP", "agent"),
    ("Evidence Pool", "eval"),
    ("Classifier", "eval"),
    ("AMD/DME Result", "eval"),
)

_BADGE_TEXT = {"agent": "agent-visible", "eval": "evaluation-only"}
_BADGE_COLOR = {"agent": COLORS["agent_badge"], "eval": COLORS["eval_badge"]}


def _badge_label(kind: str) -> QLabel:
    lbl = QLabel(_BADGE_TEXT[kind])
    lbl.setStyleSheet(
        f"color: {_BADGE_COLOR[kind]}; font-size: 8pt; font-weight: 600;"
    )
    return lbl


def _card(parent: Optional[QWidget] = None) -> QFrame:
    frame = QFrame(parent)
    frame.setProperty("class", "card")
    return frame


class _StageCard(QFrame):
    """One pipeline stage: title + agent/evaluation badge."""

    def __init__(self, title: str, kind: str, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setProperty("class", "card")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(6, 10, 6, 10)
        layout.setSpacing(4)
        title_lbl = QLabel(title)
        title_lbl.setStyleSheet(
            f"font-size: {FONTS['size_base']}pt; font-weight: 600;"
        )
        title_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        title_lbl.setWordWrap(True)
        layout.addWidget(title_lbl)
        badge = _badge_label(kind)
        badge.setStyleSheet(badge.styleSheet().replace("8pt", "7pt"))
        badge.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(badge)
        self.setMinimumWidth(96)


class DashboardPage(PageBase):
    """Landing page: pipeline flow strip, frozen status, quick-start."""

    title = "Dashboard"

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(METRICS["gap"])

        # ------------------------------------------------------------ header
        title = QLabel("OCT-DRL Studio")
        title.setProperty("class", "h1")
        root.addWidget(title)
        subtitle = QLabel(SUBTITLE)
        subtitle.setProperty("class", "dim")
        subtitle.setWordWrap(True)
        root.addWidget(subtitle)

        # ---------------------------------------------------- pipeline strip
        strip_card = _card(self)
        strip_layout = QVBoxLayout(strip_card)
        strip_layout.setContentsMargins(
            METRICS["card_pad"], METRICS["card_pad"],
            METRICS["card_pad"], METRICS["card_pad"],
        )
        strip_title = QLabel("Frozen Inference Pipeline")
        strip_title.setProperty("class", "h2")
        strip_layout.addWidget(strip_title)

        flow = QWidget()
        flow_layout = QHBoxLayout(flow)
        flow_layout.setContentsMargins(0, 0, 0, 0)
        flow_layout.setSpacing(2)
        self.stage_cards = []
        for i, (stage_title, kind) in enumerate(PIPELINE_STAGES):
            card = _StageCard(stage_title, kind, flow)
            self.stage_cards.append(card)
            flow_layout.addWidget(card)
            if i < len(PIPELINE_STAGES) - 1:
                arrow = QLabel("→")
                arrow.setProperty("class", "faint")
                arrow.setAlignment(Qt.AlignmentFlag.AlignCenter)
                flow_layout.addWidget(arrow)
        flow_layout.addStretch(1)

        scroll = QScrollArea()
        scroll.setWidget(flow)
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        scroll.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setStyleSheet("background: transparent;")
        scroll.viewport().setStyleSheet("background: transparent;")
        scroll.setMinimumHeight(140)
        strip_layout.addWidget(scroll)
        root.addWidget(strip_card)

        # ------------------------------------------------ frozen status row
        status_row = QHBoxLayout()
        status_row.setSpacing(METRICS["gap"])
        status_row.addWidget(self._build_systems_card(), 1)
        status_row.addWidget(self._build_replicates_card(), 1)
        status_row.addWidget(self._build_conclusions_card(), 1)
        root.addLayout(status_row)

        # -------------------------------------------------------- quick start
        quick = _card(self)
        quick_layout = QVBoxLayout(quick)
        quick_layout.setContentsMargins(
            METRICS["card_pad"], METRICS["card_pad"],
            METRICS["card_pad"], METRICS["card_pad"],
        )
        quick_title = QLabel("Quick Start")
        quick_title.setProperty("class", "h2")
        quick_layout.addWidget(quick_title)
        for hint in (
            "1. Open the Dataset page and pick a builtin train+val volume.",
            "2. Inspect raw B-scans and stages in the Volume Viewer.",
            "3. In the Agent Lab, pick a model system and run one greedy "
            "episode of a frozen model.",
            "4. Review trajectories, burden context and predictions in Results.",
        ):
            lbl = QLabel(hint)
            lbl.setProperty("class", "dim")
            lbl.setWordWrap(True)
            quick_layout.addWidget(lbl)
        root.addWidget(quick)
        root.addStretch(1)

    # ------------------------------------------------------------ status cards
    def _build_systems_card(self) -> QFrame:
        """Two selectable model systems with honest metric captions."""
        card = _card(self)
        layout = QVBoxLayout(card)
        layout.setContentsMargins(
            METRICS["card_pad"], METRICS["card_pad"],
            METRICS["card_pad"], METRICS["card_pad"],
        )
        layout.setSpacing(6)
        head = QLabel("Model Systems")
        head.setProperty("class", "h2")
        layout.addWidget(head)
        self.system_model_labels: dict[str, QLabel] = {}
        for system in SYSTEM_ORDER:
            name = QLabel(f"{system_label(system)}")
            name.setStyleSheet(
                f"font-size: {FONTS['size_h2']}pt; font-weight: 600; "
                f"color: {COLORS['accent']};")
            layout.addWidget(name)
            models_lbl = QLabel("—")
            models_lbl.setProperty("class", "dim")
            models_lbl.setWordWrap(True)
            layout.addWidget(models_lbl)
            self.system_model_labels[system] = models_lbl
            caption = QLabel(system_metric_caption(system))
            caption.setProperty("class", "faint")
            caption.setWordWrap(True)
            layout.addWidget(caption)
            layout.addSpacing(4)
        note = QLabel("Frozen — inference only, greedy argmax-Q on CPU.")
        note.setProperty("class", "dim")
        note.setWordWrap(True)
        layout.addWidget(note)
        layout.addStretch(1)
        return card

    def _build_replicates_card(self) -> QFrame:
        card = _card(self)
        layout = QVBoxLayout(card)
        layout.setContentsMargins(
            METRICS["card_pad"], METRICS["card_pad"],
            METRICS["card_pad"], METRICS["card_pad"],
        )
        head = QLabel("Frozen Replicates")
        head.setProperty("class", "h2")
        layout.addWidget(head)
        self.replicates_label = QLabel("—")
        self.replicates_label.setWordWrap(True)
        layout.addWidget(self.replicates_label)
        note = QLabel(
            "Seeds within one system are equal-status replicates — never "
            "ranked, none preferred. Classifier: frozen linear head on the "
            "pooled selected-evidence vector."
        )
        note.setProperty("class", "dim")
        note.setWordWrap(True)
        layout.addWidget(note)
        layout.addStretch(1)
        return card

    def _build_conclusions_card(self) -> QFrame:
        card = _card(self)
        layout = QVBoxLayout(card)
        layout.setContentsMargins(
            METRICS["card_pad"], METRICS["card_pad"],
            METRICS["card_pad"], METRICS["card_pad"],
        )
        head = QLabel("Scientific Status")
        head.setProperty("class", "h2")
        layout.addWidget(head)
        self.conclusions_label = QLabel(
            "· V2.1 Final (M1): development cross-validation only — "
            "independent external test not yet measured.\n"
            "· V2 Frozen: historical TEST reference (evaluation closed).\n"
            "· No diagnostic-superiority claim is made."
        )
        self.conclusions_label.setWordWrap(True)
        layout.addWidget(self.conclusions_label)
        layout.addStretch(1)
        return card

    # ---------------------------------------------------------------- hooks
    def refresh(self) -> None:
        """Overlay provenance- and registry-driven facts when bound."""
        controller = self.controller
        if controller is None:
            return
        try:
            prov = controller.provenance()
        except Exception:
            prov = None
        conclusions = getattr(prov, "frozen_conclusions", None) \
            if prov is not None else None
        if conclusions:
            self.conclusions_label.setText(
                "\n".join(f"· {c}" for c in conclusions))
        try:
            cards = controller.models()
        except Exception:
            return
        if not cards:
            return
        for system, system_cards in group_cards(cards):
            label = self.system_model_labels.get(system)
            if label is not None:
                label.setText(" · ".join(c.model_id for c in system_cards))
        self.replicates_label.setText(
            " · ".join(
                f"{c.model_id} (seed {c.training_seed}, "
                f"ep{c.checkpoint_episode})"
                for c in cards
            )
        )
