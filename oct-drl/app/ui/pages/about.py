"""About / Disclaimer page: medical disclaimer, provenance, context."""

from __future__ import annotations

from typing import Optional

from PySide6.QtWidgets import (
    QFrame, QHeaderView, QLabel, QScrollArea, QTableWidget,
    QTableWidgetItem, QVBoxLayout, QWidget,
)
from PySide6.QtCore import Qt

from app import __version__
from app.ui.pages.base import PageBase
from app.ui.theme import COLORS, METRICS

DISCLAIMER_TITLE = "Research Prototype — Not for Clinical Diagnostic Use"

DISCLAIMER_BODY = (
    "OCT-DRL Studio is a research prototype built around a frozen scientific "
    "pipeline. It is not a certified medical device, it has not undergone any "
    "regulatory clearance or approval, and it must not be used for clinical "
    "diagnosis, treatment decisions, or any other patient-care purpose. All "
    "outputs are exploratory research artifacts only."
)

SCIENTIFIC_CONTEXT = (
    "The frozen final evaluation on the sealed 21-volume TEST split is "
    "closed. The §14A analysis returned a negative result: adaptive "
    "acquisition was NOT demonstrated — measured InspectionRatio was "
    "≈ 0.84% against its budget. Accordingly, the system makes no claim of "
    "diagnostic superiority. All figures shown in this application are "
    "reproduced from frozen artifacts; no retraining, tuning, or re-"
    "evaluation is performed."
)


def _card(parent: Optional[QWidget] = None) -> QFrame:
    frame = QFrame(parent)
    frame.setProperty("class", "card")
    return frame


class AboutPage(PageBase):
    """Disclaimer, provenance and scientific-context page."""

    title = "About"

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)

        scroll = QScrollArea(self)
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setStyleSheet("background: transparent;")
        scroll.viewport().setStyleSheet("background: transparent;")
        outer.addWidget(scroll)

        body = QWidget()
        body.setStyleSheet(f"background: {COLORS['bg']};")
        scroll.setWidget(body)
        root = QVBoxLayout(body)
        root.setContentsMargins(0, 0, 8, 0)
        root.setSpacing(METRICS["gap"])

        head = QLabel("About")
        head.setProperty("class", "h1")
        root.addWidget(head)

        # --------------------------------------------------------- disclaimer
        disc = _card(body)
        disc_layout = QVBoxLayout(disc)
        disc_layout.setContentsMargins(
            METRICS["card_pad"], METRICS["card_pad"],
            METRICS["card_pad"], METRICS["card_pad"],
        )
        self.disclaimer_title = QLabel(DISCLAIMER_TITLE)
        self.disclaimer_title.setStyleSheet(
            f"font-size: 13pt; font-weight: 700; color: {COLORS['danger']};"
        )
        disc_layout.addWidget(self.disclaimer_title)
        disc_body = QLabel(DISCLAIMER_BODY)
        disc_body.setWordWrap(True)
        disc_body.setProperty("class", "dim")
        disc_layout.addWidget(disc_body)
        root.addWidget(disc)

        # --------------------------------------------------------- provenance
        prov = _card(body)
        prov_layout = QVBoxLayout(prov)
        prov_layout.setContentsMargins(
            METRICS["card_pad"], METRICS["card_pad"],
            METRICS["card_pad"], METRICS["card_pad"],
        )
        prov_head = QLabel("Provenance")
        prov_head.setProperty("class", "h2")
        prov_layout.addWidget(prov_head)

        self.version_label = QLabel(f"Application version: {__version__}")
        prov_layout.addWidget(self.version_label)
        self.commits_label = QLabel("Frozen commits: —")
        self.commits_label.setProperty("class", "mono")
        prov_layout.addWidget(self.commits_label)
        self.classifier_label = QLabel("Classifier MD5: —")
        self.classifier_label.setProperty("class", "mono")
        prov_layout.addWidget(self.classifier_label)

        ck_head = QLabel("Frozen checkpoint identities (equal-status replicates)")
        ck_head.setProperty("class", "dim")
        prov_layout.addWidget(ck_head)
        self.checkpoint_table = QTableWidget(0, 4, prov)
        self.checkpoint_table.setHorizontalHeaderLabels(
            ["Model", "Seed", "Checkpoint episode", "SHA-256 (first 16)"]
        )
        self.checkpoint_table.verticalHeader().setVisible(False)
        self.checkpoint_table.setEditTriggers(
            QTableWidget.EditTrigger.NoEditTriggers
        )
        # Sized for both model systems (up to 6 rows) without scrolling.
        self.checkpoint_table.setMinimumHeight(208)
        header = self.checkpoint_table.horizontalHeader()
        header.setStretchLastSection(True)
        for col in range(3):
            header.setSectionResizeMode(
                col, QHeaderView.ResizeMode.ResizeToContents
            )
        prov_layout.addWidget(self.checkpoint_table)
        root.addWidget(prov)

        # -------------------------------------------------- scientific context
        ctx = _card(body)
        ctx_layout = QVBoxLayout(ctx)
        ctx_layout.setContentsMargins(
            METRICS["card_pad"], METRICS["card_pad"],
            METRICS["card_pad"], METRICS["card_pad"],
        )
        ctx_head = QLabel("Scientific Context")
        ctx_head.setProperty("class", "h2")
        ctx_layout.addWidget(ctx_head)
        ctx_body = QLabel(SCIENTIFIC_CONTEXT)
        ctx_body.setWordWrap(True)
        ctx_body.setProperty("class", "dim")
        ctx_layout.addWidget(ctx_body)
        root.addWidget(ctx)

        # ------------------------------------------------------------ credits
        credits = _card(body)
        credits_layout = QVBoxLayout(credits)
        credits_layout.setContentsMargins(
            METRICS["card_pad"], METRICS["card_pad"],
            METRICS["card_pad"], METRICS["card_pad"],
        )
        cr_head = QLabel("Credits & License")
        cr_head.setProperty("class", "h2")
        credits_layout.addWidget(cr_head)
        cr_body = QLabel(
            "Built on the frozen OCT-DRL research pipeline (see reports/ for "
            "the full scientific record). License and attribution: TBD."
        )
        cr_body.setWordWrap(True)
        cr_body.setProperty("class", "dim")
        credits_layout.addWidget(cr_body)
        root.addWidget(credits)
        root.addStretch(1)

    # ------------------------------------------------------------------ hooks
    def refresh(self) -> None:
        """Fill provenance fields from the controller when available."""
        controller = self.controller
        if controller is None:
            return
        try:
            prov = controller.provenance()
        except Exception:
            prov = None
        if prov is not None:
            self.version_label.setText(
                f"Application version: {prov.app_version}"
            )
            self.commits_label.setText(
                "Frozen commits: protocol "
                f"{prov.protocol_commit} · implementation "
                f"{prov.implementation_commit} · results {prov.results_commit}"
            )
            self.classifier_label.setText(
                f"Classifier: {prov.classifier_path} "
                f"(MD5 {prov.classifier_md5})"
            )
        try:
            cards = controller.models()
        except Exception:
            cards = []
        self.checkpoint_table.setRowCount(len(cards))
        for row, card in enumerate(cards):
            values = (
                card.model_id,
                str(card.training_seed),
                str(card.checkpoint_episode),
                str(card.checkpoint_sha256)[:16],
            )
            for col, text in enumerate(values):
                item = QTableWidgetItem(text)
                item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                self.checkpoint_table.setItem(row, col, item)
