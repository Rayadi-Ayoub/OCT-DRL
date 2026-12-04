"""MetricCard + MetricGrid — headline metrics for dashboard/results pages.

A card shows a small dimmed title, a large display-size value with an
optional unit, and a note line whose color carries the tone
(``neutral``/``ok``/``warn``/``danger`` — tone recolors only the note).
All colors and fonts come from the theme tokens.
"""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QFrame, QGridLayout, QLabel, QVBoxLayout, QWidget

from ..theme import COLORS, FONTS, METRICS

_TONE_COLOR = {
    "neutral": COLORS["text_dim"],
    "ok": COLORS["ok"],
    "warn": COLORS["warn"],
    "danger": COLORS["danger"],
}


class MetricCard(QFrame):
    """Single metric tile.

    Args:
        title: Small caption above the value.
        value: Headline value string (rendered at ``FONTS.size_display``).
        unit: Optional unit suffix rendered small beside the value.
        note: Secondary line under the value (tone-colored).
        tone: One of ``neutral``, ``ok``, ``warn``, ``danger``.
        parent: Parent widget.
    """

    def __init__(self, title: str, value: str = "—", unit: str = "",
                 note: str = "", tone: str = "neutral", parent=None):
        super().__init__(parent)
        self._tone = tone if tone in _TONE_COLOR else "neutral"
        self.setProperty("class", "card")
        m = METRICS
        self.setStyleSheet(
            f"MetricCard {{ background: {COLORS['surface_alt']};"
            f" border: 1px solid {COLORS['border']};"
            f" border-radius: {m['card_radius']}px; }}")

        layout = QVBoxLayout(self)
        layout.setContentsMargins(m["card_pad"], m["card_pad"] - 2,
                                  m["card_pad"], m["card_pad"] - 2)
        layout.setSpacing(4)

        self._title = QLabel(title)
        self._title.setStyleSheet(
            f"color: {COLORS['text_dim']}; font-size: {FONTS['size_small']}pt;"
            " border: none; background: transparent;")
        layout.addWidget(self._title)

        value_row = QVBoxLayout()
        value_row.setSpacing(0)
        self._value = QLabel()
        self._value.setStyleSheet(
            f"color: {COLORS['text']}; font-size: {FONTS['size_display']}pt;"
            " font-weight: 600; border: none; background: transparent;")
        value_row.addWidget(self._value)
        layout.addLayout(value_row)

        self._unit = unit
        self._note = QLabel()
        self._note.setWordWrap(True)
        layout.addWidget(self._note)
        layout.addStretch(1)

        self.set_value(value, unit=unit, note=note, tone=tone)

    # --------------------------------------------------------------- access
    def set_value(self, value: str, unit: str | None = None,
                  note: str | None = None, tone: str | None = None) -> None:
        """Update the displayed value/unit/note/tone."""
        if unit is not None:
            self._unit = unit
        suffix = (f' <span style="font-size:{FONTS["size_h2"]}pt;'
                  f'color:{COLORS["text_dim"]}">{self._unit}</span>'
                  if self._unit else "")
        self._value.setText(f"{value}{suffix}")
        if note is not None:
            self._note.setText(note)
        if tone is not None:
            self._tone = tone if tone in _TONE_COLOR else "neutral"
        color = _TONE_COLOR[self._tone]
        self._note.setStyleSheet(
            f"color: {color}; font-size: {FONTS['size_small']}pt;"
            " border: none; background: transparent;")

    def tone(self) -> str:
        return self._tone


class MetricGrid(QWidget):
    """Simple grid container for MetricCard tiles."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self._grid = QGridLayout(self)
        g = METRICS["gap"]
        self._grid.setContentsMargins(0, 0, 0, 0)
        self._grid.setSpacing(g)
        self._cards: list[MetricCard] = []

    def add_card(self, card: MetricCard, row: int, col: int) -> None:
        """Place ``card`` at grid position (row, col)."""
        self._grid.addWidget(card, row, col)
        self._cards.append(card)

    def clear(self) -> None:
        """Remove and delete every card."""
        for card in self._cards:
            self._grid.removeWidget(card)
            card.deleteLater()
        self._cards.clear()

    def cards(self) -> list[MetricCard]:
        return list(self._cards)


if __name__ == "__main__":  # demo harness for screenshot review
    import sys

    from PySide6.QtWidgets import QApplication, QVBoxLayout, QWidget

    from ..theme import qss

    app = QApplication(sys.argv)
    app.setStyleSheet(qss())
    win = QWidget()
    win.setObjectName("root")
    win.setWindowTitle("MetricGrid demo")
    layout = QVBoxLayout(win)
    grid = MetricGrid()
    grid.add_card(MetricCard("Inspection ratio", "0.231", "",
                             "visited ≠ selected", "neutral"), 0, 0)
    grid.add_card(MetricCard("Selected B-scans", "7", "of 224",
                             "evidence committed", "ok"), 0, 1)
    grid.add_card(MetricCard("Revisit fraction", "0.18", "",
                             "approaching V1 failure bound", "warn"), 0, 2)
    grid.add_card(MetricCard("Termination", "STOP", "",
                             "invalid STOP attempted at t=9", "danger"), 1, 0)
    grid.add_card(MetricCard("Prediction", "DME", "p=0.81",
                             "evaluation-only: true label AMD", "danger"), 1, 1)
    layout.addWidget(grid)
    win.resize(760, 320)
    win.show()
    sys.exit(app.exec())
