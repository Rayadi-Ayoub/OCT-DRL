"""InfoBadge — small rounded pill labelling information provenance/status.

Kinds map onto theme tokens:

- ``"agent"``   -> ``COLORS["agent_badge"]``  (agent-visible information)
- ``"eval"``    -> ``COLORS["eval_badge"]``   (evaluation-only information)
- ``"ok"`` / ``"warn"`` / ``"danger"`` -> the matching semantic color
- ``"neutral"`` -> plain border/text styling

The badge is painted directly with QPainter (flat fill, 1px border,
fully rounded ends) — no stylesheet hacks.
"""

from __future__ import annotations

from PySide6.QtCore import QRectF, Qt, QSize
from PySide6.QtGui import QColor, QFont, QPainter
from PySide6.QtWidgets import QWidget

from ..theme import COLORS, FONTS

_KIND_COLOR = {
    "agent": COLORS["agent_badge"],
    "eval": COLORS["eval_badge"],
    "ok": COLORS["ok"],
    "warn": COLORS["warn"],
    "danger": COLORS["danger"],
}

_PAD_X = 10
_PAD_Y = 3


class InfoBadge(QWidget):
    """Small rounded pill label.

    Args:
        text: Badge caption.
        kind: One of ``agent``, ``eval``, ``ok``, ``warn``, ``danger``,
            ``neutral``.
        parent: Parent widget.
    """

    def __init__(self, text: str, kind: str = "neutral", parent=None):
        super().__init__(parent)
        self._text = text
        self._kind = kind if kind in _KIND_COLOR or kind == "neutral" else "neutral"
        font = QFont(FONTS["family"], FONTS["size_small"])
        font.setWeight(QFont.DemiBold)
        self.setFont(font)

    # ------------------------------------------------------------ factories
    @staticmethod
    def agent_visible(parent=None) -> "InfoBadge":
        """Badge marking content the frozen agent can observe."""
        return InfoBadge("Agent-visible", kind="agent", parent=parent)

    @staticmethod
    def eval_only(parent=None) -> "InfoBadge":
        """Badge marking evaluation-only context (never shown to the agent)."""
        return InfoBadge("Evaluation-only", kind="eval", parent=parent)

    # --------------------------------------------------------------- access
    def text(self) -> str:
        return self._text

    def kind(self) -> str:
        return self._kind

    def set_text(self, text: str) -> None:
        self._text = text
        self.updateGeometry()
        self.update()

    def set_kind(self, kind: str) -> None:
        self._kind = kind if kind in _KIND_COLOR or kind == "neutral" else "neutral"
        self.update()

    # ------------------------------------------------------------ Qt plumbing
    def sizeHint(self) -> QSize:
        fm = self.fontMetrics()
        return QSize(fm.horizontalAdvance(self._text) + 2 * _PAD_X,
                     fm.height() + 2 * _PAD_Y)

    def minimumSizeHint(self) -> QSize:
        return self.sizeHint()

    # -------------------------------------------------------------- painting
    def paintEvent(self, event) -> None:  # noqa: N802 (Qt naming)
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        rect = QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5)
        radius = rect.height() / 2.0

        if self._kind == "neutral":
            fill = QColor(COLORS["surface_alt"])
            edge = QColor(COLORS["border"])
            ink = QColor(COLORS["text_dim"])
        else:
            base = QColor(_KIND_COLOR[self._kind])
            fill = QColor(base)
            fill.setAlpha(30)
            edge = QColor(base)
            edge.setAlpha(200)
            ink = base

        painter.setPen(edge)
        painter.setBrush(fill)
        painter.drawRoundedRect(rect, radius, radius)

        painter.setPen(ink)
        painter.drawText(rect, Qt.AlignCenter, self._text)
        painter.end()


if __name__ == "__main__":  # demo harness for screenshot review
    import sys

    from PySide6.QtWidgets import QApplication, QHBoxLayout, QVBoxLayout, QWidget

    from ..theme import qss  # noqa: relative-import demo

    app = QApplication(sys.argv)
    app.setStyleSheet(qss())
    win = QWidget()
    win.setObjectName("root")
    win.setWindowTitle("InfoBadge demo")
    layout = QVBoxLayout(win)
    row = QHBoxLayout()
    row.addWidget(InfoBadge.agent_visible())
    row.addWidget(InfoBadge.eval_only())
    row.addWidget(InfoBadge("Matched", kind="ok"))
    row.addWidget(InfoBadge("Truncated", kind="warn"))
    row.addWidget(InfoBadge("Invalid STOP", kind="danger"))
    row.addWidget(InfoBadge("V21-S0", kind="neutral"))
    row.addStretch(1)
    layout.addLayout(row)
    layout.addStretch(1)
    win.resize(640, 160)
    win.show()
    sys.exit(app.exec())
