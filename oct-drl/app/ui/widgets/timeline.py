"""TrajectoryTimeline — compact step-by-step decision bar.

One cell per ``TrajectoryStep``:

- movement actions -> ``COLORS["surface_hover"]`` with intensity scaled
  by the observed move magnitude — |Δposition| between consecutive steps
  (never parsed from the action name, so fractional V21 names like
  "-1/16" render correctly),
- SELECT -> ``COLORS["selected"]``,
- STOP -> ``COLORS["stop"]``,
- invalid attempts (``note`` contains "invalid") outlined in danger,
- the current step (``set_position``) outlined in accent.

Positions are shown 1-based in tooltips (all user-visible positions in
the app are 1-based): ``t=3 · +8 → pos 215 · r=-0.020``. Clicking a cell
emits ``stepActivated(t)``; ``set_position`` highlights without emitting.
"""

from __future__ import annotations

from typing import Optional, Sequence

from PySide6.QtCore import QRectF, Qt, QSize, Signal
from PySide6.QtGui import QColor, QPainter, QPen
from PySide6.QtWidgets import QToolTip, QWidget

from ...core.schemas import ACTION_NAMES, TrajectoryStep
from ..theme import COLORS

_PAD = 4
_GAP = 3
_MIN_CELL_W = 2.0

#: Move magnitude (in B-scan positions) that saturates the color blend.
_FULL_STRENGTH_MAGNITUDE = 32


def _blend(hex_a: str, hex_b: str, frac: float) -> QColor:
    """Linear RGB blend from hex_a to hex_b."""
    a, b = QColor(hex_a), QColor(hex_b)
    f = min(max(frac, 0.0), 1.0)
    return QColor(int(a.red() + (b.red() - a.red()) * f),
                  int(a.green() + (b.green() - a.green()) * f),
                  int(a.blue() + (b.blue() - a.blue()) * f))


class TrajectoryTimeline(QWidget):
    """Horizontal bar of step cells colored by action class."""

    stepActivated = Signal(int)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._steps: list[TrajectoryStep] = []
        self._pos: Optional[int] = None
        self.setMouseTracking(True)
        self.setMinimumHeight(36)

    # -------------------------------------------------------------- content
    def set_steps(self, steps: Sequence[TrajectoryStep]) -> None:
        """Replace the displayed trajectory."""
        self._steps = list(steps)
        self._pos = None
        self.update()

    def set_position(self, t: int) -> None:
        """Highlight step ``t``. Emits nothing."""
        self._pos = int(t) if 0 <= int(t) < len(self._steps) else None
        self.update()

    @staticmethod
    def _tooltip_for(step: TrajectoryStep) -> str:
        text = (f"t={step.t} · {step.action_name} → pos {step.position + 1} "
                f"· r={step.reward:+.3f}")
        if step.note:
            text += f" · {step.note}"
        return text

    # ------------------------------------------------------------- helpers
    def _cell_geometry(self) -> tuple[float, float, float, float]:
        """(x0, y0, cell_w, cell_h) float geometry for the current width."""
        n = len(self._steps)
        x0, y0 = float(_PAD), float(_PAD)
        h = max(8.0, self.height() - 2.0 * _PAD)
        if n == 0:
            return x0, y0, 0.0, h
        gap = _GAP if self.width() >= n * (_MIN_CELL_W + _GAP) + 2 * _PAD else 0.0
        w = max(_MIN_CELL_W,
                (self.width() - 2.0 * _PAD - (n - 1) * gap) / n)
        return x0, y0, w, h

    def _cell_rect(self, i: int) -> QRectF:
        x0, y0, w, h = self._cell_geometry()
        gap = _GAP if self.width() >= len(self._steps) * (_MIN_CELL_W + _GAP) + 2 * _PAD else 0.0
        return QRectF(x0 + i * (w + gap), y0, w, h)

    def _index_at(self, x: float, y: float) -> Optional[int]:
        n = len(self._steps)
        if n == 0:
            return None
        x0, y0, w, h = self._cell_geometry()
        if not (y0 <= y <= y0 + h):
            return None
        gap = _GAP if self.width() >= n * (_MIN_CELL_W + _GAP) + 2 * _PAD else 0.0
        stride = w + gap
        i = int((x - x0) / stride)
        if 0 <= i < n and (x - x0) - i * stride <= w:
            return i
        return None

    def _magnitude(self, index: int) -> int:
        """Observed move size: |Δposition| from the previous step.

        Derived from positions, not from the action-name string, so
        fractional action names (V21: "-1/16", "+1/64") are handled like
        any other move.
        """
        if index <= 0 or index >= len(self._steps):
            return 0
        return abs(self._steps[index].position
                   - self._steps[index - 1].position)

    def _fill_for(self, index: int) -> QColor:
        step = self._steps[index]
        name = step.action_name
        if name == "SELECT":
            return QColor(COLORS["selected"])
        if name == "STOP":
            return QColor(COLORS["stop"])
        magnitude = self._magnitude(index)
        frac = 0.15 + 0.55 * min(1.0, magnitude / _FULL_STRENGTH_MAGNITUDE)
        return _blend(COLORS["surface_hover"], COLORS["accent_dim"], frac)

    # ------------------------------------------------------------ Qt plumbing
    def sizeHint(self) -> QSize:
        return QSize(360, 46)

    def minimumSizeHint(self) -> QSize:
        return QSize(140, 36)

    # -------------------------------------------------------------- painting
    def paintEvent(self, event) -> None:  # noqa: N802
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        painter.fillRect(self.rect(), QColor(COLORS["surface"]))

        if not self._steps:
            painter.setPen(QColor(COLORS["text_faint"]))
            painter.drawText(self.rect(), Qt.AlignCenter,
                             "No trajectory — run an episode")
            painter.end()
            return

        for i, step in enumerate(self._steps):
            rect = self._cell_rect(i)
            radius = 3.0 if rect.width() >= 8.0 else 0.0

            painter.setPen(Qt.NoPen)
            painter.setBrush(self._fill_for(i))
            painter.drawRoundedRect(rect, radius, radius)

            if "invalid" in (step.note or "").lower():
                pen = QColor(COLORS["danger"])
                painter.setPen(pen)
                painter.setBrush(Qt.NoBrush)
                painter.drawRoundedRect(rect.adjusted(0.5, 0.5, -0.5, -0.5),
                                        radius, radius)

            if self._pos is not None and i == self._pos:
                pen = QPen(QColor(COLORS["accent"]))
                pen.setWidth(2)
                painter.setPen(pen)
                painter.setBrush(Qt.NoBrush)
                painter.drawRoundedRect(rect.adjusted(1, 1, -1, -1),
                                        radius, radius)
        painter.end()

    # --------------------------------------------------------------- events
    def mousePressEvent(self, event) -> None:  # noqa: N802
        if event.button() == Qt.LeftButton:
            pos = event.position()
            i = self._index_at(pos.x(), pos.y())
            if i is not None:
                self.stepActivated.emit(i)
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event) -> None:  # noqa: N802
        pos = event.position()
        i = self._index_at(pos.x(), pos.y())
        if i is not None:
            QToolTip.showText(event.globalPosition().toPoint(),
                              self._tooltip_for(self._steps[i]), self)
        else:
            QToolTip.hideText()
        super().mouseMoveEvent(event)

    def leaveEvent(self, event) -> None:  # noqa: N802
        QToolTip.hideText()
        super().leaveEvent(event)


def _demo_steps(n: int = 48) -> list[TrajectoryStep]:
    """Synthetic trajectory covering every action class (demo harness)."""
    import numpy as np

    rng = np.random.default_rng(11)
    deltas = (-32, -8, -1, 1, 8, 32)
    steps: list[TrajectoryStep] = []
    pos = 112
    for t in range(n):
        action = int(rng.integers(0, 8))
        name = ACTION_NAMES[action]
        note = ""
        if action < 6:
            pos = int(np.clip(pos + deltas[action], 0, 223))
        elif name == "STOP" and t < n - 8:
            note = "invalid_stop"  # STOP attempted with no evidence
        steps.append(TrajectoryStep(
            t=t, action=action, action_name=name, position=pos,
            reward=float(rng.normal(0.0, 0.05)), components={},
            q_values=tuple(float(v) for v in rng.normal(0, 1, 8)),
            revisit=bool(rng.random() < 0.2),
            selected_new=name == "SELECT" and bool(rng.random() < 0.8),
            note=note))
    return steps


if __name__ == "__main__":  # demo harness for screenshot review
    import sys

    from PySide6.QtWidgets import QApplication, QVBoxLayout, QWidget

    from ..theme import qss

    app = QApplication(sys.argv)
    app.setStyleSheet(qss())
    win = QWidget()
    win.setObjectName("root")
    win.setWindowTitle("TrajectoryTimeline demo")
    layout = QVBoxLayout(win)
    timeline = TrajectoryTimeline()
    timeline.set_steps(_demo_steps())
    timeline.set_position(12)
    layout.addWidget(timeline)
    win.resize(760, 140)
    win.show()
    sys.exit(app.exec())
