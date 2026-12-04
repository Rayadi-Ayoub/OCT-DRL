"""ScanStrip — full-volume 1..N position strip.

The key scientific widget of the viewer: one horizontal strip in which
every cell is a B-scan position. Fills encode the frozen distinction
VISITED (``COLORS["visited"]``, every position the agent navigated to)
vs SELECTED (``COLORS["selected"]``, committed evidence). A cell that is
both visited AND selected gets a two-layer indicator: the visited fill
stays as a border and the selected fill is inset inside it, so the
overlap never collapses to a single meaning. Start/stop markers sit in a
marker zone above the strip together with the accent current position
line. An optional per-scan lesion-burden profile renders as an
understated low-alpha amber heat band behind the cells (evaluation-only
context).

Hovering a cell shows a 1-based position tooltip ("B-scan 5 / 512") —
matching every other user-visible position in the app. Cells may be 1px
wide for N = 512; all geometry is float-based so the strip stays
readable for N in [8, 512].
"""

from __future__ import annotations

from typing import Iterable, Optional

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, QSize, Signal
from PySide6.QtGui import QColor, QPainter, QPolygonF
from PySide6.QtWidgets import QToolTip, QWidget

from ..theme import COLORS

_PAD_X = 2          # horizontal inset of the strip inside the widget
_MARKER_H = 14      # marker zone height above the strip
_PAD_Y = 2          # bottom inset

_BURDEN_ALPHA_MIN = 10
_BURDEN_ALPHA_MAX = 58


class ScanStrip(QWidget):
    """Horizontal strip representing all N B-scan positions of a volume."""

    indexClicked = Signal(int)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._n = 0
        self._visited: set[int] = set()
        self._selected: set[int] = set()
        self._current: Optional[int] = None
        self._start: Optional[int] = None
        self._stop: Optional[int] = None
        self._burden: Optional[np.ndarray] = None
        self.setMinimumHeight(48)
        self.setMouseTracking(True)

    # -------------------------------------------------------------- content
    def set_volume(self, n: int) -> None:
        """Set the number of B-scan positions (N >= 0; 0 = empty volume)."""
        self._n = max(0, int(n))
        self._visited.clear()
        self._selected.clear()
        self._current = None
        self._start = None
        self._stop = None
        self._burden = None
        self.update()

    def set_visited(self, indices: Iterable[int]) -> None:
        """Mark positions inspected by the agent (steel-blue fill)."""
        self._visited = {int(i) for i in indices if 0 <= int(i) < self._n}
        self.update()

    def set_selected(self, indices: Iterable[int]) -> None:
        """Mark positions committed as evidence (amber fill, above visited)."""
        self._selected = {int(i) for i in indices if 0 <= int(i) < self._n}
        self.update()

    def set_current(self, index: Optional[int]) -> None:
        """Set the current agent position (accent marker line), or None."""
        self._current = self._checked(index)
        self.update()

    def set_start(self, index: Optional[int]) -> None:
        """Set the episode start marker (``COLORS["start"]``), or None."""
        self._start = self._checked(index)
        self.update()

    def set_stop(self, index: Optional[int]) -> None:
        """Set the termination marker (``COLORS["stop"]``), or None."""
        self._stop = self._checked(index)
        self.update()

    def set_burden(self, profile: Optional[np.ndarray]) -> None:
        """Set the per-scan lesion-burden profile (evaluation-only).

        Rendered as a low-alpha amber heat band normalized to the
        profile's own maximum. ``None`` clears the band.
        """
        if profile is None:
            self._burden = None
        else:
            arr = np.asarray(profile, dtype=np.float32).ravel()
            peak = float(arr.max()) if arr.size else 0.0
            self._burden = arr / peak if peak > 0.0 else np.zeros_like(arr)
        self.update()

    @staticmethod
    def legend_items() -> list[tuple[str, str]]:
        """``[(color_hex, label), ...]`` for pages to render a legend."""
        return [
            (COLORS["visited"], "Visited"),
            (COLORS["selected"], "Selected"),
            (COLORS["current"], "Current"),
            (COLORS["start"], "Start"),
            (COLORS["stop"], "Stop"),
        ]

    # ------------------------------------------------------------- helpers
    def _checked(self, index: Optional[int]) -> Optional[int]:
        if index is None:
            return None
        i = int(index)
        return i if 0 <= i < self._n else None

    def _strip_rect(self) -> QRectF:
        return QRectF(_PAD_X, _MARKER_H,
                      max(0.0, self.width() - 2 * _PAD_X),
                      max(0.0, self.height() - _MARKER_H - _PAD_Y))

    def _cell_rect(self, i: int) -> QRectF:
        strip = self._strip_rect()
        cw = strip.width() / self._n
        x = strip.x() + i * cw
        gap = 1.0 if cw >= 6.0 else 0.0
        return QRectF(x, strip.y(), max(1.0, cw - gap), strip.height())

    def _index_at(self, x: float) -> Optional[int]:
        if self._n <= 0:
            return None
        strip = self._strip_rect()
        if not strip.contains(x, strip.center().y()):
            return None
        i = int((x - strip.x()) / strip.width() * self._n)
        return min(max(i, 0), self._n - 1)

    # ------------------------------------------------------------ Qt plumbing
    def sizeHint(self) -> QSize:
        return QSize(320, 64)

    def minimumSizeHint(self) -> QSize:
        return QSize(120, 48)

    # -------------------------------------------------------------- painting
    def paintEvent(self, event) -> None:  # noqa: N802
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        painter.fillRect(self.rect(), QColor(COLORS["surface"]))

        strip = self._strip_rect()
        if self._n <= 0 or strip.width() <= 0:
            painter.setPen(QColor(COLORS["text_faint"]))
            painter.drawText(self.rect(), Qt.AlignCenter, "No volume loaded")
            painter.end()
            return

        # strip body
        painter.setPen(QColor(COLORS["border"]))
        painter.setBrush(QColor(COLORS["bg"]))
        painter.drawRect(strip)

        # evaluation-only burden heat band (behind the state fills)
        if self._burden is not None and self._burden.size:
            heat = QColor(COLORS["selected"])
            painter.setPen(Qt.NoPen)
            for i in range(self._n):
                v = float(self._burden[min(i, self._burden.size - 1)])
                if v <= 0.0:
                    continue
                heat.setAlpha(int(_BURDEN_ALPHA_MIN
                                  + (_BURDEN_ALPHA_MAX - _BURDEN_ALPHA_MIN) * v))
                painter.setBrush(heat)
                painter.drawRect(self._cell_rect(i))

        # visited, then selected on top (selected must always read as such)
        painter.setPen(Qt.NoPen)
        painter.setBrush(QColor(COLORS["visited"]))
        for i in self._visited:
            painter.drawRect(self._cell_rect(i))
        painter.setBrush(QColor(COLORS["selected"]))
        for i in self._selected:
            cell = self._cell_rect(i)
            if i in self._visited and cell.width() >= 4.0:
                # Two-layer indicator: the visited fill remains visible as
                # a border, the selected fill is inset — visited AND
                # selected never collapses to a single meaning.
                painter.drawRect(cell.adjusted(1.0, 1.0, -1.0, -1.0))
            else:
                painter.drawRect(cell)

        self._draw_position_marker(painter, self._start, COLORS["start"])
        self._draw_position_marker(painter, self._stop, COLORS["stop"])
        self._draw_current(painter)
        painter.end()

    def _draw_position_marker(self, painter: QPainter,
                              index: Optional[int], color_hex: str) -> None:
        """Triangle in the marker zone + faint full-height line."""
        if index is None:
            return
        strip = self._strip_rect()
        cell = self._cell_rect(index)
        cx = cell.center().x()
        color = QColor(color_hex)

        line = QColor(color)
        line.setAlpha(120)
        painter.setPen(line)
        painter.drawLine(QPointF(cx, strip.top()), QPointF(cx, strip.bottom()))

        painter.setPen(Qt.NoPen)
        painter.setBrush(color)
        tri = QPolygonF([QPointF(cx - 4, 3), QPointF(cx + 4, 3),
                         QPointF(cx, 3 + 7)])
        painter.drawPolygon(tri)

    def _draw_current(self, painter: QPainter) -> None:
        """Accent marker line above the strip at the current position."""
        if self._current is None:
            return
        cell = self._cell_rect(self._current)
        cx = cell.center().x()
        accent = QColor(COLORS["current"])

        painter.setPen(Qt.NoPen)
        painter.setBrush(accent)
        half = max(3.0, cell.width() / 2.0)
        painter.drawRoundedRect(QRectF(cx - half, _MARKER_H - 5, 2 * half, 3),
                                1.5, 1.5)
        pen = QColor(accent)
        painter.setPen(pen)
        painter.drawLine(QPointF(cx, _MARKER_H - 2),
                         QPointF(cx, self._strip_rect().bottom()))

    # --------------------------------------------------------------- events
    def mousePressEvent(self, event) -> None:  # noqa: N802
        if event.button() == Qt.LeftButton:
            index = self._index_at(event.position().x())
            if index is not None:
                self.indexClicked.emit(index)
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event) -> None:  # noqa: N802
        index = self._index_at(event.position().x())
        if index is not None:
            QToolTip.showText(event.globalPosition().toPoint(),
                              f"B-scan {index + 1} / {self._n}", self)
        else:
            QToolTip.hideText()
        super().mouseMoveEvent(event)

    def leaveEvent(self, event) -> None:  # noqa: N802
        QToolTip.hideText()
        super().leaveEvent(event)


if __name__ == "__main__":  # demo harness for screenshot review
    import sys

    from PySide6.QtWidgets import (QApplication, QHBoxLayout, QLabel,
                                   QVBoxLayout, QWidget)

    from ..theme import COLORS as _C, FONTS as _F, qss

    rng = np.random.default_rng(3)
    app = QApplication(sys.argv)
    app.setStyleSheet(qss())
    win = QWidget()
    win.setObjectName("root")
    win.setWindowTitle("ScanStrip demo")
    layout = QVBoxLayout(win)

    for n in (16, 224, 512):
        strip = ScanStrip()
        strip.set_volume(n)
        visited = sorted(rng.choice(n, size=n // 3, replace=False).tolist())
        strip.set_visited(visited)
        strip.set_selected(visited[:: max(1, len(visited) // 6)])
        strip.set_start(n // 2)
        strip.set_current((n // 2 + 5) % n)
        strip.set_stop((n // 2 + 11) % n)
        profile = rng.random(n).astype(np.float32) ** 3
        profile[n // 4: n // 3] += 0.8
        strip.set_burden(profile)
        layout.addWidget(strip)

    legend = QHBoxLayout()
    for hexcolor, label in ScanStrip.legend_items():
        swatch = QLabel(f'<span style="color:{hexcolor}">■</span> {label}')
        legend.addWidget(swatch)
    legend.addStretch(1)
    layout.addLayout(legend)

    win.resize(760, 340)
    win.show()
    sys.exit(app.exec())
