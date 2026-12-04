"""OctCanvas — pure-QPainter viewer for one grayscale OCT B-scan.

Rendering rules:

- Black background (``COLORS["scan_bg"]``), image zoomed to fit with
  aspect ratio preserved and smooth scaling.
- Optional lesion-mask overlay (evaluation-only context) tinted with
  ``COLORS["mask_overlay"]`` at ~35% alpha. The mask may be lower
  resolution than the image; it is upscaled smoothly (bilinear, numpy).
- Position ticks are deliberately NOT drawn here — that is ScanStrip's
  job. ``set_markers`` only feeds the optional slice-index caption
  overlay.
- ``clear()`` returns the widget to an empty placeholder state.
"""

from __future__ import annotations

from typing import Optional, Sequence

import numpy as np
from PySide6.QtCore import QRectF, Qt, QSize
from PySide6.QtGui import QColor, QFont, QImage, QPainter
from PySide6.QtWidgets import QWidget

from ..theme import COLORS, FONTS

_MASK_ALPHA = 0.35


def _gray_qimage(img: np.ndarray) -> QImage:
    """Copy an HxW uint8 array into a detached grayscale QImage."""
    arr = np.ascontiguousarray(img, dtype=np.uint8)
    h, w = arr.shape
    return QImage(arr.data, w, h, w, QImage.Format_Grayscale8).copy()


def _bilinear_upscale(mask: np.ndarray, out_h: int, out_w: int) -> np.ndarray:
    """Smoothly upscale a 2D float mask to (out_h, out_w)."""
    mh, mw = mask.shape
    ys = np.clip((np.arange(out_h) + 0.5) * mh / out_h - 0.5, 0.0, mh - 1.0)
    xs = np.clip((np.arange(out_w) + 0.5) * mw / out_w - 0.5, 0.0, mw - 1.0)
    y0 = ys.astype(np.int64)
    x0 = xs.astype(np.int64)
    y1 = np.minimum(y0 + 1, mh - 1)
    x1 = np.minimum(x0 + 1, mw - 1)
    wy = (ys - y0)[:, None]
    wx = (xs - x0)[None, :]
    top = mask[y0][:, x0] * (1.0 - wx) + mask[y0][:, x1] * wx
    bot = mask[y1][:, x0] * (1.0 - wx) + mask[y1][:, x1] * wx
    return top * (1.0 - wy) + bot * wy


class OctCanvas(QWidget):
    """B-scan image viewer with optional lesion-mask overlay and caption."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self._qimg: Optional[QImage] = None
        self._mask: Optional[np.ndarray] = None
        self._mask_visible = False
        self._overlay: Optional[QImage] = None
        self._markers: list[int] = []
        self._marker_colors: Optional[list[str]] = None
        self._caption = ""
        self._error = ""
        self.setMinimumSize(160, 160)

    # -------------------------------------------------------------- content
    def set_image(self, img: np.ndarray) -> None:
        """Set the grayscale B-scan (HxW uint8)."""
        arr = np.asarray(img)
        if arr.ndim != 2:
            raise ValueError("OctCanvas.set_image expects an HxW uint8 array")
        self._error = ""
        self._qimg = _gray_qimage(arr)
        self._rebuild_overlay()
        self.update()

    def show_error(self, message: str) -> None:
        """Show a clear error state instead of imagery (fetch failure)."""
        self._qimg = None
        self._mask = None
        self._overlay = None
        self._mask_visible = False
        self._error = str(message) or "B-scan unavailable"
        self.update()

    def set_mask(self, mask: Optional[np.ndarray], visible: bool) -> None:
        """Set the lesion mask (any HxW, 0/1 or 0/255) and its visibility."""
        if mask is None:
            self._mask = None
        else:
            arr = np.asarray(mask, dtype=np.float32)
            if arr.ndim != 2:
                raise ValueError("OctCanvas.set_mask expects a 2D array or None")
            if arr.size and arr.max() > 1.0:
                arr = arr / 255.0
            self._mask = np.clip(arr, 0.0, 1.0)
        self._mask_visible = bool(visible)
        self._rebuild_overlay()
        self.update()

    def set_markers(self, indices: Sequence[int],
                    colors: Optional[Sequence[str]] = None) -> None:
        """Record slice indices of interest.

        Per the widget contract, position ticks are ScanStrip's job; here
        the indices only surface in the caption overlay.
        """
        self._markers = [int(i) for i in indices]
        self._marker_colors = list(colors) if colors is not None else None
        self.update()

    def set_caption(self, text: str) -> None:
        """Set the slice caption overlay (e.g. 'B-scan 112 / 224')."""
        self._caption = str(text)
        self.update()

    def clear(self) -> None:
        """Return to the empty placeholder state."""
        self._qimg = None
        self._mask = None
        self._overlay = None
        self._mask_visible = False
        self._markers = []
        self._marker_colors = None
        self._caption = ""
        self._error = ""
        self.update()

    # ----------------------------------------------------------- overlay
    def _rebuild_overlay(self) -> None:
        self._overlay = None
        if self._qimg is None or self._mask is None:
            return
        h, w = self._qimg.height(), self._qimg.width()
        up = _bilinear_upscale(self._mask, h, w)
        tint = QColor(COLORS["mask_overlay"])
        rgba = np.zeros((h, w, 4), dtype=np.uint8)
        rgba[..., 0] = tint.red()
        rgba[..., 1] = tint.green()
        rgba[..., 2] = tint.blue()
        rgba[..., 3] = (up * (_MASK_ALPHA * 255.0)).astype(np.uint8)
        rgba = np.ascontiguousarray(rgba)
        self._overlay = QImage(rgba.data, w, h, 4 * w,
                               QImage.Format_RGBA8888).copy()

    # ------------------------------------------------------------ Qt plumbing
    def sizeHint(self) -> QSize:
        return QSize(360, 360)

    def minimumSizeHint(self) -> QSize:
        return QSize(160, 160)

    # -------------------------------------------------------------- painting
    def _target_rect(self) -> QRectF:
        """Image rect zoomed-to-fit with aspect ratio preserved."""
        assert self._qimg is not None
        iw, ih = self._qimg.width(), self._qimg.height()
        vw, vh = self.width(), self.height()
        scale = min(vw / iw, vh / ih)
        w, h = iw * scale, ih * scale
        return QRectF((vw - w) / 2.0, (vh - h) / 2.0, w, h)

    def paintEvent(self, event) -> None:  # noqa: N802
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        painter.setRenderHint(QPainter.SmoothPixmapTransform)
        painter.fillRect(self.rect(), QColor(COLORS["scan_bg"]))

        if self._qimg is None:
            error = bool(self._error)
            painter.setPen(QColor(COLORS["danger"] if error
                                  else COLORS["text_faint"]))
            font = QFont(FONTS["family"], FONTS["size_base"])
            painter.setFont(font)
            painter.drawText(self.rect(), Qt.AlignCenter,
                             self._error if error else "No B-scan loaded")
            painter.end()
            return

        target = self._target_rect()
        painter.drawImage(target, self._qimg)
        if self._mask_visible and self._overlay is not None:
            painter.drawImage(target, self._overlay)

        # 1px frame so the scan reads against the black background.
        painter.setPen(QColor(COLORS["border"]))
        painter.setBrush(Qt.NoBrush)
        painter.drawRect(target)

        self._draw_overlays(painter)
        painter.end()

    def _draw_overlays(self, painter: QPainter) -> None:
        font = QFont(FONTS["family"], FONTS["size_small"])
        painter.setFont(font)
        fm = painter.fontMetrics()

        def _chip(rect: QRectF, text: str) -> None:
            bg = QColor(COLORS["scan_bg"])
            bg.setAlpha(170)
            painter.setPen(Qt.NoPen)
            painter.setBrush(bg)
            painter.drawRoundedRect(rect, 4, 4)
            painter.setPen(QColor(COLORS["text_dim"]))
            painter.drawText(rect, Qt.AlignCenter, text)

        if self._caption:
            w = fm.horizontalAdvance(self._caption) + 14
            h = fm.height() + 6
            _chip(QRectF(8, 8, w, h), self._caption)

        if self._markers:
            text = "slices " + " · ".join(str(i) for i in self._markers)
            w = fm.horizontalAdvance(text) + 14
            h = fm.height() + 6
            _chip(QRectF(8, self.height() - h - 8, w, h), text)


if __name__ == "__main__":  # demo harness for screenshot review
    import sys

    from PySide6.QtWidgets import QApplication, QVBoxLayout, QWidget

    from ..theme import qss

    rng = np.random.default_rng(7)
    app = QApplication(sys.argv)
    app.setStyleSheet(qss())
    win = QWidget()
    win.setObjectName("root")
    win.setWindowTitle("OctCanvas demo")
    layout = QVBoxLayout(win)
    canvas = OctCanvas()

    img = rng.integers(0, 70, (224, 224), dtype=np.uint8)
    yy = np.arange(224)[:, None]
    img = np.clip(img + 90 * np.exp(-((yy - 90) ** 2) / 900.0)
                  + 70 * np.exp(-((yy - 150) ** 2) / 500.0), 0, 255).astype(np.uint8)
    mask = np.zeros((128, 128), dtype=np.uint8)
    yy2, xx2 = np.mgrid[0:128, 0:128]
    mask[((yy2 - 70) ** 2) / 900.0 + ((xx2 - 60) ** 2) / 1600.0 < 1.0] = 1

    canvas.set_image(img)
    canvas.set_mask(mask, visible=True)
    canvas.set_markers([64, 128, 190])
    canvas.set_caption("B-scan 112 / 224 — evaluation overlay")
    layout.addWidget(canvas)
    win.resize(520, 520)
    win.show()
    sys.exit(app.exec())
