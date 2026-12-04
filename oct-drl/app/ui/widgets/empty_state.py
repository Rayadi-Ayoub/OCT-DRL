"""Empty / error / loading state panels.

Centered, dimmed, card-styled placeholders so the GUI never shows a
blank pane or a raw traceback. LoadingState carries an indeterminate
QProgressBar for long-running frozen-pipeline work.
"""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QFrame, QLabel, QProgressBar, QVBoxLayout

from ..theme import COLORS, FONTS, METRICS


class _StatePanel(QFrame):
    """Shared centered card layout: icon, title, message, optional extra."""

    def __init__(self, icon_text: str, title: str, message: str,
                 icon_color: str, parent=None):
        super().__init__(parent)
        self.setProperty("class", "card")
        m = METRICS
        self.setStyleSheet(
            f"_StatePanel {{ background: {COLORS['surface_alt']};"
            f" border: 1px solid {COLORS['border']};"
            f" border-radius: {m['card_radius']}px; }}")

        outer = QVBoxLayout(self)
        outer.setContentsMargins(m["card_pad"] * 2, m["card_pad"] * 2,
                                 m["card_pad"] * 2, m["card_pad"] * 2)
        outer.addStretch(1)

        self._icon = QLabel(icon_text)
        self._icon.setAlignment(Qt.AlignCenter)
        self._icon.setStyleSheet(
            f"color: {icon_color}; font-size: {FONTS['size_display']}pt;"
            " border: none; background: transparent;")
        outer.addWidget(self._icon)

        self._title = QLabel(title)
        self._title.setAlignment(Qt.AlignCenter)
        self._title.setStyleSheet(
            f"color: {COLORS['text']}; font-size: {FONTS['size_h2']}pt;"
            " font-weight: 600; border: none; background: transparent;")
        outer.addWidget(self._title)

        self._message = QLabel(message)
        self._message.setAlignment(Qt.AlignCenter)
        self._message.setWordWrap(True)
        self._message.setStyleSheet(
            f"color: {COLORS['text_dim']}; font-size: {FONTS['size_base']}pt;"
            " border: none; background: transparent;")
        outer.addWidget(self._message)

        self._extra_layout = QVBoxLayout()
        self._extra_layout.setSpacing(8)
        outer.addLayout(self._extra_layout)
        outer.addStretch(1)

    def title(self) -> str:  # type: ignore[override]
        return self._title.text()

    def message(self) -> str:
        return self._message.text()

    def set_message(self, message: str) -> None:
        self._message.setText(message)


class EmptyState(_StatePanel):
    """Placeholder for a pane with no data yet."""

    def __init__(self, icon_text: str, title: str, message: str, parent=None):
        super().__init__(icon_text, title, message,
                         icon_color=COLORS["text_faint"], parent=parent)


class ErrorState(_StatePanel):
    """Polished presentation of an expected application error."""

    def __init__(self, title: str, message: str, icon_text: str = "⚠",
                 parent=None):
        super().__init__(icon_text, title, message,
                         icon_color=COLORS["danger"], parent=parent)


class LoadingState(_StatePanel):
    """Indeterminate progress placeholder for long-running work."""

    def __init__(self, message: str, title: str = "Working…",
                 icon_text: str = "…", parent=None):
        super().__init__(icon_text, title, message,
                         icon_color=COLORS["accent"], parent=parent)
        bar = QProgressBar()
        bar.setRange(0, 0)  # indeterminate
        bar.setFixedWidth(240)
        bar.setTextVisible(False)
        row = self._extra_layout
        row.setAlignment(Qt.AlignCenter)
        row.addWidget(bar, alignment=Qt.AlignCenter)
        self._progress = bar

    def progress_bar(self) -> QProgressBar:
        return self._progress


if __name__ == "__main__":  # demo harness for screenshot review
    import sys

    from PySide6.QtWidgets import QApplication, QHBoxLayout, QWidget

    from ..theme import qss

    app = QApplication(sys.argv)
    app.setStyleSheet(qss())
    win = QWidget()
    win.setObjectName("root")
    win.setWindowTitle("State panels demo")
    row = QHBoxLayout(win)
    row.addWidget(EmptyState("▦", "No volume selected",
                             "Choose a volume in the Dataset page to inspect "
                             "its B-scans."))
    row.addWidget(ErrorState("Episode failed",
                             "Checkpoint hash mismatch — the frozen "
                             "model was not loaded."))
    row.addWidget(LoadingState("Running greedy episode on AMD0803…"))
    win.resize(960, 320)
    win.show()
    sys.exit(app.exec())
