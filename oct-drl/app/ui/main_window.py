"""Main window shell: sidebar navigation, page stack and status bar."""

from __future__ import annotations

from importlib import import_module
from typing import Any, Optional, Type

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QButtonGroup, QHBoxLayout, QLabel, QMainWindow, QStackedWidget,
    QToolButton, QVBoxLayout, QWidget,
)

from app import __version__
from app.ui.pages.about import AboutPage
from app.ui.pages.base import PageBase
from app.ui.pages.dashboard import DashboardPage
from app.ui.theme import COLORS, METRICS

WINDOW_TITLE = "OCT-DRL Studio — Research Prototype"

# (page key, sidebar label, module, class) — module/class None means the page
# is built locally by this shell module.
_PAGE_SPECS = (
    ("dashboard", "Dashboard", None, None),
    ("dataset", "Dataset", "app.ui.pages.dataset", "DatasetPage"),
    ("viewer", "Volume Viewer", "app.ui.pages.viewer", "ViewerPage"),
    ("agent", "Agent Lab", "app.ui.pages.agent", "AgentPage"),
    ("results", "Results", "app.ui.pages.results", "ResultsPage"),
    ("about", "About", None, None),
)


class PlaceholderPage(PageBase):
    """Fallback stub shown when an optional page module is unavailable.

    The import failure is shown on the page itself (never console-only):
    a faint, selectable detail line carries the error text.
    """

    def __init__(self, page_title: str, detail: str = "",
                 parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.title = page_title
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        head = QLabel(page_title)
        head.setProperty("class", "h1")
        layout.addWidget(head)
        note = QLabel("This page is under construction.")
        note.setProperty("class", "dim")
        layout.addWidget(note)
        if detail:
            error = QLabel(f"Reason: {detail}")
            error.setProperty("class", "faint")
            error.setWordWrap(True)
            error.setTextInteractionFlags(
                Qt.TextInteractionFlag.TextSelectableByMouse)
            layout.addWidget(error)
            self.error_detail = error
        layout.addStretch(1)


def _resolve_page_class(module_name: str,
                        class_name: str) -> tuple[Optional[Type[PageBase]], str]:
    """Import an optional page class; return (cls, error_detail).

    A missing module yields the placeholder page; a module that exists but
    fails to import for any other reason is a real regression — the
    traceback is logged (never silently swallowed) and its text is handed
    to the placeholder so the failure is visible in the UI.
    """
    try:
        module = import_module(module_name)
    except (ImportError, ModuleNotFoundError) as exc:
        return None, f"page module unavailable: {exc}"
    except Exception:
        import traceback
        text = traceback.format_exc().strip()
        traceback.print_exc()
        return None, f"page failed to import:\n{text}"
    cls = getattr(module, class_name, None)
    if isinstance(cls, type):
        return cls, ""
    return None, f"class {class_name} not found in {module_name}"


class _ApiIndicator(QWidget):
    """Small dot + text status indicator fed by AppController.api_status."""

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(6)
        self.dot = QLabel("●")
        self.dot.setStyleSheet(f"color: {COLORS['text_faint']};")
        layout.addWidget(self.dot)
        self.text = QLabel("API offline")
        self.text.setProperty("class", "faint")
        layout.addWidget(self.text)
        layout.addStretch(1)

    def set_status(self, running: bool, text: str) -> None:
        color = COLORS["ok"] if running else COLORS["text_faint"]
        self.dot.setStyleSheet(f"color: {color};")
        self.text.setText(text)


class MainWindow(QMainWindow):
    """Application shell: sidebar nav, stacked pages, status bar."""

    def __init__(self, controller: Any, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._controller = controller
        self.setWindowTitle(WINDOW_TITLE)
        self.setMinimumSize(1180, 760)
        self.resize(1440, 900)

        root = QWidget(self)
        root.setObjectName("root")
        self.setCentralWidget(root)
        shell = QHBoxLayout(root)
        shell.setContentsMargins(0, 0, 0, 0)
        shell.setSpacing(0)

        shell.addWidget(self._build_sidebar())

        content = QWidget()
        content_layout = QVBoxLayout(content)
        margin = METRICS["page_margin"]
        content_layout.setContentsMargins(margin, margin, margin, margin)
        content_layout.setSpacing(0)
        self.stack = QStackedWidget(content)
        content_layout.addWidget(self.stack)
        shell.addWidget(content, 1)

        self.pages: dict[str, PageBase] = {}
        self._build_pages()
        self._build_statusbar()

        controller.api_status.connect(self.api_indicator.set_status)
        controller.dataset_changed.connect(self._on_dataset_changed)
        controller.volume_changed.connect(self._on_volume_changed)
        controller.model_changed.connect(self._on_model_changed)

        self.nav_buttons[0].setChecked(True)
        self._switch_page(0)

    # ------------------------------------------------------------- sidebar
    def _build_sidebar(self) -> QWidget:
        sidebar = QWidget(self)
        sidebar.setObjectName("sidebar")
        # Minimum-width column (never fixed): the sidebar keeps its design
        # width but the shell can still lay out smaller windows without
        # clipping the content area.
        sidebar.setMinimumWidth(METRICS["sidebar_w"])
        layout = QVBoxLayout(sidebar)
        layout.setContentsMargins(12, 16, 12, 12)
        layout.setSpacing(4)

        title = QLabel("OCT-DRL Studio")
        title.setProperty("class", "h2")
        layout.addWidget(title)
        version = QLabel(f"v{__version__} · research build")
        version.setProperty("class", "faint")
        layout.addWidget(version)
        layout.addSpacing(12)

        self.nav_group = QButtonGroup(sidebar)
        self.nav_group.setExclusive(True)
        self.nav_buttons: list[QToolButton] = []
        for index, (_key, label, _module, _cls) in enumerate(_PAGE_SPECS):
            btn = QToolButton(sidebar)
            btn.setText(label)
            btn.setProperty("class", "nav")
            btn.setCheckable(True)
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            btn.clicked.connect(lambda _checked=False, i=index: self._switch_page(i))
            self.nav_group.addButton(btn, index)
            layout.addWidget(btn)
            self.nav_buttons.append(btn)
        layout.addStretch(1)

        self.api_indicator = _ApiIndicator(sidebar)
        layout.addWidget(self.api_indicator)

        chip = QLabel("Research Prototype")
        chip.setAlignment(Qt.AlignmentFlag.AlignCenter)
        chip.setStyleSheet(
            f"color: {COLORS['warn']}; border: 1px solid {COLORS['warn']};"
            " border-radius: 6px; padding: 3px 8px; font-size: 8pt;"
        )
        chip.setToolTip("Not for clinical diagnostic use.")
        layout.addWidget(chip)
        self.disclaimer_chip = chip
        return sidebar

    # --------------------------------------------------------------- pages
    def _build_pages(self) -> None:
        for key, label, module_name, class_name in _PAGE_SPECS:
            if key == "dashboard":
                page: PageBase = DashboardPage()
            elif key == "about":
                page = AboutPage()
            else:
                cls, detail = _resolve_page_class(module_name, class_name)
                page = cls() if cls is not None else PlaceholderPage(label, detail)
            page.set_controller(self._controller)
            self.pages[key] = page
            self.stack.addWidget(page)

    def _switch_page(self, index: int) -> None:
        self.stack.setCurrentIndex(index)
        if not self.nav_buttons[index].isChecked():
            self.nav_buttons[index].setChecked(True)
        page = self.stack.currentWidget()
        if isinstance(page, PageBase):
            page.on_show()

    def show_page(self, key: str) -> None:
        """Public navigation hook: switch to the page registered as ``key``."""
        keys = [spec[0] for spec in _PAGE_SPECS]
        if key in keys:
            self._switch_page(keys.index(key))

    def page(self, key: str) -> PageBase:
        return self.pages[key]

    # ----------------------------------------------------------- status bar
    def _build_statusbar(self) -> None:
        bar = self.statusBar()
        self.status_dataset = QLabel("Dataset: —")
        self.status_volume = QLabel("Volume: —")
        self.status_model = QLabel("Model: —")
        for lbl in (self.status_dataset, self.status_volume, self.status_model):
            lbl.setProperty("class", "dim")
            bar.addPermanentWidget(lbl)
        bar.showMessage("Ready", 3000)

    def _on_dataset_changed(self, info: Any) -> None:
        self.status_dataset.setText(f"Dataset: {info.name}")

    def _on_volume_changed(self, info: Any) -> None:
        self.status_volume.setText(f"Volume: {info.volume_id}")

    def _on_model_changed(self, card: Any) -> None:
        self.status_model.setText(f"Model: {card.model_id}")

    # -------------------------------------------------------------- teardown
    def closeEvent(self, event) -> None:  # noqa: N802 - Qt override
        for page in self.pages.values():
            try:
                page.shutdown()
            except Exception:
                pass  # never block application exit
        self._controller.shutdown()
        super().closeEvent(event)
