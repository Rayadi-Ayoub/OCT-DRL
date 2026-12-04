"""QApplication bootstrap for OCT-DRL Studio.

Importing this module never loads the scientific backend: the concrete
``AppServices`` implementation (torch, datasets, checkpoints) is constructed
lazily inside :func:`default_services`, which only runs when the desktop app
is started without an externally supplied services object (tests and tools
pass fakes).
"""

from __future__ import annotations

import sys
from typing import Any, Optional, Sequence

from PySide6.QtWidgets import QApplication

from app import __version__
from app.ui import theme


def create_app(argv: Optional[Sequence[str]] = None) -> QApplication:
    """Create (or return) the QApplication with the dark theme applied."""
    existing = QApplication.instance()
    if existing is not None:
        return existing  # type: ignore[return-value]
    app = QApplication(list(argv) if argv is not None else sys.argv)
    app.setApplicationName("OCT-DRL Studio")
    app.setApplicationVersion(__version__)
    app.setOrganizationName("OCT-DRL")
    app.setStyleSheet(theme.qss())
    return app


def default_services() -> Any:
    """Construct the real AppServices backend (lazy, heavyweight).

    Imported here — never at module import time — so that the UI shell,
    its tests and the launcher work without torch or the scientific stack.
    """
    from app.core import backend  # noqa: PLC0415 - intentional lazy import

    for factory in ("create_services", "build_services", "default_services"):
        fn = getattr(backend, factory, None)
        if callable(fn):
            return fn()
    for cls_name in ("BackendServices", "AppBackend", "Backend"):
        cls = getattr(backend, cls_name, None)
        if isinstance(cls, type):
            return cls()
    raise RuntimeError(
        "app.core.backend does not expose a known AppServices factory "
        "(create_services/build_services/default_services or a backend class)."
    )


def run(services: Optional[Any] = None, argv: Optional[Sequence[str]] = None,
        with_api: bool = False, api_port: int = 8765) -> int:
    """Start the desktop application; returns the Qt exit code."""
    from app.ui.controllers import AppController
    from app.ui.main_window import MainWindow

    app = create_app(argv)
    if services is None:
        services = default_services()
    controller = AppController(services)
    if with_api:
        controller.start_api(port=api_port)
    window = MainWindow(controller)
    window.show()
    try:
        return app.exec()
    finally:
        controller.shutdown()
