"""Common page base class for the OCT-DRL Studio shell."""

from __future__ import annotations

from typing import Any, Optional

from PySide6.QtWidgets import QWidget


class PageBase(QWidget):
    """Base class for all main-window pages.

    Lifecycle hooks (all optional overrides):

    - :meth:`set_controller` — called once by the shell with the shared
      controller; stores it and triggers :meth:`refresh`.
    - :meth:`on_show` — called by the shell every time the page becomes the
      current page of the stack.
    - :meth:`refresh` — re-pull data from the controller/services.
    """

    #: Short human title used by the sidebar and tests.
    title: str = "Page"

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._controller: Optional[Any] = None

    @property
    def controller(self) -> Optional[Any]:
        return self._controller

    def set_controller(self, controller: Any) -> None:
        self._controller = controller
        self.refresh()

    def on_show(self) -> None:
        """Hook: page is now visible in the stack."""

    def refresh(self) -> None:
        """Hook: re-read controller/services state into the widgets."""

    def shutdown(self) -> None:
        """Hook: stop page-owned background work before app exit.

        Pages that keep a ``self._workers`` list of ``Worker`` QThreads get
        cooperative cancellation + bounded joins for free; override for
        custom cleanup (and stop any timers first).
        """
        stop_timer = getattr(self, "_play_timer", None)
        if stop_timer is not None:
            stop_timer.stop()
        workers = getattr(self, "_workers", None)
        if workers:
            for worker in list(workers):
                worker.cancel()
            for worker in list(workers):
                worker.wait(2000)
            workers.clear()
