"""Qt-side controllers and workers binding the UI to an AppServices instance.

``AppController`` is the single QObject seam between the widgets and the
service facade. It accepts ANY object satisfying the
:class:`app.core.services.AppServices` interface — tests bind fakes; the
real backend is constructed lazily in :mod:`app.ui.app` so that importing
this module never pulls in torch or the scientific ``src`` package.

Threading rules (per app/ARCHITECTURE.md):

- Slow calls (episode runs, API serving) live in QThread workers.
- Workers are cancelled cooperatively via ``requestInterruption()`` —
  ``QThread.terminate()`` is never used.
- The GUI thread is never blocked: shutdown waits are bounded and only run
  on application teardown.
"""

from __future__ import annotations

from typing import Any, Callable, Optional

from PySide6.QtCore import QThread, Signal, QObject

from app.core.schemas import EpisodeResult, TrajectoryStep

DEFAULT_API_PORT = 8765


class EpisodeCancelled(Exception):
    """Raised inside a worker step callback to abort an episode promptly."""


class Worker(QThread):
    """Generic QThread running one blocking callable off the GUI thread.

    Cancellation is cooperative: call :meth:`cancel` (which only sets the
    interruption flag); the callable should poll :meth:`is_cancelled` or the
    ``is_cancelled`` keyword callback when it can abort safely.
    """

    result = Signal(object)
    error = Signal(str)

    def __init__(
        self,
        fn: Callable[..., Any],
        *args: Any,
        parent: Optional[QObject] = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(parent)
        self._fn = fn
        self._args = args
        self._kwargs = kwargs

    def cancel(self) -> None:
        """Request cooperative cancellation. Never blocks, never kills."""
        self.requestInterruption()

    def is_cancelled(self) -> bool:
        return self.isInterruptionRequested()

    def run(self) -> None:  # noqa: D102 - Qt override
        try:
            out = self._fn(*self._args, **self._kwargs)
        except EpisodeCancelled:
            return
        except Exception as exc:  # surfaced to the UI as polished text
            self.error.emit(str(exc))
            return
        if not self.isInterruptionRequested():
            self.result.emit(out)


class EpisodeWorker(QThread):
    """Runs ONE greedy frozen episode in the background.

    Every :class:`TrajectoryStep` produced by ``services.run_episode``'s
    ``on_step`` callback is re-emitted as ``episode_step`` for live UI
    playback. The callback polls the interruption flag so cancellation
    aborts the episode between steps without killing the thread.
    """

    episode_step = Signal(TrajectoryStep)
    episode_done = Signal(EpisodeResult)
    episode_error = Signal(str)
    episode_cancelled = Signal()

    def __init__(
        self,
        services: Any,
        dataset_id: str,
        volume_id: str,
        model_id: str,
        start_pos: Optional[int] = None,
        parent: Optional[QObject] = None,
    ) -> None:
        super().__init__(parent)
        self._services = services
        self._dataset_id = dataset_id
        self._volume_id = volume_id
        self._model_id = model_id
        self._start_pos = start_pos

    def cancel(self) -> None:
        """Request cooperative cancellation (honored at the next step)."""
        self.requestInterruption()

    def _on_step(self, step: TrajectoryStep) -> None:
        if self.isInterruptionRequested():
            raise EpisodeCancelled()
        self.episode_step.emit(step)

    def run(self) -> None:  # noqa: D102 - Qt override
        try:
            result = self._services.run_episode(
                self._dataset_id,
                self._volume_id,
                self._model_id,
                start_pos=self._start_pos,
                on_step=self._on_step,
            )
        except EpisodeCancelled:
            self.episode_cancelled.emit()
            return
        except Exception as exc:  # typed AppError or backend failure alike
            self.episode_error.emit(str(exc))
            return
        if not self.isInterruptionRequested():
            self.episode_done.emit(result)


class ApiServerWorker(QThread):
    """Hosts the FastAPI server (uvicorn) in a background thread.

    Both uvicorn and :mod:`app.api.server` are imported lazily inside
    :meth:`run` so the desktop application works with neither installed.
    """

    failed = Signal(str)

    def __init__(self, services: Any, port: int = DEFAULT_API_PORT,
                 parent: Optional[QObject] = None) -> None:
        super().__init__(parent)
        self._services = services
        self._port = port
        self._server: Any = None

    @property
    def port(self) -> int:
        return self._port

    def run(self) -> None:  # noqa: D102 - Qt override
        try:
            import uvicorn  # lazy: optional dependency

            from app.api.server import create_app as create_api_app
        except Exception as exc:
            self.failed.emit(f"API server unavailable: {exc}")
            return
        try:
            config = uvicorn.Config(
                create_api_app(self._services),
                host="127.0.0.1",
                port=self._port,
                log_level="warning",
            )
            self._server = uvicorn.Server(config)
            self._server.run()
        except Exception as exc:
            self.failed.emit(str(exc))

    def stop(self) -> None:
        """Ask uvicorn to exit and wait briefly for the thread to finish."""
        if self._server is not None:
            self._server.should_exit = True
        self.wait(3000)


class AppController(QObject):
    """Binds an AppServices-compatible object to the UI shell.

    Provides cached accessors over the facade, the current
    dataset/volume/model selection (with change signals), episode execution
    via :class:`EpisodeWorker`, and optional FastAPI server lifecycle.
    """

    dataset_changed = Signal(object)   # DatasetInfo
    volume_changed = Signal(object)    # VolumeInfo
    model_changed = Signal(object)     # ModelCard

    episode_step = Signal(TrajectoryStep)
    episode_done = Signal(EpisodeResult)
    episode_error = Signal(str)
    episode_cancelled = Signal()

    api_status = Signal(bool, str)     # (running, human-readable text)

    def __init__(self, services: Any, parent: Optional[QObject] = None) -> None:
        super().__init__(parent)
        self._services = services
        self._datasets: Optional[list] = None
        self._models: Optional[list] = None
        self._provenance: Optional[Any] = None
        self._volumes: dict[str, list] = {}
        self._dataset: Optional[Any] = None
        self._volume: Optional[Any] = None
        self._model: Optional[Any] = None
        self._episode_worker: Optional[EpisodeWorker] = None
        self._api_worker: Optional[ApiServerWorker] = None
        # Last finished episode, shared between Agent Lab and Results.
        # Declared here so the hand-off is part of the controller contract.
        self.last_episode: Optional[EpisodeResult] = None

    # ------------------------------------------------------------- facade
    @property
    def services(self) -> Any:
        return self._services

    def datasets(self) -> list:
        if self._datasets is None:
            self._datasets = list(self._services.list_datasets())
        return self._datasets

    def invalidate_datasets(self) -> None:
        """Drop the cached dataset list (e.g. after registering an external
        dataset) so the next access re-queries the services."""
        self._datasets = None

    def models(self) -> list:
        if self._models is None:
            self._models = list(self._services.list_models())
        return self._models

    def provenance(self) -> Any:
        if self._provenance is None:
            self._provenance = self._services.get_provenance()
        return self._provenance

    def volumes(self, dataset_id: str) -> list:
        if dataset_id not in self._volumes:
            self._volumes[dataset_id] = list(self._services.list_volumes(dataset_id))
        return self._volumes[dataset_id]

    # ---------------------------------------------------------- selection
    @property
    def current_dataset(self) -> Optional[Any]:
        return self._dataset

    @property
    def current_volume(self) -> Optional[Any]:
        return self._volume

    @property
    def current_model(self) -> Optional[Any]:
        return self._model

    def set_dataset(self, dataset_id: str) -> Any:
        info = self._services.get_dataset(dataset_id)
        self._dataset = info
        # A volume from another dataset is not a valid selection anymore:
        # clear it so cross-dataset episode requests cannot be mismatched.
        if self._volume is not None and self._volume.dataset_id != dataset_id:
            self._volume = None
            self.volume_changed.emit(None)
        self.dataset_changed.emit(info)
        return info

    def set_volume(self, dataset_id: str, volume_id: str) -> Any:
        info = self._services.get_volume(dataset_id, volume_id)
        self._volume = info
        self.volume_changed.emit(info)
        return info

    def set_model(self, model_id: str) -> Any:
        for card in self.models():
            if card.model_id == model_id:
                self._model = card
                self.model_changed.emit(card)
                return card
        from app.core.schemas import UnknownModelError
        raise UnknownModelError(f"Unknown model: {model_id}")

    # ------------------------------------------------------------ episodes
    def start_episode(
        self,
        dataset_id: str,
        volume_id: str,
        model_id: str,
        start_pos: Optional[int] = None,
    ) -> EpisodeWorker:
        """Launch one greedy episode in the background.

        The worker's signals are re-emitted on this controller so pages can
        connect to a single, stable emitter.
        """
        self.cancel_episode()
        worker = EpisodeWorker(
            self._services, dataset_id, volume_id, model_id, start_pos, parent=self
        )
        # Relay only the CURRENT worker's signals: a superseded (cancelled)
        # worker may still deliver late events, and pages must never see
        # them as belonging to the new run.
        worker.episode_step.connect(
            lambda step, w=worker: self._relay_episode(w, self.episode_step, step))
        worker.episode_done.connect(
            lambda result, w=worker: self._relay_episode(w, self.episode_done, result))
        worker.episode_error.connect(
            lambda message, w=worker: self._relay_episode(w, self.episode_error, message))
        worker.episode_cancelled.connect(
            lambda w=worker: self._relay_episode_cancelled(w))
        worker.finished.connect(lambda w=worker: self._on_episode_thread_finished(w))
        self._episode_worker = worker
        worker.start()
        return worker

    def _relay_episode(self, worker: EpisodeWorker, signal: Any, payload: Any) -> None:
        if worker is self._episode_worker:
            signal.emit(payload)

    def _relay_episode_cancelled(self, worker: EpisodeWorker) -> None:
        if worker is self._episode_worker:
            self.episode_cancelled.emit()

    def cancel_episode(self) -> None:
        """Request cooperative cancellation of any running episode."""
        worker = self._episode_worker
        if worker is not None and worker.isRunning():
            worker.cancel()

    def episode_running(self) -> bool:
        return self._episode_worker is not None and self._episode_worker.isRunning()

    def _on_episode_thread_finished(self, worker: EpisodeWorker) -> None:
        # Bounded wait only; the thread already finished its run() here.
        worker.wait(2000)
        if worker is self._episode_worker:
            self._episode_worker = None

    # ----------------------------------------------------------------- API
    def start_api(self, port: int = DEFAULT_API_PORT) -> bool:
        """Start the FastAPI server in a background thread (lazy imports)."""
        if self._api_worker is not None and self._api_worker.isRunning():
            return True
        worker = ApiServerWorker(self._services, port=port, parent=self)
        worker.failed.connect(self._on_api_failed)
        worker.started.connect(
            lambda: self.api_status.emit(True, f"API http://127.0.0.1:{port}")
        )
        self._api_worker = worker
        worker.start()
        return True

    def stop_api(self) -> None:
        worker = self._api_worker
        if worker is not None:
            if worker.isRunning():
                worker.stop()
            self._api_worker = None
        self.api_status.emit(False, "API offline")

    def api_running(self) -> bool:
        return self._api_worker is not None and self._api_worker.isRunning()

    def _on_api_failed(self, message: str) -> None:
        self.api_status.emit(False, "API offline")

    # ------------------------------------------------------------ teardown
    def shutdown(self) -> None:
        """Cooperative, bounded shutdown of all background workers."""
        self.cancel_episode()
        worker = self._episode_worker
        if worker is not None and worker.isRunning():
            worker.wait(3000)
        self._episode_worker = None
        if self._api_worker is not None and self._api_worker.isRunning():
            self._api_worker.stop()
        self._api_worker = None
