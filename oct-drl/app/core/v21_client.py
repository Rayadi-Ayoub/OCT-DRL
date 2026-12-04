"""Client side of the V2.1 ("M1") subprocess worker.

``V21Worker`` owns a persistent child process running
``app/core/v21_worker.py`` with ``PYTHONPATH=<v21_root>`` and
``cwd=<v21_root>`` — the frozen ``v21_finalization`` tree. The two trees
ship colliding top-level ``src`` packages, so no V2.1 scientific code ever
executes in this process; the child speaks JSON lines on stdin/stdout.

Root resolution: the environment variable ``OCT_DRL_V21_ROOT`` wins; the
fallback is :data:`DEFAULT_V21_ROOT`.

Lifecycle: the child starts lazily on the first V2.1 episode, restarts on
the next request after a crash, and is terminated by :meth:`V21Worker.shutdown`
(tied to services shutdown, plus an atexit safety net). All calls are
serialized by one lock — the child processes one command at a time.
"""

from __future__ import annotations

import atexit
import json
import os
import subprocess
import sys
import threading
from pathlib import Path
from typing import Callable, Optional

from .schemas import AppError

ENV_VAR_V21_ROOT = "OCT_DRL_V21_ROOT"
DEFAULT_V21_ROOT = Path("C:/Users/you/Desktop/Drlkimi/v21_finalization")

_WORKER_SCRIPT = Path(__file__).resolve().with_name("v21_worker.py")

StepDictCallback = Callable[[dict], None]


def resolve_v21_root() -> Path:
    """The frozen v21_finalization root (env var wins over the default)."""
    raw = os.environ.get(ENV_VAR_V21_ROOT)
    return Path(raw) if raw else DEFAULT_V21_ROOT


def v21_available() -> bool:
    """Whether the V2.1 tree is present (root + worker prerequisites)."""
    root = resolve_v21_root()
    return (root / "configs" / "m1_fractional.json").is_file()


class V21Worker:
    """One persistent V2.1 worker child process.

    Args:
        root: v21_finalization root; defaults to :func:`resolve_v21_root`.
        python_exe: interpreter for the child; defaults to this one.
        popen: process factory (tests inject fakes); must accept the
            ``subprocess.Popen`` keyword arguments used here.
    """

    def __init__(
        self,
        root: str | Path | None = None,
        python_exe: str | None = None,
        popen=None,
    ) -> None:
        self._root = Path(root) if root is not None else resolve_v21_root()
        self._python = python_exe or sys.executable
        self._popen = popen or subprocess.Popen
        self._proc: Optional[subprocess.Popen] = None
        self._lock = threading.Lock()
        self._atexit_registered = False

    # ------------------------------------------------------------ properties
    @property
    def root(self) -> Path:
        return self._root

    @property
    def running(self) -> bool:
        return self._proc is not None and self._proc.poll() is None

    # ------------------------------------------------------------ lifecycle
    def _drop_dead(self) -> None:
        if self._proc is not None and self._proc.poll() is not None:
            self._proc = None

    def _start(self) -> None:
        if not self._root.is_dir():
            raise AppError(
                f"V2.1 root not found: {self._root} — set the "
                f"{ENV_VAR_V21_ROOT} environment variable to the frozen "
                "v21_finalization tree")
        env = dict(os.environ)
        # EXACTLY the v21 root: the oct-drl tree must never be importable
        # in the child (top-level `src` namespace collision).
        env["PYTHONPATH"] = str(self._root)
        try:
            proc = self._popen(
                [self._python, "-u", str(_WORKER_SCRIPT)],
                cwd=str(self._root),
                env=env,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                text=True,
                bufsize=1,
            )
        except OSError as exc:
            raise AppError(f"failed to start the V2.1 worker: {exc}") from exc
        self._proc = proc
        if not self._atexit_registered:
            atexit.register(self._terminate_quietly)
            self._atexit_registered = True
        try:
            self._request({"cmd": "init"}, on_step=None)
        except Exception:
            self._terminate_quietly()
            raise

    def _ensure_started(self) -> None:
        self._drop_dead()
        if self._proc is None:
            self._start()

    def shutdown(self) -> None:
        """Politely shut the child down (terminate on timeout)."""
        with self._lock:
            self._shutdown_locked()

    def _shutdown_locked(self) -> None:
        proc = self._proc
        if proc is None:
            return
        self._proc = None
        try:
            if proc.poll() is None:
                try:
                    proc.stdin.write(json.dumps({"cmd": "shutdown"}) + "\n")
                    proc.stdin.flush()
                    proc.wait(timeout=5)
                except Exception:
                    proc.terminate()
                    try:
                        proc.wait(timeout=5)
                    except Exception:
                        proc.kill()
        finally:
            for stream in (proc.stdin, proc.stdout):
                try:
                    if stream:
                        stream.close()
                except Exception:
                    pass

    def _terminate_quietly(self) -> None:
        try:
            self._shutdown_locked()
        except Exception:
            pass

    # -------------------------------------------------------------- protocol
    def _read_line(self) -> dict:
        proc = self._proc
        line = proc.stdout.readline()
        if not line:
            code = proc.poll()
            self._proc = None  # dead; the next call restarts lazily
            raise AppError(
                f"the V2.1 worker terminated unexpectedly (exit code "
                f"{code}); the episode was aborted — retry to start a fresh "
                "worker")
        try:
            return json.loads(line)
        except json.JSONDecodeError as exc:
            raise AppError(
                f"the V2.1 worker sent a malformed message: {line!r}") from exc

    def _request(self, cmd: dict,
                 on_step: Optional[StepDictCallback]) -> dict:
        """Send one command; stream step lines; return the terminal payload.

        Returns the ``{"type": "ready", ...}`` / ``{"type": "done"}`` result
        body; raises AppError on an ``error`` message or a broken pipe.
        """
        proc = self._proc
        try:
            proc.stdin.write(json.dumps(cmd) + "\n")
            proc.stdin.flush()
        except (BrokenPipeError, OSError, ValueError) as exc:
            self._proc = None
            raise AppError(
                f"the V2.1 worker pipe is broken ({exc}); the episode was "
                "aborted — retry to start a fresh worker") from exc
        while True:
            msg = self._read_line()
            mtype = msg.get("type")
            if mtype == "step":
                if on_step is not None:
                    on_step(msg["step"])
            elif mtype == "ready":
                return msg
            elif mtype == "done":
                return msg["result"]
            elif mtype == "error":
                raise AppError(f"V2.1 worker error: {msg.get('message')}")
            else:
                raise AppError(
                    f"the V2.1 worker sent an unexpected message: {msg!r}")

    # --------------------------------------------------------------- episodes
    def run_episode(
        self,
        model_id: str,
        volume: str,
        start_pos: Optional[int] = None,
        on_step: Optional[StepDictCallback] = None,
    ) -> dict:
        """Run one masked-greedy V2.1 episode; stream steps via ``on_step``.

        Returns the worker's result dict (see ``v21_worker.py``). The child
        starts lazily on the first call and restarts automatically on the
        next call after a crash.
        """
        with self._lock:
            self._ensure_started()
            return self._request(
                {"cmd": "run_episode", "model_id": model_id,
                 "volume": volume, "start_pos": start_pos},
                on_step=on_step)
