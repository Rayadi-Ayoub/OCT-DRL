"""FastAPI layer for OCT-DRL Studio.

Exposes the frozen OCT-DRL research system over HTTP by wrapping an
``AppServices`` instance. Nothing here constructs the scientific backend:
callers (desktop launcher, tests) inject it via ``create_app``.
"""

from .server import create_app, run_server

__all__ = ["create_app", "run_server"]
