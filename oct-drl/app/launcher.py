"""Application entry point.

Usage::

    python -m app.launcher            # desktop app (default)
    python -m app.launcher --api      # FastAPI server only (no Qt)
    python -m app.launcher --api-also # desktop app + API server in background

The FastAPI/uvicorn stack is imported lazily so the desktop app works with
neither installed. Importing this module has no side effects; everything
happens inside :func:`main`.
"""

from __future__ import annotations

import argparse
import sys
from typing import Optional, Sequence

DEFAULT_API_PORT = 8765


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="app.launcher",
        description="OCT-DRL Studio — research prototype launcher.",
    )
    parser.add_argument(
        "--api", action="store_true",
        help="start only the FastAPI server (no desktop UI)",
    )
    parser.add_argument(
        "--api-also", action="store_true",
        help="start the desktop app with the API server in a background thread",
    )
    parser.add_argument(
        "--port", type=int, default=DEFAULT_API_PORT,
        help=f"API port (default {DEFAULT_API_PORT})",
    )
    return parser


def _run_api_only(port: int) -> int:
    try:
        import uvicorn  # lazy: optional dependency
    except ImportError:
        print("error: uvicorn is not installed; --api is unavailable.",
              file=sys.stderr)
        return 2
    try:
        from app.api.server import create_app as create_api_app
        from app.core import backend
    except ImportError as exc:
        print(f"error: API stack unavailable: {exc}", file=sys.stderr)
        return 2

    services = None
    for factory in ("create_services", "build_services", "default_services"):
        fn = getattr(backend, factory, None)
        if callable(fn):
            services = fn()
            break
    if services is None:
        print("error: app.core.backend exposes no services factory.",
              file=sys.stderr)
        return 2
    uvicorn.run(create_api_app(services), host="127.0.0.1", port=port)
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = _build_parser().parse_args(argv)
    if args.api:
        return _run_api_only(args.port)
    from app.ui import app as ui_app  # lazy: Qt only needed for the desktop

    return ui_app.run(with_api=args.api_also, api_port=args.port)


if __name__ == "__main__":
    raise SystemExit(main())
