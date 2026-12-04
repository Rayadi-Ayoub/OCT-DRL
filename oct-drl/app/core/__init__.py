"""Core backend package for OCT-DRL Studio.

Pure-Python application core (no Qt). ``schemas`` and ``services`` are the
binding contracts; ``datasets``/``models``/``episode``/``export`` are the
helpers and ``backend`` holds the concrete ``AppServices`` implementation.

The package ``__init__`` deliberately stays import-light: importing
``app.core`` must not pull in torch or the scientific ``src`` package.
"""

from . import schemas, services

__all__ = ["schemas", "services"]
