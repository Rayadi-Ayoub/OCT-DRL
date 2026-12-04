"""Test suite root package.

Required so pytest imports ``tests/app/*`` as ``tests.app.*`` instead of
``app.*``, which would shadow the real ``app`` package on sys.path.
"""
