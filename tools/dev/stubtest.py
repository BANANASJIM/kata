"""Check python/kata/_kata.pyi against the native module."""

import sys

from mypy import stubtest

sys.exit(stubtest.main())
