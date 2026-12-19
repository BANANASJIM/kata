"""Check python/kata/_kata.pyi against the native module once kata.legacy has added its generated ops to it."""

import sys

from mypy import stubtest

import kata.legacy  # noqa: F401

sys.exit(stubtest.main())
