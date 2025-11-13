"""Lightweight test runner so `python tests/run_all_tests.py` works."""
from __future__ import annotations

from pathlib import Path
import sys

import pytest


def main() -> int:
    tests_dir = Path(__file__).parent
    return pytest.main([str(tests_dir)])


if __name__ == "__main__":  # pragma: no cover - CLI entry
    raise SystemExit(main())
