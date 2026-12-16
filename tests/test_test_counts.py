"""Tests for scripts/test_counts.py."""

import pytest

from ._cases import load_script

COUNTS = load_script("scripts/test_counts.py")

STAMP = "2026-12-16T11:07:26.8169092Z "


@pytest.mark.parametrize(
    ("line", "expected"),
    [
        (
            f"{STAMP}========= 2804 passed, 1687 skipped, 33 warnings "
            "in 376.49s (0:06:16) ==========",
            {"total": 4491, "passed": 2804, "skipped": 1687, "failed": 0, "seconds": 376.49},
        ),
        (
            STAMP + "=== 1 failed, 5 passed, 3 errors, 2 xfailed, 1 xpassed, 1 warning "
            "in 9.80s ===",
            {"total": 12, "passed": 5, "skipped": 0, "failed": 4, "seconds": 9.8},
        ),
        (
            STAMP + "\x1b[31m\x1b[1m=== \x1b[0m\x1b[32m7 passed\x1b[0m, \x1b[33m2 skipped\x1b[0m"
            "\x1b[32m in 1.20s\x1b[0m\x1b[32m ===\x1b[0m",
            {"total": 9, "passed": 7, "skipped": 2, "failed": 0, "seconds": 1.2},
        ),
    ],
)
def test_parse_counts(line, expected):
    log = f"{STAMP}collected 10 items\n{line}\n{STAMP}Post job cleanup.\n"
    assert COUNTS.parse_counts(log) == expected


def test_parse_counts_without_result_line():
    assert COUNTS.parse_counts(f"{STAMP}collected 10 items\n{STAMP}Cleaning up\n") is None


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("test ubuntu-latest, torch 2.12.1, Python 3.11", "torch 2.12.1 / Python 3.11"),
        ("test-ubuntu (2.12.1) / test (3.10)", "torch 2.12.1 / Python 3.10"),
        (
            "cuda-wheels / GPU test cu13, torch 2.15.0, CUDA 13.4",
            "GPU cu13 / torch 2.15.0 / CUDA 13.4",
        ),
        ("build wheels", None),
    ],
)
def test_leg_label(name, expected):
    assert COUNTS.leg_label(name) == expected
