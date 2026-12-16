"""Tests for scripts/test_counts.py."""

import json
import sys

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


def _api(gpu_log):
    """A stand-in for ``gh api`` with one re-run run of three legs, whose GPU
    log is ``gpu_log``, or fails to load if None."""
    run = {
        "id": 1,
        "conclusion": "success",
        "run_attempt": 2,
        "head_sha": "a" * 40,
        "head_commit": {"timestamp": "2026-12-16T10:00:00Z"},
    }
    names = {
        11: "test ubuntu-latest, torch 2.12.1, Python 3.11",
        12: "test ubuntu-latest, torch 2.15.0, Python 3.15",
        13: "cuda-wheels / GPU test cu13, torch 2.15.0, CUDA 13.4",
    }
    logs = {
        11: "== 5 passed, 3 skipped in 10.00s ==",
        12: "== 8 passed in 5.00s ==",
        13: gpu_log,
    }

    def gh(*arguments):
        path = next(argument for argument in arguments if argument.startswith("repos/"))
        if "/workflows/" in path:
            return json.dumps([{"workflow_runs": [run]}])
        if path.endswith("/jobs?per_page=100"):
            jobs = [{"id": i, "name": name, "conclusion": "success"} for i, name in names.items()]
            return json.dumps({"jobs": jobs})
        job = int(path.split("/")[-2])
        if logs[job] is None:
            raise RuntimeError("HTTP 502")
        return logs[job]

    return gh


def test_a_rerun_replaces_its_rows_only_when_every_log_is_read(tmp_path, monkeypatch):
    arguments = ["test_counts.py", "--data", str(tmp_path), "--site", str(tmp_path / "site")]
    monkeypatch.setattr(sys, "argv", arguments)
    monkeypatch.setattr(COUNTS, "_gh", _api("== 3 passed in 20.00s =="))
    COUNTS.main()
    files = {name: (tmp_path / name).read_text() for name in ("counts.csv", "durations.csv")}
    assert (
        files["counts.csv"].splitlines()[1] == f"2026-12-16T10:00:00Z,{'a' * 40},1,8,5,3,0,3,3,0,0"
    )
    assert [line.split(",")[3:] for line in files["durations.csv"].splitlines()[1:]] == [
        ["GPU cu13 / torch 2.15.0 / CUDA 13.4", "20.00"],
        ["torch 2.12.1 / Python 3.11", "10.00"],
        ["torch 2.15.0 / Python 3.15", "5.00"],
    ]
    # The run was re-run, so each deploy reads it again: a failed log keeps
    # its rows, and a full read replaces them.
    monkeypatch.setattr(COUNTS, "_gh", _api(None))
    COUNTS.main()
    assert {name: (tmp_path / name).read_text() for name in files} == files
    monkeypatch.setattr(COUNTS, "_gh", _api("== 4 passed in 21.00s =="))
    COUNTS.main()
    assert (tmp_path / "counts.csv").read_text().splitlines()[1].endswith(",4,4,0,0")
    assert "GPU cu13 / torch 2.15.0 / CUDA 13.4,21.00" in (tmp_path / "durations.csv").read_text()
