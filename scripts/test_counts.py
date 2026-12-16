#!/usr/bin/env python3
"""Track the number of tests PhilTorch's CI runs, one row per push to ``dev``.

The series is ``counts.csv`` on the ``test-counts`` branch. Each deploy of the
GitHub Pages site reads the ``dev`` pushes of the last week into it, commits it
there, and publishes it with the page::

    <site>/tests/counts.csv     the series
    <site>/tests/index.html     a chart and a table of it (test_counts.html)

A row comes from a ``dev`` push's run of ``build-wheels.yml`` that succeeded
or failed: a run whose tests failed is recorded with its failures. Reading the
whole last week, not only the run that triggered the deploy, adds the rows a
failed or cancelled deploy missed and updates those of runs that were re-run;
a run whose counts can't be read keeps its row. Without a series yet, it is
seeded from every run whose job logs still exist (GitHub keeps them for 90
days).

The columns of the CSV:

- ``date``: the commit's timestamp, ISO 8601 in UTC.
- ``commit``: the full SHA of the commit.
- ``run_id``: the ID of the "Build wheels" run.
- ``cpu_*``: pytest's counts from the Ubuntu job on the oldest supported
  PyTorch and Python, the leg that uploads to Codecov.
- ``gpu_*``: the counts of the CUDA tests, empty when the push didn't run them.

``total`` is passed, failed, errors, skipped, xfailed and xpassed; ``failed``
adds the errors. Deselected tests and warnings aren't counted.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import shutil
import subprocess
import sys
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path

WORKFLOW = "build-wheels.yml"
DEFAULT_REPO = "yoyolicoris/philtorch"
# GitHub deletes job logs after 90 days; older runs are not worth a request.
SEED_DAYS = 100
# Each deploy reads the runs of this many days again.
RECENT_DAYS = 7
# Conclusions of a test job, or of a run, that has pytest counts to read: a
# failing test fails its job.
RAN = ("success", "failure")
KINDS = ("total", "passed", "skipped", "failed")
COLUMNS = [
    "date",
    "commit",
    "run_id",
    *(f"cpu_{kind}" for kind in KINDS),
    *(f"gpu_{kind}" for kind in KINDS),
]
_ANSI = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
# "=== 2804 passed, 1687 skipped, 33 warnings in 376.49s (0:06:16) ===", or
# the shorter banner of the GPU job.
_RESULT = re.compile(r"^(?:\S+Z )?=+ (.+) in [\d.]+s(?: \([\d:]+\))? =+\s*$")
_ITEM = re.compile(r"(\d+) (\w+)")
# The Ubuntu test jobs, by PyTorch and Python version; the second, their names
# until November 2026.
_CPU_JOBS = (
    re.compile(r"test ubuntu-latest, torch ([\d.]+), Python ([\d.]+)"),
    re.compile(r"test-ubuntu \(([\d.]+)\) / test \(([\d.]+)\)"),
)


def parse_counts(log: str) -> dict[str, int] | None:
    """Read the counts of the last pytest result line of a job log."""
    result = None
    for line in _ANSI.sub("", log).splitlines():
        match = _RESULT.match(line)
        if match:
            result = match.group(1)
    if result is None:
        return None
    found: dict[str, int] = {}
    for number, word in _ITEM.findall(result):
        found[word.rstrip("s")] = int(number)
    failed = found.get("failed", 0) + found.get("error", 0)
    counted = ("passed", "skipped", "xfailed", "xpassed")
    return {
        "total": failed + sum(found.get(word, 0) for word in counted),
        "passed": found.get("passed", 0),
        "skipped": found.get("skipped", 0),
        "failed": failed,
    }


def _gh(*arguments: str) -> str:
    """Run ``gh api``, retrying once: the API fails now and then."""
    command = ["gh", "api", *arguments]
    result = subprocess.run(command, capture_output=True, text=True)
    if result.returncode:
        time.sleep(2)
        result = subprocess.run(command, capture_output=True, text=True)
    if result.returncode:
        raise RuntimeError(result.stderr.strip() or f"gh api exited {result.returncode}")
    return result.stdout


def _job_counts(repo: str, job: dict) -> dict[str, int] | None:
    log = _gh(f"repos/{repo}/actions/jobs/{job['id']}/logs", "--allow-escape-sequences")
    return parse_counts(log)


def run_counts(repo: str, run: dict) -> dict | None:
    """The row of a run, an entry of the API's list of runs, or None, with a
    warning, if its counts can't be read."""
    run_id = run["id"]
    try:
        jobs = json.loads(_gh(f"repos/{repo}/actions/runs/{run_id}/jobs?per_page=100"))["jobs"]
        cpu_jobs = []
        for job in jobs:
            match = next(filter(None, (name.fullmatch(job["name"]) for name in _CPU_JOBS)), None)
            if match and job["conclusion"] in RAN:
                version = tuple(tuple(map(int, group.split("."))) for group in match.groups())
                cpu_jobs.append((version, job))
        if not cpu_jobs:
            raise RuntimeError("no CPU test job that ran")
        cpu = _job_counts(repo, min(cpu_jobs, key=lambda item: item[0])[1])
        if cpu is None:
            raise RuntimeError("no pytest result line in the CPU log")
    except (RuntimeError, KeyError, ValueError) as error:
        print(f"warning: run {run_id} skipped: {error}", file=sys.stderr)
        return None
    gpu = None
    for job in sorted(jobs, key=lambda job: job["name"]):
        if gpu is None and "GPU test" in job["name"] and job["conclusion"] in RAN:
            try:
                gpu = _job_counts(repo, job)
            except RuntimeError as error:
                print(f"warning: run {run_id}, {job['name']}: {error}", file=sys.stderr)
    row = {
        "date": run["head_commit"]["timestamp"],
        "commit": run["head_sha"],
        "run_id": str(run_id),
    }
    for prefix, counts in (("cpu", cpu), ("gpu", gpu)):
        for kind in KINDS:
            row[f"{prefix}_{kind}"] = "" if counts is None else str(counts[kind])
    return row


def recent_rows(repo: str, days: int) -> list[dict]:
    """The rows of the finished ``dev`` pushes of the last ``days`` days whose
    counts can be read."""
    since = (datetime.now(UTC) - timedelta(days=days)).strftime("%Y-%m-%d")
    pages = json.loads(
        _gh(
            "--paginate",
            "--slurp",
            f"repos/{repo}/actions/workflows/{WORKFLOW}/runs"
            f"?branch=dev&event=push&status=completed&created=%3E%3D{since}&per_page=100",
        )
    )
    runs = [run for page in pages for run in page["workflow_runs"] if run["conclusion"] in RAN]
    return [row for row in (run_counts(repo, run) for run in runs) if row is not None]


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--csv", required=True, type=Path, help="the series, updated in place or created"
    )
    parser.add_argument("--site", required=True, type=Path, help="directory of the site")
    parser.add_argument(
        "--repo",
        default=os.environ.get("GITHUB_REPOSITORY", DEFAULT_REPO),
        help="OWNER/NAME, default $GITHUB_REPOSITORY",
    )
    arguments = parser.parse_args()
    seed = not arguments.csv.exists()
    rows = {}
    if not seed:
        with arguments.csv.open(newline="") as file:
            rows = {row["run_id"]: row for row in csv.DictReader(file)}
    try:
        read = recent_rows(arguments.repo, SEED_DAYS if seed else RECENT_DAYS)
    except (RuntimeError, ValueError) as error:
        parser.exit(1, f"error: cannot list the runs: {error}\n")
    rows.update((row["run_id"], row) for row in read)
    rows = sorted(rows.values(), key=lambda row: row["date"])
    with arguments.csv.open("w", newline="") as file:
        writer = csv.DictWriter(file, COLUMNS, extrasaction="ignore", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    directory = arguments.site / "tests"
    directory.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(arguments.csv, directory / "counts.csv")
    shutil.copyfile(Path(__file__).with_name("test_counts.html"), directory / "index.html")
    print(f"{arguments.csv}: {len(rows)} rows, {len(read)} read")


if __name__ == "__main__":
    main()
