#!/usr/bin/env python3
"""Track how many tests PhilTorch's CI runs on each push to ``dev``, and how long.

The series are ``counts.csv`` and ``durations.csv`` on the ``test-counts``
branch. Each deploy of the GitHub Pages site reads the ``dev`` pushes of the
last week that they lack, or that were re-run, into them, commits them there,
and publishes them with the page::

    <site>/tests/counts.csv      the counts
    <site>/tests/durations.csv   the run time of each test leg
    <site>/tests/index.html      charts and a table of them (test_counts.html)

A row comes from a ``dev`` push's run of ``build-wheels.yml`` that succeeded
or failed: a run whose tests failed is recorded with its failures. Looking at
the whole last week, not only the run that triggered the deploy, adds the rows
a failed or cancelled deploy missed. A run any of whose logs can't be read is
skipped, keeping any rows it has, and read again by the next deploy. If the
runs can't be listed, the stored files are published unchanged and the script
fails. Without both files, they are seeded from every run whose job logs still
exist (GitHub keeps them for 90 days); that takes more API calls than a
workflow's token is allowed in an hour, so a seed is run locally.

The columns of ``counts.csv``, one row per run:

- ``date``: the commit's timestamp, ISO 8601 in UTC.
- ``commit``: the full SHA of the commit.
- ``run_id``: the ID of the "Build wheels" run.
- ``cpu_*``: pytest's counts from the Ubuntu job on the oldest supported
  PyTorch and Python, the leg that uploads to Codecov; a run whose log has no
  result line has no row.
- ``gpu_*``: the counts of the CUDA tests, empty when the push didn't run them.

``total`` is passed, failed, errors, skipped, xfailed and xpassed; ``failed``
adds the errors. Deselected tests and warnings aren't counted.

``durations.csv`` has ``date``, ``commit`` and ``run_id`` too, and a row for
each test job of the run, a leg, whose log has a result line: ``leg`` names the
leg, such as ``torch 2.12.1 / Python 3.11`` or ``GPU cu13 / torch 2.15.0 /
CUDA 13.4``, and ``seconds`` is the run time pytest reports.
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
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta
from pathlib import Path

WORKFLOW = "build-wheels.yml"
DEFAULT_REPO = "yoyolicoris/philtorch"
# GitHub deletes job logs after 90 days; older runs are not worth a request.
SEED_DAYS = 100
# Each deploy looks at the runs of this many days.
RECENT_DAYS = 7
# Conclusions of a test job, or of a run, that has pytest counts to read: a
# failing test fails its job.
RAN = ("success", "failure")
KINDS = ("total", "passed", "skipped", "failed")
KEY = ["date", "commit", "run_id"]
COUNT_COLUMNS = [
    *KEY,
    *(f"cpu_{kind}" for kind in KINDS),
    *(f"gpu_{kind}" for kind in KINDS),
]
DURATION_COLUMNS = [*KEY, "leg", "seconds"]
_ANSI = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
# "=== 2804 passed, 1687 skipped, 33 warnings in 376.49s (0:06:16) ===", or
# the shorter banner of the GPU job.
_RESULT = re.compile(r"^(?:\S+Z )?=+ (.+) in ([\d.]+)s(?: \([\d:]+\))? =+\s*$")
_ITEM = re.compile(r"(\d+) (\w+)")
# The Ubuntu test jobs, by PyTorch and Python version; the second, their names
# until November 2026.
_CPU_JOBS = (
    re.compile(r"test ubuntu-latest, torch ([\d.]+), Python ([\d.]+)"),
    re.compile(r"test-ubuntu \(([\d.]+)\) / test \(([\d.]+)\)"),
)


def parse_counts(log: str) -> dict[str, int | float] | None:
    """Read the counts and the seconds of the last pytest result line of a job log."""
    result = None
    for line in _ANSI.sub("", log).splitlines():
        match = _RESULT.match(line)
        if match:
            result = match.groups()
    if result is None:
        return None
    found: dict[str, int] = {}
    for number, word in _ITEM.findall(result[0]):
        found[word.rstrip("s")] = int(number)
    failed = found.get("failed", 0) + found.get("error", 0)
    counted = ("passed", "skipped", "xfailed", "xpassed")
    return {
        "total": failed + sum(found.get(word, 0) for word in counted),
        "passed": found.get("passed", 0),
        "skipped": found.get("skipped", 0),
        "failed": failed,
        "seconds": float(result[1]),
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


def _cpu_versions(name: str) -> tuple[str, str] | None:
    """The PyTorch and Python versions of a CPU test job, or None."""
    match = next(filter(None, (pattern.fullmatch(name) for pattern in _CPU_JOBS)), None)
    return match and match.groups()


def leg_label(name: str) -> str | None:
    """The leg of a test job, from its name, or None for any other job. Its
    parts are joined by " / ", so that the CSV needs no quotes."""
    versions = _cpu_versions(name)
    if versions:
        return "torch {} / Python {}".format(*versions)
    if "GPU test" in name:
        return "GPU " + name.partition("GPU test")[2].strip().replace(", ", " / ")
    return None


def run_rows(repo: str, run: dict) -> tuple[dict | None, list[dict]]:
    """The counts row and the duration rows of a run, an entry of the API's
    list of runs; none, with a warning, if a log can't be read. A run whose
    oldest CPU leg has no result line has no counts row."""
    run_id = run["id"]
    try:
        jobs = json.loads(_gh(f"repos/{repo}/actions/runs/{run_id}/jobs?per_page=100"))["jobs"]
        jobs = [job for job in jobs if job["conclusion"] in RAN and leg_label(job["name"])]
        results = {
            job["id"]: parse_counts(
                _gh(f"repos/{repo}/actions/jobs/{job['id']}/logs", "--allow-escape-sequences")
            )
            for job in jobs
        }
    except (RuntimeError, KeyError, ValueError) as error:
        print(f"warning: run {run_id} skipped: {error}", file=sys.stderr)
        return None, []
    base = {
        "date": run["head_commit"]["timestamp"],
        "commit": run["head_sha"],
        "run_id": str(run_id),
    }
    durations = [
        {**base, "leg": leg_label(job["name"]), "seconds": f"{results[job['id']]['seconds']:.2f}"}
        for job in jobs
        if results[job["id"]]
    ]
    cpu_jobs = [
        (tuple(tuple(map(int, version.split("."))) for version in versions), job)
        for job in jobs
        if (versions := _cpu_versions(job["name"]))
    ]
    if not cpu_jobs:
        print(f"warning: run {run_id} has no counts: no CPU test job that ran", file=sys.stderr)
        return None, durations
    cpu = results[min(cpu_jobs, key=lambda item: item[0])[1]["id"]]
    if cpu is None:
        print(f"warning: run {run_id} has no counts: no CPU result line", file=sys.stderr)
        return None, durations
    gpu = next(
        (results[job["id"]] for job in jobs if "GPU test" in job["name"] and results[job["id"]]),
        None,
    )
    row = dict(base)
    for prefix, counts in (("cpu", cpu), ("gpu", gpu)):
        for kind in KINDS:
            row[f"{prefix}_{kind}"] = "" if counts is None else str(counts[kind])
    return row, durations


def recent_rows(repo: str, days: int, known: set[str]) -> tuple[list[dict], list[dict]]:
    """The counts rows and the duration rows of the finished ``dev`` pushes of
    the last ``days`` days that are not ``known`` (run IDs) or were re-run."""
    since = (datetime.now(UTC) - timedelta(days=days)).strftime("%Y-%m-%d")
    pages = json.loads(
        _gh(
            "--paginate",
            "--slurp",
            f"repos/{repo}/actions/workflows/{WORKFLOW}/runs"
            f"?branch=dev&event=push&status=completed&created=%3E%3D{since}&per_page=100",
        )
    )
    runs = [
        run
        for page in pages
        for run in page["workflow_runs"]
        if run["conclusion"] in RAN and (str(run["id"]) not in known or run["run_attempt"] > 1)
    ]
    counts, durations = [], []
    # Downloading the logs takes most of the time, about a second each.
    with ThreadPoolExecutor(max_workers=8) as pool:
        read = list(pool.map(lambda run: run_rows(repo, run), runs))
    for row, legs in read:
        if row is not None:
            counts.append(row)
        durations += legs
    return counts, durations


def _read(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open(newline="") as file:
        return list(csv.DictReader(file))


def _write(path: Path, columns: list[str], rows: list[dict]) -> None:
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, columns, extrasaction="ignore", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--data",
        required=True,
        type=Path,
        help="directory of counts.csv and durations.csv, updated in place or created",
    )
    parser.add_argument("--site", required=True, type=Path, help="directory of the site")
    parser.add_argument(
        "--repo",
        default=os.environ.get("GITHUB_REPOSITORY", DEFAULT_REPO),
        help="OWNER/NAME, default $GITHUB_REPOSITORY",
    )
    arguments = parser.parse_args()
    counts_path = arguments.data / "counts.csv"
    durations_path = arguments.data / "durations.csv"
    seed = not (counts_path.exists() and durations_path.exists())
    counts = {row["run_id"]: row for row in _read(counts_path)}
    durations = _read(durations_path)
    known = set(counts) | {row["run_id"] for row in durations}
    failed = False
    try:
        read_counts, read_durations = recent_rows(
            arguments.repo, SEED_DAYS if seed else RECENT_DAYS, known
        )
    except (RuntimeError, ValueError) as error:
        print(f"error: cannot list the runs: {error}", file=sys.stderr)
        read_counts, read_durations, failed = [], [], True
    counts.update((row["run_id"], row) for row in read_counts)
    counts = sorted(counts.values(), key=lambda row: row["date"])
    replaced = {row["run_id"] for row in read_durations}
    durations = [row for row in durations if row["run_id"] not in replaced]
    durations = sorted(durations + read_durations, key=lambda row: (row["date"], row["leg"]))
    arguments.data.mkdir(parents=True, exist_ok=True)
    _write(counts_path, COUNT_COLUMNS, counts)
    _write(durations_path, DURATION_COLUMNS, durations)
    directory = arguments.site / "tests"
    directory.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(counts_path, directory / "counts.csv")
    shutil.copyfile(durations_path, directory / "durations.csv")
    shutil.copyfile(Path(__file__).with_name("test_counts.html"), directory / "index.html")
    print(
        f"{counts_path}: {len(counts)} rows, {len(read_counts)} read; "
        f"{durations_path}: {len(durations)} rows, {len(read_durations)} read"
    )
    if failed:
        sys.exit(1)


if __name__ == "__main__":
    main()
