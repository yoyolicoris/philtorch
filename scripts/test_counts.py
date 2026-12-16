#!/usr/bin/env python3
"""Track the number of tests PhilTorch's CI runs, one row per push to ``dev``.

The GitHub Pages site is rebuilt from nothing on every deploy, so the series
lives inside the site: each deploy fetches the live ``tests/counts.csv``, adds
the rows of the ``dev`` pushes of the last week that it lacks, and publishes it
again::

    <site>/tests/counts.csv     the series
    <site>/tests/index.html     charts and a table of it (test_counts.html)

A row comes from a ``dev`` push's run of ``build-wheels.yml`` that succeeded
or failed: a run whose tests failed is recorded with its failures. Adding the
whole last week, not only the run that triggered the deploy, adds the rows a
failed or cancelled deploy missed. If the site has no series yet, it is seeded
from every run whose job logs still exist (GitHub keeps them for 90 days). A
series that can't be fetched stops the script before it writes anything, so a
truncated history is never published.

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
import io
import json
import os
import re
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
from datetime import UTC, datetime, timedelta
from pathlib import Path

WORKFLOW = "build-wheels.yml"
DEFAULT_REPO = "yoyolicoris/philtorch"
# GitHub deletes job logs after 90 days; older runs are not worth a request.
SEED_DAYS = 100
# Each deploy adds the runs of this many days that the series lacks.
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


def run_counts(repo: str, run_id: int | str) -> dict | None:
    """The row of a run, or None, with a warning, if its counts are gone."""
    try:
        run = json.loads(_gh(f"repos/{repo}/actions/runs/{run_id}"))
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
    gpu_jobs = sorted(
        (job for job in jobs if "GPU test" in job["name"] and job["conclusion"] in RAN),
        key=lambda job: job["name"],
    )
    gpu = None
    if gpu_jobs:
        try:
            gpu = _job_counts(repo, gpu_jobs[0])
        except RuntimeError as error:
            print(f"warning: run {run_id} has no GPU counts: {error}", file=sys.stderr)
    row = {
        "date": run["head_commit"]["timestamp"],
        "commit": run["head_sha"],
        "run_id": str(run_id),
    }
    for prefix, counts in (("cpu", cpu), ("gpu", gpu)):
        for kind in KINDS:
            row[f"{prefix}_{kind}"] = "" if counts is None else str(counts[kind])
    return row


def fetch_rows(base_url: str) -> list[dict] | None:
    """The live series, or None if the site has none yet (a 404)."""
    # The query bypasses the copy the Pages CDN caches for some minutes.
    url = f"{base_url.rstrip('/')}/tests/counts.csv?{time.time_ns()}"
    for attempt in range(3):
        try:
            with urllib.request.urlopen(url, timeout=30) as response:
                text = response.read().decode()
            return list(csv.DictReader(io.StringIO(text)))
        except urllib.error.HTTPError as error:
            if error.code == 404:
                return None
            failure = error
        except OSError as error:
            failure = error
        if attempt < 2:
            time.sleep(5)
    raise failure


def new_rows(repo: str, days: int, known: set[str]) -> list[dict]:
    """The rows of the finished ``dev`` pushes of the last ``days`` days that
    ``known``, a set of run IDs, lacks."""
    runs = json.loads(
        _gh(
            "--paginate",
            "--slurp",
            f"repos/{repo}/actions/workflows/{WORKFLOW}/runs"
            "?branch=dev&event=push&status=completed&per_page=100",
        )
    )
    cutoff = datetime.now(UTC) - timedelta(days=days)
    rows = []
    for page in runs:
        for run in page["workflow_runs"]:
            created = datetime.fromisoformat(run["created_at"].replace("Z", "+00:00"))
            if created < cutoff:
                return rows
            if run["conclusion"] not in RAN or str(run["id"]) in known:
                continue
            row = run_counts(repo, run["id"])
            if row is not None:
                rows.append(row)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--site", required=True, type=Path, help="directory of the site")
    parser.add_argument(
        "--base-url", required=True, help="URL the live site is served from, to fetch its series"
    )
    parser.add_argument(
        "--repo",
        default=os.environ.get("GITHUB_REPOSITORY", DEFAULT_REPO),
        help="OWNER/NAME, default $GITHUB_REPOSITORY",
    )
    arguments = parser.parse_args()
    try:
        rows = fetch_rows(arguments.base_url)
        days = SEED_DAYS if rows is None else RECENT_DAYS
        rows = rows or []
        added = new_rows(arguments.repo, days, {row["run_id"] for row in rows})
    except (OSError, RuntimeError, ValueError) as error:
        parser.exit(1, f"error: cannot read the series: {error}\n")
    rows = sorted(rows + added, key=lambda row: row["date"])
    directory = arguments.site / "tests"
    directory.mkdir(parents=True, exist_ok=True)
    with open(directory / "counts.csv", "w", newline="") as file:
        writer = csv.DictWriter(file, COLUMNS, extrasaction="ignore", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    shutil.copyfile(Path(__file__).with_name("test_counts.html"), directory / "index.html")
    print(f"tests/counts.csv: {len(rows)} rows, {len(added)} added")


if __name__ == "__main__":
    main()
