"""Run IDs, run folders and their ``run.json`` manifests (utilities).

A run is one fit, wherever it ran (laptop or M3). Its ID is made once, when the run is
launched, and names everything about it: ``results/<stage>/<run_id>/``. The ID is the UTC
launch time to the second and the short git commit, with an optional label:
``20261203T041512Z-e3f2e3a`` or ``20261203T041512Z-e3f2e3a-long``. It sorts by launch time
and says which code ran. Slurm job IDs are recorded in ``run.json`` (one per submission:
first job, resumes, extensions), never used as names. See docs/remote-running.md.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
RUN_ID_PATTERN = re.compile(r"^(\d{8}T\d{6}Z)-([0-9a-f]{7,40})(?:-([A-Za-z0-9_.]+))?$")
LABEL_PATTERN = re.compile(r"^[A-Za-z0-9_.]+$")


def results_root() -> Path:
    """Where results go: ``results/`` in this checkout, or ``$TB_ACF_RESULTS`` if set.

    On M3 each commit runs from its own worktree but every run writes to the main clone's
    ``results/``, so the launch script sets ``TB_ACF_RESULTS``.
    """
    return Path(os.environ.get("TB_ACF_RESULTS", ROOT / "results"))


def git(*args: str, root: Path = ROOT) -> subprocess.CompletedProcess:
    """Run git in ``root``; return the completed process (check its returncode)."""
    return subprocess.run(["git", *args], capture_output=True, text=True, cwd=root)


def git_state(root: Path = ROOT) -> dict:
    """The checkout's commit (full and short), branch, whether tracked files have changes,
    and whether the commit is on any remote branch (so a remote machine can fetch it)."""
    commit = git("rev-parse", "HEAD", root=root).stdout.strip()
    return {
        "commit": commit,
        "short_commit": commit[:7],
        "branch": git("rev-parse", "--abbrev-ref", "HEAD", root=root).stdout.strip(),
        "dirty": bool(git("status", "--porcelain", "--untracked-files=no", root=root).stdout.strip()),
        "pushed": bool(git("branch", "-r", "--contains", commit, root=root).stdout.strip()),
    }


def new_run_id(short_commit: str, label: str | None = None, when: datetime | None = None) -> str:
    """A new run ID: UTC time (now, or ``when``), short commit, optional label."""
    if label is not None and not LABEL_PATTERN.match(label):
        raise ValueError(f"label {label!r}: use letters, digits, '_' and '.' only")
    stamp = (when or datetime.now(timezone.utc)).astimezone(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_id = f"{stamp}-{short_commit}" + (f"-{label}" if label else "")
    assert RUN_ID_PATTERN.match(run_id), run_id
    return run_id


def is_run_id(name: str) -> bool:
    """Whether ``name`` has the run-ID form (folders named by hand, such as ``dev_100x100``, do not)."""
    return bool(RUN_ID_PATTERN.match(name))


def read_manifest(path: Path) -> dict:
    """The run's ``run.json``, or {} if it has none (runs from before run IDs)."""
    f = Path(path) / "run.json"
    return json.loads(f.read_text()) if f.exists() else {}


def update_manifest(path: Path, **fields) -> dict:
    """Merge ``fields`` into the run's ``run.json`` (written atomically); return the result."""
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    manifest = {**read_manifest(path), **fields}
    tmp = path / "run.json.tmp"
    tmp.write_text(json.dumps(manifest, indent=2) + "\n")
    tmp.replace(path / "run.json")
    return manifest


def record_job(path: Path, job: dict) -> dict:
    """Append one Slurm submission (or local start) to the run's ``jobs`` list."""
    return update_manifest(path, jobs=[*read_manifest(path).get("jobs", []), job])


def latest_finished(stage: str, results: Path | None = None) -> Path | None:
    """The newest run of ``stage`` whose ``run.json`` says it finished, or None."""
    stage_dir = (results or results_root()) / stage
    runs = sorted(p for p in stage_dir.glob("*") if p.is_dir() and is_run_id(p.name)) if stage_dir.exists() else []
    finished = [p for p in runs if read_manifest(p).get("status") == "finished"]
    return finished[-1] if finished else None


def run_path(stage: str, run: str, results: Path | None = None) -> Path:
    """The folder of run ``run`` of ``stage``: a run ID, a hand-named folder, or ``latest``
    (the newest finished run). For ``latest`` with no finished run, a path that does not
    exist (``.../<stage>/latest``), so the caller's missing-results message shows."""
    results = results or results_root()
    if run == "latest":
        return latest_finished(stage, results) or results / stage / "latest"
    return results / stage / run
