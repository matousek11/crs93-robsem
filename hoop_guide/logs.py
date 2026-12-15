"""Logging setup, every run gets its own folder."""

import datetime
import logging
import subprocess
from pathlib import Path

RUNS_DIR = Path("runs")
LOG_FILE_NAME = "app.log"
LOG_FORMAT = "%(asctime)s %(levelname)s %(name)s: %(message)s"
REPOSITORY_DIR = Path(__file__).resolve().parent.parent
GIT_TIMEOUT = 5.0
"""Longest wait for a git command [s]."""


def setup_logging(
    runs_dir: Path = RUNS_DIR, now: datetime.datetime | None = None
) -> Path:
    """Creates a folder for this run and logs into its app.log.

    Args:
        runs_dir: Folder with all runs.
        now: Start time of the run, current time if None.

    Returns:
        Folder of this run, telemetry and images of the run belong here too.
    """
    started = now or datetime.datetime.now()
    run_dir = runs_dir / started.strftime("%Y-%m-%d_%H-%M-%S")
    run_dir.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        filename=run_dir / LOG_FILE_NAME,
        level=logging.INFO,
        format=LOG_FORMAT,
        force=True,
    )
    return run_dir


def describe_software_version(repository_dir: Path = REPOSITORY_DIR) -> str:
    """Returns the git commit of the software, for the log of every run.

    Args:
        repository_dir: Folder of the git repository.

    Returns:
        E.g. "commit 602e770 on improved-trajectory-planner", with "and
        uncommitted changes" when files differ from it, "unknown commit"
        without git or outside a repository.
    """
    try:
        commit, branch, changes = (
            subprocess.run(  # noqa: S603
                ["git", *arguments],  # noqa: S607
                cwd=repository_dir,
                capture_output=True,
                text=True,
                check=True,
                timeout=GIT_TIMEOUT,
            ).stdout.strip()
            for arguments in (
                ("rev-parse", "--short", "HEAD"),
                ("rev-parse", "--abbrev-ref", "HEAD"),
                ("status", "--porcelain", "--untracked-files=no"),
            )
        )
    except (OSError, subprocess.SubprocessError):
        return "unknown commit"
    version = f"commit {commit} on {branch}"
    return f"{version} and uncommitted changes" if changes else version
