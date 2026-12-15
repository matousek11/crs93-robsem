import datetime
import logging
import subprocess

import pytest

from hoop_guide.logs import LOG_FILE_NAME
from hoop_guide.logs import describe_software_version
from hoop_guide.logs import setup_logging


@pytest.fixture
def restore_root_logger():
    root = logging.getLogger()
    handlers, level = root.handlers[:], root.level
    yield
    for handler in root.handlers:
        handler.close()
    root.handlers, root.level = handlers, level


@pytest.mark.usefixtures("restore_root_logger")
def test_setup_logging_creates_run_folder_named_by_start_time(tmp_path):
    started = datetime.datetime(2026, 10, 26, 14, 5, 9)

    run_dir = setup_logging(tmp_path, now=started)

    assert run_dir == tmp_path / "2026-10-26_14-05-09"
    assert run_dir.is_dir()


@pytest.mark.usefixtures("restore_root_logger")
def test_setup_logging_writes_messages_to_log_file(tmp_path):
    run_dir = setup_logging(tmp_path)

    logging.getLogger("hoop_guide.test").info("Robot initialized.")

    log = (run_dir / LOG_FILE_NAME).read_text()
    assert "INFO hoop_guide.test: Robot initialized." in log


def git(repository_dir, *arguments):
    return subprocess.run(
        [
            "git",
            "-c",
            "user.name=Test",
            "-c",
            "user.email=test@example.com",
            *arguments,
        ],
        cwd=repository_dir,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()


@pytest.fixture
def repository(tmp_path):
    git(tmp_path, "init", "--initial-branch=main")
    (tmp_path / "file.txt").write_text("first")
    git(tmp_path, "add", "file.txt")
    git(tmp_path, "commit", "-m", "first")
    return tmp_path


def test_software_version_is_the_commit_and_branch(repository):
    commit = git(repository, "rev-parse", "--short", "HEAD")

    assert describe_software_version(repository) == f"commit {commit} on main"


def test_software_version_with_a_changed_file_says_so(repository):
    (repository / "file.txt").write_text("changed")

    assert describe_software_version(repository).endswith(
        "and uncommitted changes"
    )


def test_software_version_outside_a_repository_is_unknown(tmp_path):
    assert describe_software_version(tmp_path) == "unknown commit"
