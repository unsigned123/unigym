"""CLI process-boundary smoke tests: help, usage errors and lazy dispatch."""

from __future__ import annotations

import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.subprocess

REPO_ROOT = Path(__file__).resolve().parents[2]

_DISPATCH_ENV_VARS = (
    "UNIGYM_DEPS_ROOT",
    "UNIGYM_DAEMON_STATE",
    "UNIGYM_DAEMON_API_PORT",
)


def clean_env() -> dict[str, str]:
    """Return the current environment without dispatch/machine overrides."""
    env = os.environ.copy()
    for name in _DISPATCH_ENV_VARS:
        env.pop(name, None)
    return env


def run_cli(
    *args: str,
    env: dict[str, str] | None = None,
    timeout: float = 20,
) -> subprocess.CompletedProcess[str]:
    """Run the launcher entry point as a real subprocess from the repo root."""
    return subprocess.run(
        [sys.executable, "-m", "unigym.scripts.launch", *args],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=timeout,
    )


def assert_no_traceback(result: subprocess.CompletedProcess[str]) -> None:
    """A CLI help/usage path may not leak an interpreter traceback."""
    assert "Traceback" not in result.stdout, result.stdout
    assert "Traceback" not in result.stderr, result.stderr


def test_top_level_help_exits_cleanly() -> None:
    """Top-level help renders the command surface without importing engines."""
    result = run_cli("--help", env=clean_env())

    assert result.returncode == 0, result.stderr
    assert "usage: unigym" in result.stdout
    for token in ("run", "daemon", "doctor", "pack", "asset"):
        assert token in result.stdout, f"expected {token!r} in top-level help"
    assert_no_traceback(result)


def test_unknown_command_is_a_usage_error() -> None:
    """An unknown subcommand is an argparse usage error, not a crash."""
    result = run_cli("nope", env=clean_env())

    assert result.returncode == 2, result.stdout
    assert "usage: unigym" in result.stderr
    assert "invalid choice" in result.stderr
    assert_no_traceback(result)


def test_run_help_is_available_without_asset_root() -> None:
    """`run --help` renders backend choices without an asset/deps root."""
    result = run_cli("run", "--help", env=clean_env())

    assert result.returncode == 0, result.stderr
    assert "--backend" in result.stdout
    assert "mujoco" in result.stdout
    assert "isaaclab" not in result.stdout
    assert_no_traceback(result)


def test_daemon_help_is_available_without_daemon_extra() -> None:
    """`daemon --help` renders its subcommands without starting a daemon."""
    result = run_cli("daemon", "--help", env=clean_env())

    assert result.returncode == 0, result.stderr
    for token in ("start", "stop", "status"):
        assert token in result.stdout, f"expected daemon command {token!r}"
    assert_no_traceback(result)


def test_probe_mod_fails_fast_with_a_teaching_error() -> None:
    """Removed probe modules fail fast instead of importing a missing module."""
    result = run_cli("probe-mod", "camera", "--backend", "mujoco", env=clean_env())

    assert result.returncode == 2, result.stdout
    assert "probe-mod surface was removed" in result.stderr
    assert "unigym doctor" in result.stderr
    assert_no_traceback(result)


_REMOVED_COLLECT_FLAGS = (
    "--serve",
    "--serve_port",
    "--serve_webui",
    "--serve_token",
    "--enable_cameras",
    "--livestream",
)


def run_collect_cli(*args: str) -> subprocess.CompletedProcess[str]:
    """Run the collector entry point as a real subprocess from the repo root."""
    return subprocess.run(
        [sys.executable, "-m", "unigym.scripts.collect_cli", *args],
        cwd=REPO_ROOT,
        env=clean_env(),
        capture_output=True,
        text=True,
        timeout=20,
    )


def test_collect_help_hides_removed_streaming_flags() -> None:
    """The collector help advertises no removed camera/serve behaviour."""
    result = run_collect_cli("--help")

    assert result.returncode == 0, result.stderr
    for flag in _REMOVED_COLLECT_FLAGS:
        pattern = rf"(?<![\w-]){re.escape(flag)}(?![\w-])"
        assert not re.search(pattern, result.stdout), f"removed flag {flag!r} is still advertised"
    assert_no_traceback(result)


def test_collect_rejects_removed_streaming_flags(tmp_path: Path) -> None:
    """Removed collector flags are rejected instead of silently ignored."""
    config = tmp_path / "run.yaml"
    config.write_text("env:\n  backend: mujoco\n", encoding="utf-8")

    for flag in _REMOVED_COLLECT_FLAGS:
        result = run_collect_cli("--config", str(config), flag)
        assert result.returncode == 2, (flag, result.stdout, result.stderr)
        assert "unrecognized arguments" in result.stderr, (flag, result.stderr)
        assert_no_traceback(result)
