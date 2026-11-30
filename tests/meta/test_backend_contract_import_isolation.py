"""Import isolation: the neutral contract and its fake stay engine-free."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]

_HEAVY_ROOTS = ("torch", "mujoco", "mujoco_warp", "warp", "isaaclab", "omni")

_FORBIDDEN_PREFIXES = (
    "unigym.env",
    "unigym.query",
    "unigym.obs",
    "unigym.runtime",
    "unigym.runner",
    "unigym.run",
    "unigym.backends",
    "unigym.cameras",
    "unigym.contacts",
    "unigym.props",
    "unigym.model",
    "unigym.scenes",
    "unigym.recorder",
    "unigym.watchers",
    "unigym.daemon",
    "unigym.trace",
)


def _run_python(code: str) -> subprocess.CompletedProcess[str]:
    """Run *code* in a subprocess that resolves ``unigym`` from this worktree."""
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(
        part for part in (str(ROOT), env.get("PYTHONPATH", "")) if part
    )
    return subprocess.run(
        [sys.executable, "-c", code],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
    )


def _isolation_checks() -> str:
    return (
        "heavy = sorted(\n"
        "    name for name in sys.modules\n"
        f"    if name.split('.')[0] in set({_HEAVY_ROOTS!r})\n"
        ")\n"
        "assert not heavy, heavy\n"
        "forbidden = sorted(\n"
        "    name for name in sys.modules\n"
        f"    if any(name == prefix or name.startswith(prefix + '.') "
        f"for prefix in {_FORBIDDEN_PREFIXES!r})\n"
        ")\n"
        "assert not forbidden, forbidden\n"
    )


@pytest.mark.subprocess
def test_contract_modules_import_no_engine_or_higher_layer() -> None:
    """Importing every contract module loads no engine or forbidden layer."""
    code = (
        "import importlib\n"
        "import pkgutil\n"
        "import sys\n"
        "import unigym.backend_contract as contract\n"
        "for info in pkgutil.iter_modules("
        "contract.__path__, contract.__name__ + '.'):\n"
        "    importlib.import_module(info.name)\n" + _isolation_checks()
    )
    result = _run_python(code)
    assert result.returncode == 0, result.stderr


@pytest.mark.subprocess
def test_fake_backend_imports_no_engine_or_higher_layer() -> None:
    """Importing the conformance fake loads no engine or forbidden layer."""
    code = "import sys\n" "import tests._support.fakes.backend_contract\n" + _isolation_checks()
    result = _run_python(code)
    assert result.returncode == 0, result.stderr
