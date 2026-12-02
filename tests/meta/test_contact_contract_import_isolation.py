"""Import isolation: ``contact_contract`` stays a neutral numpy-only leaf."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]

_HEAVY_ROOTS = frozenset({"torch", "mujoco", "mujoco_warp", "warp", "isaaclab", "omni"})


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


def _import_contact_contract_modules() -> str:
    return (
        "import importlib\n"
        "import pkgutil\n"
        "import sys\n"
        "import unigym.contact_contract as contract\n"
        "for info in pkgutil.iter_modules("
        "contract.__path__, contract.__name__ + '.'):\n"
        "    importlib.import_module(info.name)\n"
    )


def _unigym_isolation_checks() -> str:
    return (
        "unexpected_unigym = sorted(\n"
        "    name for name in sys.modules\n"
        "    if (name == 'unigym' or name.startswith('unigym.'))\n"
        "    and name != 'unigym'\n"
        "    and name != 'unigym.contact_contract'\n"
        "    and not name.startswith('unigym.contact_contract.')\n"
        ")\n"
        "assert not unexpected_unigym, unexpected_unigym\n"
    )


def _external_root_checks() -> str:
    return (
        "heavy = sorted(\n"
        "    name for name in sys.modules\n"
        f"    if name.split('.')[0] in set({sorted(_HEAVY_ROOTS)!r})\n"
        ")\n"
        "assert not heavy, heavy\n"
        "external = sorted(\n"
        "    root for root in {name.split('.')[0] for name in sys.modules}\n"
        "    if root != 'unigym'\n"
        "    and root != 'numpy'\n"
        "    and not root.startswith('_')\n"
        "    and root not in sys.stdlib_module_names\n"
        ")\n"
        "assert not external, external\n"
    )


@pytest.mark.subprocess
def test_contact_contract_imports_no_unigym_module() -> None:
    """Importing every contact-contract module loads no other ``unigym`` layer."""
    code = _import_contact_contract_modules() + _unigym_isolation_checks()
    result = _run_python(code)
    assert result.returncode == 0, result.stderr


@pytest.mark.subprocess
def test_contact_contract_imports_no_engine() -> None:
    """Importing every contact-contract module loads no engine or extra root."""
    code = _import_contact_contract_modules() + _external_root_checks()
    result = _run_python(code)
    assert result.returncode == 0, result.stderr
