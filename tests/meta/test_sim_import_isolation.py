"""Import isolation: ``unigym`` stays engine-free and the removed sim face is gone."""

from __future__ import annotations

import subprocess
import sys

import pytest

_HEAVY_ROOTS = frozenset({"torch", "mujoco", "isaaclab", "omni", "warp"})


@pytest.mark.subprocess
def test_import_unigym_loads_no_heavy_backend() -> None:
    """A fresh interpreter importing ``unigym`` loads no engine/torch."""
    code = (
        "import sys\n"
        "import unigym\n"
        "heavy = sorted(m for m in sys.modules if m.split('.')[0] in "
        f"{sorted(_HEAVY_ROOTS)!r})\n"
        "assert not heavy, heavy\n"
    )

    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)

    assert result.returncode == 0, result.stderr


@pytest.mark.subprocess
def test_removed_sim_facade_is_not_importable() -> None:
    """The experimental simulation facade was removed with the non-neutral path."""
    code = (
        "import importlib.util\n"
        "assert importlib.util.find_spec('unigym.sim') is None\n"
        "try:\n"
        "    import unigym.sim\n"
        "except ModuleNotFoundError:\n"
        "    pass\n"
        "else:\n"
        "    raise AssertionError('unigym.sim is importable')\n"
    )

    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)

    assert result.returncode == 0, result.stderr
