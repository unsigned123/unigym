"""Capability-layer import graph: pure leaves and the registry façade."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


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


@pytest.mark.subprocess
def test_capabilities_import_no_backend_or_run_layer() -> None:
    """Importing the pure capability leaves pulls in no backend/run module."""
    code = (
        "import sys\n"
        "import unigym.capabilities.traits\n"
        "import unigym.capabilities.versions\n"
        "import unigym.capabilities.selection\n"
        "forbidden = sorted(\n"
        "    name for name in sys.modules\n"
        "    if name == 'unigym.backends'\n"
        "    or name.startswith('unigym.backends.')\n"
        "    or name == 'unigym.registration'\n"
        "    or name.startswith('unigym.registration.')\n"
        "    or name == 'unigym.run'\n"
        "    or name.startswith('unigym.run.')\n"
        ")\n"
        "assert not forbidden, forbidden\n"
    )
    result = _run_python(code)
    assert result.returncode == 0, result.stderr


@pytest.mark.subprocess
def test_run_api_import_does_not_pull_the_build_package_or_an_engine() -> None:
    """The private build exports stay lazy behind ``_build/__init__``."""
    code = (
        "import sys\n"
        "import unigym.run.api\n"
        "assert 'unigym.run._build.meta' not in sys.modules\n"
        "assert not [m for m in sys.modules "
        "if m.split('.')[0] in {'mujoco', 'mujoco_warp', 'warp', 'isaaclab'}]\n"
    )
    result = _run_python(code)
    assert result.returncode == 0, result.stderr


@pytest.mark.subprocess
def test_run_api_import_pulls_no_build_package_module() -> None:
    """The facade imports the spec/authoring layers, never the build package."""
    code = (
        "import sys\n"
        "import unigym.run.api\n"
        "forbidden = sorted(\n"
        "    name for name in sys.modules\n"
        "    if name == 'unigym.run._build'\n"
        "    or name.startswith('unigym.run._build.')\n"
        ")\n"
        "assert not forbidden, forbidden\n"
    )
    result = _run_python(code)
    assert result.returncode == 0, result.stderr


@pytest.mark.subprocess
def test_run_spec_package_imports_no_build_package_module() -> None:
    """The authoring/spec package never imports the private build package."""
    code = (
        "import sys\n"
        "import unigym.run._spec\n"
        "forbidden = sorted(\n"
        "    name for name in sys.modules\n"
        "    if name == 'unigym.run._build'\n"
        "    or name.startswith('unigym.run._build.')\n"
        ")\n"
        "assert not forbidden, forbidden\n"
    )
    result = _run_python(code)
    assert result.returncode == 0, result.stderr


@pytest.mark.subprocess
def test_domain_config_modules_import_no_run_layer() -> None:
    """Camera-contract and bridge parsers stay domain-local."""
    code = (
        "import sys\n"
        "import unigym.camera_contract.config\n"
        "import unigym.runtime.bridge_config\n"
        "forbidden = sorted(\n"
        "    name for name in sys.modules\n"
        "    if name == 'unigym.run' or name.startswith('unigym.run.')\n"
        ")\n"
        "assert not forbidden, forbidden\n"
    )
    result = _run_python(code)
    assert result.returncode == 0, result.stderr


@pytest.mark.subprocess
def test_sync_config_imports_no_run_layer() -> None:
    """The runner-owned sync config never imports the run layer."""
    code = (
        "import sys\n"
        "import unigym.runner.sync_config\n"
        "forbidden = sorted(\n"
        "    name for name in sys.modules\n"
        "    if name == 'unigym.run' or name.startswith('unigym.run.')\n"
        ")\n"
        "assert not forbidden, forbidden\n"
    )
    result = _run_python(code)
    assert result.returncode == 0, result.stderr


@pytest.mark.subprocess
def test_bindings_and_compose_import_no_engine() -> None:
    """The composition modules keep every engine import inside a factory."""
    code = (
        "import sys\n"
        "import unigym.backends.compose\n"
        "heavy = sorted(\n"
        "    name for name in sys.modules\n"
        "    if name.split('.')[0] in {'mujoco', 'mujoco_warp', 'warp', 'isaaclab', 'torch'}\n"
        ")\n"
        "assert not heavy, heavy\n"
    )
    result = _run_python(code)
    assert result.returncode == 0, result.stderr


@pytest.mark.subprocess
def test_runner_package_is_lazy_and_component_runner_still_resolves() -> None:
    """Importing the runner package does not execute ``runner.sync``."""
    code = (
        "import sys\n"
        "import unigym.runner\n"
        "assert 'unigym.runner.sync' not in sys.modules\n"
        "from unigym.runner import ComponentRunner\n"
        "assert ComponentRunner.__name__ == 'ComponentRunner'\n"
    )
    result = _run_python(code)
    assert result.returncode == 0, result.stderr


@pytest.mark.subprocess
def test_sync_config_does_not_load_the_run_layer_or_sync_engine() -> None:
    """The sync config stays independent of run and runner.sync."""
    code = (
        "import sys\n"
        "import unigym.runner.sync_config\n"
        "assert 'unigym.run.spec' not in sys.modules\n"
        "assert 'unigym.runner.sync' not in sys.modules\n"
    )
    result = _run_python(code)
    assert result.returncode == 0, result.stderr


@pytest.mark.subprocess
def test_run_spec_imports_no_runner_layer() -> None:
    """The session spec owns no runner or output declarations."""
    code = (
        "import sys\n"
        "import unigym.run.spec\n"
        "assert 'unigym.runner' not in sys.modules\n"
        "assert 'unigym.sink' not in sys.modules\n"
        "assert 'unigym.runner.sinks' not in sys.modules\n"
    )
    result = _run_python(code)
    assert result.returncode == 0, result.stderr


def test_removed_env_backend_layer_is_not_importable() -> None:
    """The EnvBackend/NeutralEnv layer is deleted, not aliased or shimmed."""
    import importlib

    for name in (
        "unigym.env",
        "unigym.env.neutral",
        "unigym.env.obs",
        "unigym.env.backends",
        "unigym.env.backends.base",
    ):
        with pytest.raises(ModuleNotFoundError):
            importlib.import_module(name)


def test_removed_sink_surface_is_not_importable() -> None:
    """The legacy Sink/sinks surface is deleted, not aliased or shimmed."""
    import importlib

    for name in (
        "unigym.sink",
        "unigym.runner.sinks",
        "unigym.runner.sinks.collect",
        "unigym.runner.sinks.declarations",
        "unigym.runner.sinks.fanout",
        "unigym.runner.sinks.selection",
    ):
        with pytest.raises(ModuleNotFoundError):
            importlib.import_module(name)


def test_registry_facade_is_removed() -> None:
    """The temporary pure-vocabulary façade is gone after the P1c cutover."""
    import importlib.util

    assert importlib.util.find_spec("unigym.backends.registry") is None


def test_backend_runtime_is_the_canonical_spec() -> None:
    """``BackendRuntime`` wraps exactly the canonical spec."""
    from unigym.backends.compose import backend_runtime
    from unigym.capabilities.specs import BACKEND_SPECS
    from unigym.capabilities.traits import CANONICAL_BACKENDS

    for name in CANONICAL_BACKENDS:
        runtime = backend_runtime(name)
        assert runtime.spec is BACKEND_SPECS[name]
        assert runtime.spec.name == name
