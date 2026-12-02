"""Canonical backend selection and live-stack validation.

Selection is canonical-only: the single supported backend is ``mujoco``.
This module depends only on :mod:`unigym.capabilities.traits` and
:mod:`unigym.capabilities.versions`.
"""

from __future__ import annotations

from dataclasses import dataclass

from unigym.capabilities.traits import CANONICAL_BACKENDS
from unigym.capabilities.versions import mujoco_version

__all__ = [
    "BackendSelectionError",
    "StackProbe",
    "canonical_or_error",
    "select_backend",
    "selection_error",
]


class BackendSelectionError(RuntimeError):
    """A backend was requested that the probe cannot satisfy."""

    def __init__(self, error: str, hint: str = ""):
        super().__init__(error)
        self.error = error
        self.hint = hint or "(none)"


def _canonical_hint() -> str:
    """The teaching hint shared by every rejection path."""
    return f"available backends: {', '.join(CANONICAL_BACKENDS)} (canonical names only)"


def canonical_or_error(name: str | None) -> str:
    """Return *name* if it is canonical, else raise ``BackendSelectionError``."""
    raw = "" if name is None else str(name).strip().lower()
    if raw in CANONICAL_BACKENDS:
        return raw
    raise BackendSelectionError(f"unknown env backend {name!r}", _canonical_hint())


@dataclass(frozen=True)
class StackProbe:
    """A snapshot of the engine stack a backend selection may require."""

    mujoco: tuple[int, int] | None = None


def selection_error(canonical: str, probe: StackProbe) -> BackendSelectionError | None:
    """Decide whether *canonical* is usable against *probe* (pure)."""
    if canonical not in CANONICAL_BACKENDS:
        return BackendSelectionError(
            f"unknown env backend {canonical!r}",
            _canonical_hint(),
        )
    if probe.mujoco is None:
        return BackendSelectionError(
            "backend 'mujoco' requested but the mujoco stack is not "
            "importable in this environment",
            "run on the host .venv_sim (pip install mujoco)",
        )
    return None


def _live_probe() -> StackProbe:
    """Snapshot the live stack for :func:`select_backend` (probes once)."""
    return StackProbe(mujoco=mujoco_version())


def select_backend(name: str | None) -> str:
    """Validate the explicit canonical backend against the live stack."""
    canonical = canonical_or_error(name)
    error = selection_error(canonical, _live_probe())
    if error is not None:
        raise error
    return canonical
