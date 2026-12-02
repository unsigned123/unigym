"""Termination registry + builders (live-only, unit-testable).

Each term receives the read-only live :class:`~unigym.evaluation.EvalContext`
and returns a per-env bool mask.  ``FallTermination`` and
``JointLimitTermination`` delegate their predicates to the canonical conditions
in ``unigym.conditions`` via local imports, keeping this package import
torch-free.  Yaml usage (top-level ``terminations``
section, optional; entries are OR-combined — any term firing marks the env
"terminated" for logging; nothing actually resets in collection mode)::

    terminations:
      - name: fall
        articulation: g1            # REQUIRED for per-articulation terms
        params: {height_threshold: 0.15, tilt_threshold: 0.8}
      - name: base_contact
        articulation: g1
        params: {body_names: "base", force_threshold: 5.0}
      - name: joint_limits
        articulation: g1
        params: {margin: 0.05}

Explicit articulation ownership: every per-articulation term carries an
explicit ``articulation`` (top-level or under ``params``).  There is no
single-binding injection: a missing ``articulation`` fails fast at
construction, whether the run has one binding or several.
"""

from __future__ import annotations

import inspect
from collections.abc import Callable, Mapping, Sequence

from unigym.provenance import (
    OriginTable,
    ProviderOrigin,
    ProviderRef,
    RegistrySnapshot,
)

from .articulation import ArticulationTermination
from .base import Termination
from .composite import InvertedTermination, TerminationGroup
from .fall import (
    COS_DEFAULT_TILT,
    DEFAULT_HEIGHT_THRESHOLD,
    DEFAULT_TILT_THRESHOLD,
    FallTermination,
)
from .base_contact import BaseContactTermination
from .joint_limits import JointLimitTermination

TERMINATION_REGISTRY: dict[str, Callable[..., Termination]] = {
    "fall": FallTermination,
    "base_contact": BaseContactTermination,
    "joint_limits": JointLimitTermination,
}

_TERMINATION_ORIGINS = OriginTable(
    {
        "fall": ProviderOrigin(kind="core"),
        "base_contact": ProviderOrigin(kind="core"),
        "joint_limits": ProviderOrigin(kind="core"),
    },
)
"""Private provenance side table beside :data:`TERMINATION_REGISTRY`."""

TerminationRegistrySnapshot = RegistrySnapshot[str, Callable[..., Termination]]
"""The origin-aware termination registry snapshot type."""


def register_termination(
    name: str,
    cls: Callable[..., Termination],
    *,
    origin: ProviderOrigin | None = None,
) -> Callable[..., Termination]:
    """Register one termination class in the process-global registry.

    The registered class is live-only: :meth:`Termination.check` must be
    ``check(self, ctx)`` and receive the read-only
    :class:`~unigym.evaluation.EvalContext`.  ``build_terminations`` inspects
    every instantiated term and rejects a legacy ``check(self, state)`` (or any
    other arity) at build time.  There is no compatibility shim and no recorded
    termination state path.

    Args:
        name: Termination name the run config selects in ``terminations[].name``.
        cls: A callable returning a :class:`Termination`.
        origin: Internal/runtime-only provenance; pack authors never pass it.
            A registration without an origin reports
            :meth:`ProviderOrigin.unknown`.

    Returns:
        *cls*, so the helper can be used as a decorator.

    Raises:
        ValueError: The name is malformed or already registered, or *cls* is
            not callable.
        TypeError: *origin* is not a :class:`ProviderOrigin`.
    """
    from unigym.registration import PackFace, require_registration

    require_registration(PackFace.TERMINATION, name=name)
    if (
        not isinstance(name, str)
        or not name
        or any(c not in "abcdefghijklmnopqrstuvwxyz0123456789_" for c in name)
    ):
        raise ValueError(f"termination name {name!r} must be lowercase snake_case")
    if name in TERMINATION_REGISTRY:
        raise ValueError(f"termination {name!r} registered twice")
    if not callable(cls):
        raise ValueError(f"termination {name!r} must be callable")
    if origin is not None and not isinstance(origin, ProviderOrigin):
        raise TypeError(
            f"termination {name!r}: origin must be a ProviderOrigin, "
            f"got {type(origin).__name__}"
        )
    TERMINATION_REGISTRY[name] = cls
    if origin is None:
        _TERMINATION_ORIGINS.remove(name)
    else:
        _TERMINATION_ORIGINS.set(name, origin)
    return cls


def attribute_termination(name: str, origin: ProviderOrigin) -> None:
    """Attach runtime-owned provenance to an already-registered termination.

    This is the pack runtime's activation-window attribution boundary, not
    pack-author API: pack code registers through :func:`register_termination`
    and never passes an origin.  It may only label an entry whose current
    origin is absent or ``unknown``.

    Raises:
        ValueError: The termination is unknown or already has an attributed
            origin.
        TypeError: *origin* is not a :class:`ProviderOrigin`.
    """
    if name not in TERMINATION_REGISTRY:
        raise ValueError(
            f"termination {name!r} is not registered "
            f"(registered terminations: {sorted(TERMINATION_REGISTRY)})"
        )
    if not isinstance(origin, ProviderOrigin):
        raise TypeError(
            f"termination {name!r}: origin must be a ProviderOrigin, "
            f"got {type(origin).__name__}"
        )
    existing = _TERMINATION_ORIGINS.get(name)
    if existing is not None and existing.kind != "unknown":
        raise ValueError(
            f"termination {name!r} already has a {existing.kind!r} origin; "
            "only an unattributed registration may be labeled"
        )
    _TERMINATION_ORIGINS.set(name, origin)


def termination_origin(name: str) -> ProviderOrigin:
    """Return the origin of one registered termination (never ``None``).

    The built-in ``fall``, ``base_contact`` and ``joint_limits`` terminations
    report ``kind="core"``.  A registered termination with no recorded origin
    returns :meth:`ProviderOrigin.unknown`; an unknown name raises a teaching
    ``ValueError``.
    """
    if name not in TERMINATION_REGISTRY:
        raise ValueError(
            f"termination {name!r} is not registered "
            f"(registered terminations: {sorted(TERMINATION_REGISTRY)})"
        )
    return _TERMINATION_ORIGINS.origin(name)


def termination_providers(kind: str | None = None) -> tuple[ProviderRef, ...]:
    """Return the registered terminations as live :class:`ProviderRef` records.

    ``kind`` selects the provider kind; the termination registry owns only
    ``"termination"``, so any other kind returns an empty tuple (``None``
    returns every record).  Records are ordered by name.
    """
    if kind is not None and kind != "termination":
        return ()
    return tuple(
        ProviderRef(
            name=name,
            kind="termination",
            origin=_TERMINATION_ORIGINS.origin(name),
        )
        for name in sorted(TERMINATION_REGISTRY)
    )


def snapshot_termination_registry() -> TerminationRegistrySnapshot:
    """Return a total snapshot of the termination classes and their origins."""
    return RegistrySnapshot.capture(TERMINATION_REGISTRY, _TERMINATION_ORIGINS)


def restore_termination_registry(snapshot: TerminationRegistrySnapshot) -> None:
    """Restore the termination classes and origins to exactly *snapshot*."""
    if not isinstance(snapshot, RegistrySnapshot):
        raise TypeError(
            "restore_termination_registry expects a TerminationRegistrySnapshot, "
            f"got {type(snapshot).__name__}"
        )
    snapshot.restore(TERMINATION_REGISTRY, _TERMINATION_ORIGINS)


def _require_live_check(term: Termination) -> None:
    """Reject a term that does not implement the live ``check(self, ctx)``."""
    signature = inspect.signature(term.check)
    positional = [
        parameter
        for parameter in signature.parameters.values()
        if parameter.kind
        in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    ]
    variadic = any(
        parameter.kind is inspect.Parameter.VAR_POSITIONAL
        for parameter in signature.parameters.values()
    )
    if variadic or len(positional) != 1 or positional[0].name != "ctx":
        raise ValueError(
            f"termination {term.name!r} ({type(term).__name__}) must implement "
            f"check(self, ctx); got check{signature}"
        )


def build_terminations(cfg: Sequence[object] | None) -> list[Termination]:
    """Build a list of terminations from the yaml ``terminations`` section.

    Per-articulation terms must carry an explicit ``articulation`` (top-level
    or under ``params``); the term's own base class enforces it.  Every
    instantiated term must implement the live ``check(self, ctx)`` signature;
    a legacy ``check(self, state)`` or a different arity fails at build time,
    not on the first tick.  ``None``/empty cfg -> empty list.
    """
    terms: list[Termination] = []
    if not cfg:
        return terms
    for raw_entry in cfg:
        if not isinstance(raw_entry, Mapping):
            raise TypeError("each termination entry must be a mapping")
        entry = raw_entry
        name = entry.get("name")
        if not isinstance(name, str) or name not in TERMINATION_REGISTRY:
            raise ValueError(
                f"unknown termination {name!r}; available: {sorted(TERMINATION_REGISTRY)}"
            )
        raw_params = entry.get("params", {})
        if not isinstance(raw_params, Mapping):
            raise TypeError(f"termination {name!r} params must be a mapping")
        params: dict[str, object] = {str(key): value for key, value in raw_params.items()}
        explicit = entry.get("articulation")
        if explicit is not None:
            params["articulation"] = explicit
        term = TERMINATION_REGISTRY[name](params, name=name)
        _require_live_check(term)
        if entry.get("invert", False):  # NOT(term) health conditions
            term = InvertedTermination(term, name=name)
        terms.append(term)
    return terms


def build_termination_group(cfg: Sequence[object] | None, mode: str = "or") -> TerminationGroup:
    """Build an OR (default) TerminationGroup from the yaml section.

    ``None``/empty cfg -> empty group that never fires (no default fall
    group is synthesised).
    """
    return TerminationGroup(build_terminations(cfg), mode=mode)


__all__ = [
    "Termination",
    "ArticulationTermination",
    "TerminationGroup",
    "InvertedTermination",
    "FallTermination",
    "BaseContactTermination",
    "JointLimitTermination",
    "TERMINATION_REGISTRY",
    "TerminationRegistrySnapshot",
    "DEFAULT_HEIGHT_THRESHOLD",
    "DEFAULT_TILT_THRESHOLD",
    "COS_DEFAULT_TILT",
    "attribute_termination",
    "build_terminations",
    "build_termination_group",
    "register_termination",
    "restore_termination_registry",
    "snapshot_termination_registry",
    "termination_origin",
    "termination_providers",
]
