"""External component spec, build context and namespaced value scope.

An external pack registers a :class:`ComponentSpec`: the registration identity
(phase, signed priority, dependency names, component API and factory) and the
one in-process Python factory that builds the runtime component.  The factory
receives one :class:`ComponentBuildContext` -- a frozen build-time record with
no live backend, run, writer or logger -- and returns a
:class:`~unigym.components.base.Component`.

External value writes are namespaced under ``component/<component-name>/`` by
:class:`ComponentValueScope`; the shared read face stays
:attr:`~unigym.components.base.RunnerContext.value_store`.  Namespacing is a
correctness fence for trusted in-process pack code, not a security boundary.
"""

from __future__ import annotations

import math
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Final, TypeAlias, cast

import torch

from unigym._typing import JsonValue
from unigym._version_range import VersionRangeError, check_range, parse_range
from unigym.components.backend_config import ConfigureBackend
from unigym.components.base import Component, ComponentPhase
from unigym.components.control import ControlRequestChannel
from unigym.components.errors import ComponentRegistrationError, ComponentVersionError
from unigym.values import ValueKind, ValueStore

__all__ = [
    "COMPONENT_API",
    "CORE_COMPONENT_NAMES",
    "ComponentBuildContext",
    "ComponentFactory",
    "ComponentProfile",
    "ComponentSpec",
    "ComponentValueScope",
    "freeze_component_options",
    "is_reserved_component_name",
]

#: The explicit component API this core understands.
COMPONENT_API: Final[int] = 2

#: Core component names reserved against external registration.
CORE_COMPONENT_NAMES: frozenset[str] = frozenset(
    {
        "action",
        "observation",
        "reset",
        "condition",
        "output:collect",
        "output:bridge",
        "action:command",
        "action:observation",
    }
)

_PACK_NAME_RE = re.compile(r"^[a-z][a-z0-9_]*$")
_LOCAL_NAME = r"[a-z][a-z0-9_]*(?:\.[a-z][a-z0-9_]*)*"
_COMPONENT_NAME_RE = re.compile(rf"^[a-z][a-z0-9_]*\.{_LOCAL_NAME}$")
_VALUE_SEGMENT_RE = re.compile(r"^[a-z][a-z0-9_]*$")
_CORE_VALUE_ROOTS = frozenset({"action", "obs", "runtime", "condition"})
_PHASES = frozenset({"before_step", "after_step"})


ComponentFactory: TypeAlias = Callable[["ComponentBuildContext"], Component]
"""One in-process factory: build context -> runtime component instance."""


def is_reserved_component_name(name: str) -> bool:
    """Whether *name* is a reserved core component name."""
    return name in CORE_COMPONENT_NAMES


def _require_pack(pack: object, *, field_name: str) -> str:
    if not isinstance(pack, str) or _PACK_NAME_RE.fullmatch(pack) is None:
        raise ComponentRegistrationError(
            f"{field_name} {pack!r} must be lowercase snake_case [a-z][a-z0-9_]*"
        )
    return pack


def _require_component_name(name: object, *, pack: str, field_name: str) -> str:
    if not isinstance(name, str) or _COMPONENT_NAME_RE.fullmatch(name) is None:
        raise ComponentRegistrationError(
            f"{field_name} {name!r} must be '<pack>.<local>' where <local> is "
            "dot-separated lowercase snake_case"
        )
    first, _, _ = name.partition(".")
    if first != pack:
        raise ComponentRegistrationError(
            f"{field_name} {name!r} must start with the declaring pack {pack!r}"
        )
    if is_reserved_component_name(name):
        raise ComponentRegistrationError(f"{field_name} {name!r} is a reserved core component name")
    return name


def _freeze_json(value: object, *, where: str) -> JsonValue:
    """Freeze one JSON value into read-only data, recursively."""
    if isinstance(value, Mapping):
        frozen: dict[str, JsonValue] = {}
        for key, item in value.items():
            if not isinstance(key, str) or not key:
                raise ComponentRegistrationError(
                    f"{where} keys must be non-empty strings, got {key!r}"
                )
            frozen[key] = _freeze_json(item, where=f"{where}.{key}")
        return cast(JsonValue, MappingProxyType(frozen))
    if isinstance(value, (list, tuple)):
        return cast(JsonValue, tuple(_freeze_json(item, where=where) for item in value))
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    raise ComponentRegistrationError(f"{where} value {value!r} is not JSON data")


def freeze_component_options(
    options: object,
    *,
    field_name: str = "options",
) -> Mapping[str, JsonValue]:
    """Validate and deep-freeze one JSON options mapping."""
    if not isinstance(options, Mapping):
        raise ComponentRegistrationError(
            f"{field_name} must be a mapping, got {type(options).__name__}"
        )
    frozen = _freeze_json(options, where=field_name)
    assert isinstance(frozen, Mapping)
    return cast(Mapping[str, JsonValue], frozen)


@dataclass(frozen=True, slots=True)
class ComponentValueScope:
    """Write-only namespaced value face bound to one external component.

    Local names are slash-separated lowercase snake paths; the scope prefixes
    every write with ``component/<component-name>/``.  The scope intentionally
    exposes no read face: the runtime context's shared ``value_store`` is the
    read face.
    """

    _store: ValueStore = field(repr=False, compare=False)
    _component: str = field(repr=False)
    _prefix: str = field(repr=False, compare=False)

    def __init__(self, store: ValueStore, component: str) -> None:
        if not isinstance(store, ValueStore):
            raise TypeError(
                "ComponentValueScope store must be a ValueStore, got " f"{type(store).__name__}"
            )
        if not isinstance(component, str) or _COMPONENT_NAME_RE.fullmatch(component) is None:
            raise ValueError(
                f"ComponentValueScope component {component!r} must be an external "
                "component name '<pack>.<local>'"
            )
        object.__setattr__(self, "_store", store)
        object.__setattr__(self, "_component", component)
        object.__setattr__(self, "_prefix", f"component/{component}")

    @property
    def component(self) -> str:
        """The bound external component name."""
        return self._component

    @property
    def prefix(self) -> str:
        """The value-name prefix every write receives."""
        return self._prefix

    def publish(
        self,
        name: str,
        payload: torch.Tensor | JsonValue,
        *,
        kind: ValueKind = "level",
        env_ids: Sequence[int] | None = None,
    ) -> None:
        """Publish a local value under the component namespace."""
        self._store.publish(self._prefix, self._full(name), payload, kind=kind, env_ids=env_ids)

    def emit(
        self,
        name: str,
        payload: torch.Tensor | JsonValue,
        *,
        env_ids: Sequence[int] | None = None,
    ) -> None:
        """Emit a one-tick event under the component namespace."""
        self._store.emit(self._prefix, self._full(name), payload, env_ids=env_ids)

    def clear(self, name: str) -> None:
        """Remove a local value; ownership claims remain in the store."""
        self._store.clear(self._prefix, self._full(name))

    def _full(self, name: object) -> str:
        if not isinstance(name, str) or not name:
            raise ValueError(f"component value name must be a non-empty str, got {name!r}")
        if name.startswith("/") or name.endswith("/") or "//" in name:
            raise ValueError(f"component value name {name!r} must be a slash-separated path")
        segments = name.split("/")
        for segment in segments:
            if _VALUE_SEGMENT_RE.fullmatch(segment) is None:
                raise ValueError(
                    f"component value name {name!r} segments must be lowercase " "snake_case"
                )
        if segments[0] in _CORE_VALUE_ROOTS:
            raise ValueError(
                f"component value name {name!r} may not claim the core "
                f"{segments[0]!r} namespace; publish under a local name"
            )
        return f"{self._prefix}/{name}"


@dataclass(frozen=True, slots=True)
class ComponentBuildContext:
    """The frozen build-time context passed to one external factory.

    It carries no live backend, run, writer, logger or arbitrary metadata bag.
    ``options`` is deep-frozen JSON and ``values`` is the component's write
    scope, shared with the runtime instance the factory returns.
    """

    pack: str
    name: str
    num_envs: int
    device: torch.device
    policy_dt: float
    options: Mapping[str, JsonValue]
    values: ComponentValueScope
    requests: ControlRequestChannel
    output_dir: str | None
    run_dir: str | None

    def __post_init__(self) -> None:
        pack = _require_pack(self.pack, field_name="ComponentBuildContext.pack")
        _require_component_name(self.name, pack=pack, field_name="ComponentBuildContext.name")
        if isinstance(self.num_envs, bool) or not isinstance(self.num_envs, int):
            raise ValueError(
                "ComponentBuildContext.num_envs must be a positive int, " f"got {self.num_envs!r}"
            )
        if self.num_envs < 1:
            raise ValueError(
                f"ComponentBuildContext.num_envs must be positive, got {self.num_envs}"
            )
        if not isinstance(self.device, torch.device):
            raise TypeError(
                "ComponentBuildContext.device must be a torch.device, got "
                f"{type(self.device).__name__}"
            )
        if (
            isinstance(self.policy_dt, bool)
            or not isinstance(self.policy_dt, (int, float))
            or not math.isfinite(self.policy_dt)
            or self.policy_dt <= 0
        ):
            raise ValueError(
                f"ComponentBuildContext.policy_dt must be a positive finite number, "
                f"got {self.policy_dt!r}"
            )
        object.__setattr__(self, "policy_dt", float(self.policy_dt))
        object.__setattr__(
            self,
            "options",
            freeze_component_options(self.options, field_name="ComponentBuildContext.options"),
        )
        if not isinstance(self.values, ComponentValueScope):
            raise TypeError(
                "ComponentBuildContext.values must be a ComponentValueScope, got "
                f"{type(self.values).__name__}"
            )
        if not isinstance(self.requests, ControlRequestChannel):
            raise TypeError(
                "ComponentBuildContext.requests must implement the ControlRequestChannel "
                f"protocol, got {type(self.requests).__name__}"
            )
        for field_name in ("output_dir", "run_dir"):
            value = getattr(self, field_name)
            if value is not None and (not isinstance(value, str) or not value):
                raise ValueError(
                    f"ComponentBuildContext.{field_name} must be a non-empty str or None, "
                    f"got {value!r}"
                )


@dataclass(frozen=True, slots=True)
class ComponentSpec:
    """One external component registration identity and its factory."""

    pack: str
    name: str
    phase: ComponentPhase
    priority: int
    factory: ComponentFactory
    configure_backend: ConfigureBackend | None = None
    requires: tuple[str, ...] = ()
    api: int = COMPONENT_API
    requires_unigym: str | None = None
    may_request_terminal: bool = False
    may_request_reset: bool = False
    may_request_stop: bool = False

    def __post_init__(self) -> None:
        pack = _require_pack(self.pack, field_name="ComponentSpec.pack")
        _require_component_name(self.name, pack=pack, field_name="ComponentSpec.name")
        if self.phase not in _PHASES:
            raise ComponentRegistrationError(
                f"ComponentSpec.phase must be one of {sorted(_PHASES)}, got {self.phase!r}"
            )
        if isinstance(self.priority, bool) or not isinstance(self.priority, int):
            raise ComponentRegistrationError(
                f"ComponentSpec.priority must be an int, got {self.priority!r}"
            )
        if not callable(self.factory):
            raise ComponentRegistrationError(
                f"ComponentSpec.factory for {self.name!r} must be callable, got "
                f"{type(self.factory).__name__}"
            )
        if self.configure_backend is not None and not callable(self.configure_backend):
            raise ComponentRegistrationError(
                f"ComponentSpec.configure_backend for {self.name!r} must be callable "
                f"or None, got {type(self.configure_backend).__name__}"
            )
        requires = self.requires
        if isinstance(requires, (str, bytes)) or not isinstance(requires, Sequence):
            raise ComponentRegistrationError(
                f"ComponentSpec.requires for {self.name!r} must be a tuple of names, "
                f"got {type(requires).__name__}"
            )
        normalized = tuple(requires)
        for dependency in normalized:
            if not isinstance(dependency, str) or not dependency.strip():
                raise ComponentRegistrationError(
                    f"ComponentSpec.requires for {self.name!r} contains a non-empty "
                    f"name violation: {dependency!r}"
                )
        if len(set(normalized)) != len(normalized):
            raise ComponentRegistrationError(
                f"ComponentSpec.requires for {self.name!r} contains duplicates: {normalized!r}"
            )
        if self.name in normalized:
            raise ComponentRegistrationError(
                f"ComponentSpec.requires for {self.name!r} may not contain itself"
            )
        object.__setattr__(self, "requires", normalized)
        for field_name, value in (
            ("may_request_terminal", self.may_request_terminal),
            ("may_request_reset", self.may_request_reset),
            ("may_request_stop", self.may_request_stop),
        ):
            if not isinstance(value, bool):
                raise ComponentRegistrationError(
                    f"ComponentSpec.{field_name} for {self.name!r} must be a bool, "
                    f"got {value!r}"
                )
        if isinstance(self.api, bool) or not isinstance(self.api, int) or self.api != COMPONENT_API:
            raise ComponentVersionError(
                f"component {self.name!r} declares api {self.api!r}; this core "
                f"supports component api {COMPONENT_API}"
            )
        if self.requires_unigym is not None:
            if not isinstance(self.requires_unigym, str) or not self.requires_unigym.strip():
                raise ComponentVersionError(
                    f"component {self.name!r} requires_unigym must be a non-empty "
                    f"range, got {self.requires_unigym!r}"
                )
            try:
                parse_range(self.requires_unigym)
            except VersionRangeError as err:
                raise ComponentVersionError(
                    f"component {self.name!r} requires_unigym is invalid: {err}"
                ) from err

    def check_unigym(self, *, version: str | None = None) -> None:
        """Fail unless the declared ``requires_unigym`` range is satisfied."""
        if self.requires_unigym is None:
            return
        try:
            check_range(
                self.requires_unigym,
                what=f"component {self.name!r}",
                version=version,
            )
        except VersionRangeError as err:
            raise ComponentVersionError(str(err)) from err


@dataclass(frozen=True, slots=True)
class ComponentProfile:
    """A named, pack-owned selection of components plus per-component options."""

    pack: str
    name: str
    components: tuple[str, ...]
    options: Mapping[str, Mapping[str, JsonValue]] = field(
        default_factory=lambda: MappingProxyType({})
    )

    def __post_init__(self) -> None:
        pack = _require_pack(self.pack, field_name="ComponentProfile.pack")
        _require_component_name(self.name, pack=pack, field_name="ComponentProfile.name")
        raw_components = self.components
        if isinstance(raw_components, (str, bytes)) or not isinstance(raw_components, Sequence):
            raise ComponentRegistrationError(
                f"ComponentProfile.components for {self.name!r} must be a tuple of "
                f"names, got {type(raw_components).__name__}"
            )
        components = tuple(raw_components)
        if not components:
            raise ComponentRegistrationError(
                f"ComponentProfile {self.name!r} must select at least one component"
            )
        for component in components:
            if not isinstance(component, str) or not component:
                raise ComponentRegistrationError(
                    f"ComponentProfile {self.name!r} contains a non-empty name "
                    f"violation: {component!r}"
                )
            if is_reserved_component_name(component):
                continue
            if _COMPONENT_NAME_RE.fullmatch(component) is None:
                raise ComponentRegistrationError(
                    f"ComponentProfile {self.name!r} component {component!r} must be "
                    "a core component name or an external '<pack>.<local>' name"
                )
            first, _, _ = component.partition(".")
            if first != pack:
                raise ComponentRegistrationError(
                    f"ComponentProfile {self.name!r} may only name components from "
                    f"pack {pack!r}, got {component!r}"
                )
        if len(set(components)) != len(components):
            raise ComponentRegistrationError(
                f"ComponentProfile {self.name!r} contains duplicate components: " f"{components!r}"
            )
        object.__setattr__(self, "components", components)

        raw_options = self.options
        if not isinstance(raw_options, Mapping):
            raise ComponentRegistrationError(
                f"ComponentProfile.options for {self.name!r} must be a mapping, got "
                f"{type(raw_options).__name__}"
            )
        unknown = sorted(str(key) for key in raw_options if key not in components)
        if unknown:
            raise ComponentRegistrationError(
                f"ComponentProfile {self.name!r} options name keys {unknown} that are "
                f"not selected components; selected: {list(components)}"
            )
        frozen: dict[str, Mapping[str, JsonValue]] = {}
        for component, options in raw_options.items():
            frozen[str(component)] = freeze_component_options(
                options,
                field_name=f"ComponentProfile.options[{component!r}]",
            )
        object.__setattr__(self, "options", MappingProxyType(frozen))
