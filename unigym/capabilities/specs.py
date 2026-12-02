"""Pure backend metadata specs (``BackendSpec`` and the canonical spec table).

A :class:`BackendSpec` describes *what* a backend is and what it can do.  It
contains no callables and imports no concrete backend module.  The neutral
backend contract owns the served capabilities; this module only owns the
canonical composition metadata.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from types import MappingProxyType

from unigym.assets.asset_ref import ASSET_FORMATS
from unigym.capabilities.selection import canonical_or_error
from unigym.capabilities.traits import CANONICAL_BACKENDS

__all__ = [
    "BACKEND_SPECS",
    "BackendSpec",
    "backend_spec",
    "normalize_asset_formats",
    "normalize_backend_param_keys",
    "validate_backend_options",
]


def normalize_asset_formats(name: str, formats: Iterable[str]) -> tuple[str, ...]:
    """Validate and freeze one backend's asset-format preference list."""
    ordered = tuple(str(value) for value in formats)
    unknown = sorted(set(ordered) - set(ASSET_FORMATS))
    if not ordered:
        raise ValueError(
            f"backend {name!r} must declare at least one asset format; "
            f"allowed formats are {list(ASSET_FORMATS)}"
        )
    if unknown:
        raise ValueError(
            f"backend {name!r} declares unknown asset format(s) {unknown}; "
            f"allowed formats are {list(ASSET_FORMATS)}"
        )
    if len(set(ordered)) != len(ordered):
        raise ValueError(f"backend {name!r} repeats an asset format: {list(ordered)}")
    return ordered


def normalize_backend_param_keys(name: str, keys: Iterable[str]) -> frozenset[str]:
    """Validate and freeze the ``backend_params.<backend>`` key vocabulary."""
    normalized = frozenset(str(key) for key in keys)
    if any(not key.replace("_", "").isalnum() or key != key.lower() for key in normalized):
        raise ValueError(
            f"backend {name!r} backend_param_keys must be snake_case: {sorted(normalized)}"
        )
    return normalized


@dataclass(frozen=True)
class BackendSpec:
    """Pure metadata of one registered backend (no construction callables)."""

    name: str
    """Canonical backend name (``mujoco``)."""
    options_schema: Mapping[str, object] = field(default_factory=dict)
    """Backend-private ``env.backend_options.<backend>`` schema."""
    asset_formats: tuple[str, ...] = ()
    """Supported robot asset formats in backend preference order."""
    scene_provider_consumer: bool = False
    """Consumes ``env.params.scene_provider`` and composes its neutral scene."""
    content_fill: bool = False
    """Supports the neutral ``objects:`` content fill (has a content router)."""
    backend_param_keys: frozenset[str] = frozenset()
    """Keys a backend accepts under ``backend_params.<backend>``."""

    def __post_init__(self) -> None:
        """Validate and freeze the pure metadata fields."""
        object.__setattr__(
            self, "asset_formats", normalize_asset_formats(self.name, self.asset_formats)
        )
        object.__setattr__(
            self,
            "backend_param_keys",
            normalize_backend_param_keys(self.name, self.backend_param_keys),
        )


# MuJoCo-family compose options (backend-private).
_MJ_COMPOSE_OPTIONS: Mapping[str, object] = {"compose": {"auto_prefix": False}}

BACKEND_SPECS: Mapping[str, BackendSpec] = MappingProxyType(
    {
        "mujoco": BackendSpec(
            name="mujoco",
            options_schema=_MJ_COMPOSE_OPTIONS,
            asset_formats=("mjcf",),
            scene_provider_consumer=True,
        ),
    }
)


if tuple(BACKEND_SPECS) != CANONICAL_BACKENDS:
    raise RuntimeError(
        "backend spec table order does not match "
        "unigym.capabilities.CANONICAL_BACKENDS: "
        f"{tuple(BACKEND_SPECS)} != {CANONICAL_BACKENDS}"
    )


def backend_spec(name: str) -> BackendSpec:
    """Return the pure metadata spec for canonical backend *name*.

    Raises:
        BackendSelectionError: *name* is not a canonical backend name.
    """
    return BACKEND_SPECS[canonical_or_error(name)]


# --------------------------------------------------------------------------- #
# backend-private options
# --------------------------------------------------------------------------- #
def _dotted_options(schema: Mapping[str, object], prefix: str = "") -> list[str]:
    """Every supported option path of one nested schema (stable order)."""
    out = []
    for key, value in schema.items():
        path = f"{prefix}{key}"
        if isinstance(value, Mapping):
            out.extend(_dotted_options(value, f"{path}."))
        else:
            out.append(path)
    return out


def _validate_options_block(
    schema: Mapping[str, object], options: Mapping[str, object], path: str
) -> dict[str, object]:
    """Validate one nested option block against *schema* (fail-fast)."""
    unknown = sorted(set(options) - set(schema))
    if unknown:
        supported = _dotted_options(schema, path)
        raise ValueError(
            f"backend_options: unknown option keys {unknown} at "
            f"{path.rstrip('.')!r}; supported options: {supported}"
        )
    out = {}
    for key, spec in schema.items():
        full = f"{path}{key}"
        value = options.get(key, spec if not isinstance(spec, Mapping) else {})
        if isinstance(spec, Mapping):
            if not isinstance(value, Mapping):
                raise ValueError(
                    f"backend_options: {full} must be a mapping; supported "
                    f"options: {_dotted_options(schema, path)}"
                )
            out[key] = _validate_options_block(spec, value, f"{full}.")
            continue
        if isinstance(spec, bool) and not isinstance(value, bool):
            raise ValueError(f"backend_options: {full} must be a bool, got {value!r}")
        out[key] = value
    return out


_OPTION_NAMESPACES = {"mujoco": ("mujoco",)}


def validate_backend_options(
    backend: str, options: Mapping[str, object] | None
) -> dict[str, object]:
    """Validate ``env.backend_options`` and return only *backend*'s options.

    Args:
        backend: The requested canonical backend name.
        options: The raw ``env.backend_options`` mapping.

    Returns:
        The normalized option tree for this backend only (defaults applied).

    Raises:
        ValueError: A malformed block, an unknown backend namespace, an
            unknown option key or an option the backend does not declare.
        BackendSelectionError: *backend* is not a canonical name.
    """
    if options is None:
        options = {}
    if not isinstance(options, Mapping):
        raise ValueError(f"env.backend_options must be a mapping, got {type(options).__name__}")
    canonical = canonical_or_error(backend)
    accepted = _OPTION_NAMESPACES[canonical]
    foreign = sorted(set(options) - set(accepted))
    if foreign:
        raise ValueError(
            f"env.backend_options declares {foreign}, but the selected "
            f"backend {canonical!r} only accepts its own namespace "
            f"{list(accepted)}"
        )
    supplied = {}
    for key in accepted:
        if key in options:
            supplied = options[key]
            break
    spec = BACKEND_SPECS[canonical]
    if not spec.options_schema:
        if supplied:
            keys = sorted(supplied) if isinstance(supplied, Mapping) else []
            raise ValueError(
                f"backend {canonical!r} declares no backend_options (unknown "
                f"keys {keys}); supported options: []"
            )
        return {}
    if not isinstance(supplied, Mapping):
        raise ValueError(
            f"env.backend_options.{canonical} must be a mapping, got {type(supplied).__name__}"
        )
    return _validate_options_block(spec.options_schema, supplied, "")
