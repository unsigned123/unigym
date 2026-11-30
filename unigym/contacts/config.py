"""Contact section parsing for a run.

The ``contacts:`` grammar (one list of group declarations) is owned here.  The
manager factory consumes the parsed :class:`ContactConfig` and keeps ref
validation against the run's articulation/body-set/prop tables plus backend
dispatch.  This module stays numpy/torch-only at import time.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from unigym._typing import JsonValue

from .base import ContactGroupConfig

if TYPE_CHECKING:
    from unigym.props.base import PropManager

__all__ = ["ContactConfig", "fixture_prop_names", "parse_contact_config"]


@dataclass(frozen=True)
class ContactConfig:
    """The parsed contact declarations (list grammar, duplicate-checked)."""

    groups: tuple[ContactGroupConfig, ...]


def parse_contact_config(
    section: JsonValue,
    *,
    config_path: str,
) -> ContactConfig | None:
    """Parse the ``contacts:`` section into a :class:`ContactConfig`.

    A missing/empty section returns ``None`` (no manager, zero code paths).
    Every entry is converted through :meth:`ContactGroupConfig.from_yaml`;
    duplicate group names fail fast.
    """
    if not section:
        return None
    if not isinstance(section, list):
        raise ValueError(
            f"{config_path}: contacts must be a list of group mappings, "
            f"got {type(section).__name__}"
        )
    specs = tuple(ContactGroupConfig.from_yaml(entry) for entry in section)
    names = [spec.name for spec in specs]
    if len(set(names)) != len(names):
        duplicate = sorted({name for name in names if names.count(name) > 1})
        raise ValueError(f"{config_path}: duplicate contact group names in yaml: {duplicate}")
    return ContactConfig(groups=specs)


def fixture_prop_names(prop_manager: PropManager | None) -> frozenset[str]:
    """Contact-owner fixture classification for the declared props.

    Anchored articulated props (``articulation`` / ``usd_articulation``) are
    fixtures; every free/rigid kind -- including ``free_articulation`` -- is an
    object.  A fixture ref for a free prop therefore fails inventory resolution
    with candidates instead of silently flipping ownership.
    """
    if prop_manager is None:
        return frozenset()
    return frozenset(
        spec.name
        for spec in prop_manager.specs
        if spec.type in ("articulation", "usd_articulation")
    )
