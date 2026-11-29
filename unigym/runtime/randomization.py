"""``randomization.events`` parsing and backend event construction.

The parser owns only the section grammar (a mapping with a list of event
terms); event-term semantics stay in the backend's ``build_events`` factory.
The module does not import the run layer.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from unigym._typing import JsonValue
from unigym.errors import ConfigError

__all__ = ["EventsConfig", "build_events", "parse_events_config"]


@dataclass(frozen=True)
class EventsConfig:
    """The parsed randomization event terms."""

    events: tuple[JsonValue, ...]


def parse_events_config(
    randomization: JsonValue,
    *,
    config_path: str,
) -> EventsConfig | None:
    """Parse ``randomization.events`` into an :class:`EventsConfig`.

    A missing section or an empty ``events`` list returns ``None`` (no event
    construction).  The section must be a mapping and ``events`` a list.
    """
    if not randomization:
        return None
    if not isinstance(randomization, dict):
        raise ConfigError(
            f"{config_path}: randomization must be a mapping, "
            f"got {type(randomization).__name__}"
        )
    events = randomization.get("events")
    if not events:
        return None
    if not isinstance(events, list):
        raise ConfigError(
            f"{config_path}: randomization.events must be a list, " f"got {type(events).__name__}"
        )
    return EventsConfig(events=tuple(events))


def build_events(
    config: EventsConfig,
    *,
    backend: str,
    factory: Callable[[], Callable[..., object]] | None,
) -> object:
    """Build the backend's events object from the parsed event terms."""
    if factory is None:
        raise ConfigError(f"the '{backend}' backend does not implement randomization.events")
    events_factory = factory()
    return events_factory(config.events)
