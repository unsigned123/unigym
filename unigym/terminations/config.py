"""Core termination-group construction owned by the terminations domain."""

from __future__ import annotations

from unigym._typing import JsonValue

from . import TerminationGroup, build_termination_group

__all__ = ["build_core_termination_group"]


def build_core_termination_group(
    terminations: JsonValue,
    *,
    mode: str,
    config_path: str,
) -> TerminationGroup:
    """Build the core termination group for the run's termination mode.

    ``core`` (the default) constructs the group from the config
    ``terminations:`` section.  ``external`` returns an empty group that never
    fires: the task layer owns termination, so core must not mask any row.
    """
    if mode == "external":
        return TerminationGroup()
    section = terminations if isinstance(terminations, list) else None
    return build_termination_group(section)
