"""Restricted dotted-integer version ranges for external components.

External packs and component specs may declare a ``requires.unigym`` range.
A general PEP 440 solver is deliberately out of scope: this module owns one
small, dependency-free grammar so a version check never pulls in ``packaging``
or silently accepts an unsupported operator::

    range      := clause ("," clause)*
    clause     := (">=" | ">" | "<=" | "<" | "==") dotted-int
    dotted-int := [0-9]+ ("." [0-9]+)*

Dotted integers compare numerically segment by segment; a missing segment is
zero.  Malformed input is an explicit :class:`VersionRangeError`, never a
silent pass.  The module is standard-library only so pack activation can check
a manifest range before it imports pack Python.
"""

from __future__ import annotations

import importlib.metadata
import re
from collections.abc import Sequence
from dataclasses import dataclass

__all__ = [
    "VersionClause",
    "VersionRangeError",
    "check_range",
    "compare_versions",
    "parse_range",
    "running_version",
    "satisfies",
]

_CLAUSE_RE = re.compile(r"^(>=|<=|==|>|<)([0-9]+(?:\.[0-9]+)*)$")
_DOTTED_RE = re.compile(r"^[0-9]+(?:\.[0-9]+)*$")
_OPERATORS = (">=", ">", "<=", "<", "==")


class VersionRangeError(ValueError):
    """A version range, version or comparison is invalid or unsatisfied."""


@dataclass(frozen=True, slots=True)
class VersionClause:
    """One parsed comparison clause with its exact source spelling."""

    operator: str
    version: tuple[int, ...]
    text: str


def _parse_dotted(text: object, *, where: str) -> tuple[int, ...]:
    """Parse one dotted-integer version or fail with a teaching error."""
    if not isinstance(text, str) or _DOTTED_RE.fullmatch(text) is None:
        raise VersionRangeError(f"{where} {text!r} must be a dotted integer, e.g. 1.2.0")
    return tuple(int(part) for part in text.split("."))


def parse_range(text: object) -> tuple[VersionClause, ...]:
    """Parse one restricted range string into ordered clauses.

    Raises:
        VersionRangeError: The range is empty, non-string, has an empty
            clause, an unsupported operator or a malformed version.
    """
    if not isinstance(text, str) or not text.strip():
        raise VersionRangeError(f"version range must be a non-empty string, got {text!r}")
    clauses: list[VersionClause] = []
    for raw in text.split(","):
        piece = raw.strip()
        if not piece:
            raise VersionRangeError(f"version range {text!r} contains an empty clause")
        match = _CLAUSE_RE.fullmatch(piece)
        if match is None:
            raise VersionRangeError(
                f"version clause {piece!r} must be one of "
                f"{list(_OPERATORS)} followed by a dotted integer"
            )
        operator, version = match.groups()
        clauses.append(
            VersionClause(
                operator=operator,
                version=_parse_dotted(version, where=f"version clause {piece!r}"),
                text=piece,
            )
        )
    return tuple(clauses)


def _pad(left: tuple[int, ...], right: tuple[int, ...]) -> tuple[tuple[int, ...], tuple[int, ...]]:
    width = max(len(left), len(right))
    return left + (0,) * (width - len(left)), right + (0,) * (width - len(right))


def compare_versions(left: str, right: str) -> int:
    """Compare two dotted-integer versions, returning -1, 0 or 1."""
    a = _parse_dotted(left, where="version")
    b = _parse_dotted(right, where="version")
    padded_a, padded_b = _pad(a, b)
    return (padded_a > padded_b) - (padded_a < padded_b)


def _compare_parts(left: tuple[int, ...], right: tuple[int, ...]) -> int:
    padded_left, padded_right = _pad(left, right)
    return (padded_left > padded_right) - (padded_left < padded_right)


def _clause_holds(actual: tuple[int, ...], clause: VersionClause) -> bool:
    comparison = _compare_parts(actual, clause.version)
    if clause.operator == ">=":
        return comparison >= 0
    if clause.operator == ">":
        return comparison > 0
    if clause.operator == "<=":
        return comparison <= 0
    if clause.operator == "<":
        return comparison < 0
    return comparison == 0


def satisfies(
    version: str,
    clauses: Sequence[VersionClause],
) -> tuple[bool, VersionClause | None]:
    """Return whether *version* satisfies every clause and the first failure."""
    actual = _parse_dotted(version, where="actual version")
    for clause in clauses:
        if not _clause_holds(actual, clause):
            return False, clause
    return True, None


def running_version() -> str:
    """Return the installed ``unigym`` package version.

    Raises:
        VersionRangeError: The package metadata is unavailable.
    """
    try:
        return importlib.metadata.version("unigym")
    except importlib.metadata.PackageNotFoundError as err:
        raise VersionRangeError(
            "cannot determine the running unigym version from package metadata"
        ) from err


def check_range(
    text: object,
    *,
    what: str,
    version: str | None = None,
) -> None:
    """Fail unless *version* (default: the running package) satisfies *text*.

    Args:
        text: The restricted range string.
        what: A label naming the declaring pack or component.
        version: Explicit actual version, or ``None`` to read package metadata.

    Raises:
        VersionRangeError: The range or version is malformed, or the version
            does not satisfy a clause.  The message names the requirement,
            actual version and failing clause.
    """
    clauses = parse_range(text)
    actual = running_version() if version is None else version
    ok, failing = satisfies(actual, clauses)
    if ok:
        return
    assert failing is not None
    raise VersionRangeError(
        f"{what} requires unigym {text!r}, but the actual version is "
        f"{actual!r}; failing clause: {failing.text!r}"
    )
