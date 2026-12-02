"""Language generator registry (torch-only, unit-testable)."""

from __future__ import annotations

from collections.abc import Callable, Mapping

from unigym._typing import JsonValue

from .base import LanguageGenerator
from .template import TemplateGenerator

LANGUAGE_REGISTRY: dict[str, Callable[..., LanguageGenerator]] = {
    "template": TemplateGenerator,
}


def build_generator(
    section: Mapping[str, JsonValue] | None,
) -> LanguageGenerator | None:
    """Build a language generator from the yaml ``language`` section.

    Returns ``None`` when the section is absent or has no ``generator`` key,
    so callers can skip language generation entirely.
    """
    if section is None:
        return None
    name = section.get("generator")
    if name is None:
        return None
    if not isinstance(name, str) or name not in LANGUAGE_REGISTRY:
        raise ValueError(
            f"unknown language generator {name!r}; available: {sorted(LANGUAGE_REGISTRY)}"
        )
    raw_params = section.get("params", {})
    if not isinstance(raw_params, Mapping):
        raise ValueError("language.params must be a mapping")
    params = {str(key): value for key, value in raw_params.items()}
    return LANGUAGE_REGISTRY[name](**params)


__all__ = [
    "LanguageGenerator",
    "TemplateGenerator",
    "build_generator",
    "LANGUAGE_REGISTRY",
]
