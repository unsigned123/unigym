"""``director:`` section parsing and its backend spec-side projection."""

from __future__ import annotations

from dataclasses import dataclass

from unigym._typing import JsonValue

from .gripper import normalize_gripper_cfg

__all__ = ["DirectorConfig", "parse_director_config"]


@dataclass(frozen=True)
class DirectorConfig:
    """The parsed director request (gripper declaration stays raw JSON)."""

    gripper: JsonValue = None

    def to_env_cfg(self) -> dict[str, JsonValue]:
        """The backend spec-side face: ``{enabled: True, gripper?: <raw>}``."""
        out: dict[str, JsonValue] = {"enabled": True}
        if self.gripper:
            out["gripper"] = self.gripper
        return out


def parse_director_config(
    section: JsonValue,
    *,
    direct: bool,
    config_path: str,
) -> DirectorConfig | None:
    """Parse ``director:`` when ``--direct`` opts in.

    Without ``--direct`` the section is ignored (the current behavior); the
    parser returns ``None``.  With it, the section must be a mapping and its
    ``gripper`` declaration is validated by :func:`normalize_gripper_cfg`.
    """
    if not direct:
        return None
    if section is None:
        return DirectorConfig()
    if not isinstance(section, dict):
        raise ValueError(f"{config_path}: director must be a mapping, got {type(section).__name__}")
    unknown = sorted(key for key in section if key != "gripper")
    if unknown:
        raise ValueError(
            f"{config_path}: director.{unknown[0]} is not supported (allowed: gripper)"
        )
    gripper = section.get("gripper")
    normalize_gripper_cfg(gripper)
    return DirectorConfig(gripper=gripper)
