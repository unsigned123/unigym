"""Build the built-in collect output component for one live run."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING

from unigym._typing import JsonValue
from unigym.components.output import (
    OBS_COLLECT_VALUE,
    RUNTIME_RECORD_PREFIX,
    CollectOutputComponent,
)

if TYPE_CHECKING:
    from unigym.adapters.base import Adapter
    from unigym.io.writer import ShardWriter
    from unigym.language.base import LanguageGenerator
    from unigym.logger import DataCollectLogger
    from unigym.runtime.actions import OrderedActionGroup
    from unigym.runtime.controllers import ResolvedControl

__all__ = ["build_collect_output"]


def build_collect_output(
    *,
    writer: ShardWriter,
    logger: DataCollectLogger,
    adapter: Adapter,
    controls: Sequence[ResolvedControl],
    articulation_facts: Mapping[str, Mapping[str, JsonValue]],
    language_gen: LanguageGenerator | None,
    lang_interval: int,
    num_envs: int,
    total_steps: int,
    device: str,
    policy_dt: float,
    out_dir: str,
    seed: int,
    command_dim: int,
    action_groups: Sequence[OrderedActionGroup] = (),
    record_values: Sequence[str] = (),
) -> CollectOutputComponent:
    """Construct the collect output component from resolved build facts."""
    return CollectOutputComponent(
        writer=writer,
        logger=logger,
        language_gen=language_gen,
        lang_interval=lang_interval,
        recorder=None,
        adapter=adapter,
        controls=controls,
        articulation_facts=articulation_facts,
        num_envs=num_envs,
        total_steps=total_steps,
        device=device,
        policy_dt=policy_dt,
        out_dir=out_dir,
        seed=seed,
        command_dim=command_dim,
        action_groups=action_groups,
        obs_frame_value=OBS_COLLECT_VALUE,
        record_values=record_values,
        record_source_prefix=RUNTIME_RECORD_PREFIX,
    )
