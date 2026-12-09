"""Output component: collect records written from the run's value store.

The collect output component runs in the ``after_step`` phase with
``priority = 0`` (lower than ``ObservationComponent`` so the observation values
it reads are fresh) and consumes only the run-scoped ``ValueStore`` plus the
build-owned output resources passed at construction.  It never sees an ``Env``,
adapter action plan or observation plan at runtime, and it never writes the
backend, resets, steps, terminates or decides a reset.

Runtime value contract (owned by the producing components, read-only here):

``action/raw``
    ``(N, D)`` raw policy action published by the action component.
``action/command``
    ``(N, C)`` effective command published by the action component, when the
    build has a command source.
``action/group/<articulation>/<group>``
    ``(N, D)`` authored action group value published by the action component.
``obs/<canonical observation key>``
    Selected observation values published by the observation component.  Only
    the keys named in ``obs_values`` (the recorded ``obs`` frame) and
    ``record_values`` (named record columns) are read.
``runtime/reset_due``
    One-tick event emitted by the runner before ``after_step``.  Its JSON
    payload is ``{"env_ids": [int, ...], "tick": int}``.
``runtime/termination_due``
    Optional one-tick event emitted by the termination component for the envs
    whose live termination fired and whose reset policy is enabled.
``runtime/obs_collect``
    Optional ``(N, D)`` dataset-facing observation frame produced by the
    adapter observation component.  When present it is the recorded ``obs``
    column; otherwise the selected ``obs_values`` are concatenated.
``runtime/reset_state`` (optional)
    JSON list of ``num_envs`` mappings with ``reset_valid`` (int or ``None``)
    and ``reset_reason`` (str or ``None``); when present these become the
    historical ``reset_index`` / ``reset_valid`` / ``reset_reason`` columns.
``runtime/alive`` (optional)
    ``(N,)`` boolean/float tensor used for the per-step ``alive`` metric.
``runtime/term_metrics`` (optional)
    JSON mapping of metric name to number merged into the per-step metrics.

Episode-local bookkeeping (``step_index`` / ``time_s`` / ``time_in_episode`` /
``episode_id``) is derived by the component itself: every ``after_step``
advances each env's episode clock and a ``runtime/reset_due`` finalizes the
ending episode, logs its duration and requests the video write before the
runner resets the backend.  The matching post-reset ``after_reset`` clears the
per-episode counters after the backend reset, so final data is observed before
the reset (the record-before-reset invariant).
"""

from __future__ import annotations

import json
import os
import time
from collections.abc import Mapping, Sequence
from types import MappingProxyType
from typing import TYPE_CHECKING, Protocol, runtime_checkable

import numpy as np
import torch

from unigym._typing import JsonValue
from unigym.components.base import RESET_DUE_VALUE, ComponentPhase, RunnerContext
from unigym.runtime.actions import OrderedActionGroup
from unigym.runtime.controllers import ControlKey, ResolvedControl
from unigym.values import ValueStore

if TYPE_CHECKING:
    from unigym.adapters.base import Adapter
    from unigym.io.writer import ShardWriter
    from unigym.language.base import LanguageGenerator
    from unigym.logger import DataCollectLogger

__all__ = [
    "ACTION_COMMAND_VALUE",
    "ACTION_GROUP_PREFIX",
    "ACTION_RAW_VALUE",
    "CollectOutputComponent",
    "FanOutOutputComponent",
    "OBSERVATION_PREFIX",
    "OBS_COLLECT_VALUE",
    "RUNTIME_RECORD_PREFIX",
    "OutputComponent",
    "RESET_DUE_VALUE",
    "RESET_STATE_VALUE",
    "read_due_ids",
    "RUNTIME_ALIVE_VALUE",
    "RUNTIME_TERM_METRICS_VALUE",
    "TERMINATION_DUE_VALUE",
]

#: Selected observation value prefix (``obs/<canonical key>``).
OBSERVATION_PREFIX = "obs/"
#: Observed record-column prefix (``runtime/record/<canonical key>``).
RUNTIME_RECORD_PREFIX = "runtime/record/"
#: Raw policy action value name.
ACTION_RAW_VALUE = "action/raw"
#: Effective command value name.
ACTION_COMMAND_VALUE = "action/command"
#: Authored action group value prefix (``action/group/<articulation>/<group>``).
ACTION_GROUP_PREFIX = "action/group/"
#: Optional per-env reset facts published by the runner.
RESET_STATE_VALUE = "runtime/reset_state"
#: Optional per-env alive mask for the step metric.
RUNTIME_ALIVE_VALUE = "runtime/alive"
#: Optional per-step term metric mapping.
RUNTIME_TERM_METRICS_VALUE = "runtime/term_metrics"
#: Optional adapter-owned dataset observation frame.
OBS_COLLECT_VALUE = "runtime/obs_collect"
#: Optional termination-owned due event for reset-on-termination rows.
TERMINATION_DUE_VALUE = "runtime/termination_due"

#: extra key -> standardized shard-column key (historical collect naming).
_KEY_MAP = {
    "base_pos_w": "base_pos",
    "base_lin_vel_b": "base_lin_vel",
    "base_ang_vel_b": "base_ang_vel",
}

#: The language/metric state leaves read from the canonical record mapping.
_LANGUAGE_STATE_LEAVES = ("base_lin_vel_b", "base_ang_vel_b", "base_pos_w")


def _record_key(key: str) -> str:
    """Apply :data:`_KEY_MAP` to a bare or namespaced record key."""
    mapped = _KEY_MAP.get(key)
    if mapped is not None:
        return mapped
    head, sep, leaf = key.rpartition("/")
    if sep and leaf in _KEY_MAP:
        return f"{head}/{_KEY_MAP[leaf]}"
    return key


def _control_table(
    controls: Mapping[ControlKey, ResolvedControl] | Sequence[ResolvedControl],
) -> dict[ControlKey, ResolvedControl]:
    """Index the build-time control rows by their ``(articulation, name)``."""
    rows = controls.values() if isinstance(controls, Mapping) else controls
    return {(row.articulation, row.name): row for row in rows}


def _policy_runtimes(
    controls: Mapping[ControlKey, ResolvedControl],
) -> list[ResolvedControl]:
    """Every body control row in declaration order."""
    return [control for control in controls.values() if control.role == "body"]


def _policy_runtime(controls: Mapping[ControlKey, ResolvedControl]) -> ResolvedControl:
    """The unique body control row (the language/metric articulation)."""
    runtimes = _policy_runtimes(controls)
    if len(runtimes) != 1:
        raise NotImplementedError(
            "this consumer needs exactly one body articulation, found " f"{len(runtimes)}"
        )
    return runtimes[0]


def _state_key(control: ResolvedControl, leaf: str) -> str:
    """The canonical record key for one per-articulation state leaf."""
    return f"articulation/{control.articulation}/{leaf}"


def _action_group_contract(groups: Sequence[OrderedActionGroup]) -> list[dict[str, JsonValue]]:
    """The spec-derived action contract written into ``meta.json``.

    One ``{key, column, articulation, group, joint_names, kind}`` row per
    effective group in declaration order.  A group name unique across
    articulations keys/columns by ``<group>``; a shared name is disambiguated as
    ``<articulation>/<group>``.  Duplicate ``(articulation, name)`` identities
    are ambiguous and fail loud.
    """
    counts: dict[str, int] = {}
    for group in groups:
        counts[group.name] = counts.get(group.name, 0) + 1
    seen: set[tuple[str, str]] = set()
    rows: list[dict[str, JsonValue]] = []
    for group in groups:
        identity = (group.articulation, group.name)
        if identity in seen:
            raise ValueError(f"action group {identity!r} is declared more than once")
        seen.add(identity)
        key = group.name if counts[group.name] == 1 else f"{group.articulation}/{group.name}"
        rows.append(
            {
                "key": key,
                "column": f"action_target/{key}",
                "articulation": group.articulation,
                "group": group.name,
                "joint_names": list(group.joints),
                "kind": group.target,
            }
        )
    return rows


def _require_positive_int(value: int, *, field: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{field} must be a positive int, got {value!r}")
    return value


def _require_non_negative_int(value: int, *, field: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{field} must be a non-negative int, got {value!r}")
    return value


def _require_finite_non_negative(value: float, *, field: str) -> float:
    number = float(value)
    if not np.isfinite(number) or number < 0.0:
        raise ValueError(f"{field} must be finite and >= 0, got {value!r}")
    return number


def _require_string_sequence(values: Sequence[str], *, field: str) -> tuple[str, ...]:
    if isinstance(values, (str, bytes)) or not isinstance(values, Sequence):
        raise TypeError(
            f"{field} must be a sequence of observation keys, got {type(values).__name__}"
        )
    result: list[str] = []
    for value in values:
        if not isinstance(value, str) or not value:
            raise ValueError(f"{field} entries must be non-empty strings, got {value!r}")
        result.append(value)
    return tuple(result)


@runtime_checkable
class OutputComponent(Protocol):
    """The structural shape every output component exposes."""

    name: str
    phase: ComponentPhase
    priority: int

    def on_tick(self, ctx: RunnerContext) -> None:
        """Consume one post-step tick from the value store."""
        ...

    def after_reset(self, ctx: RunnerContext) -> None:
        """Run after the runner's backend reset for ``ctx.env_ids``."""
        ...

    def on_close(self, ctx: RunnerContext) -> None:
        """Release output resources exactly once."""
        ...


@runtime_checkable
class FrameRecorder(Protocol):
    """The build-owned frame recorder surface the collect output uses."""

    @property
    def enabled(self) -> bool:
        """Whether the recorder is active for this run."""
        ...

    @property
    def record_interval(self) -> int:
        """Capture one frame every ``record_interval`` policy ticks."""
        ...

    @property
    def record_env(self) -> int:
        """The single env id whose episode is recorded."""
        ...

    def capture_frame(self) -> np.ndarray | None:
        """Return the current frame, or ``None`` when unavailable."""
        ...

    def write_video(self, frames: Sequence[np.ndarray], path: str, *, fps: int) -> None:
        """Write the buffered frames to ``path``."""
        ...


@runtime_checkable
class _RecoverySource(Protocol):
    """Optional adapter capability: per-env recovery switch state."""

    @property
    def in_recovery(self) -> torch.Tensor:
        """``(N,)`` tensor of per-env recovery switch state."""
        ...


@runtime_checkable
class _RunReportSource(Protocol):
    """Optional adapter capability: run/recovery report facts for the summary."""

    @property
    def recovery_stats(self) -> Mapping[str, JsonValue] | None:
        """Recovery statistics contributed to the summary."""
        ...

    @property
    def run_report(self) -> Mapping[str, JsonValue] | None:
        """Adapter run report contributed to the summary."""
        ...


@runtime_checkable
class _StepAuditSource(Protocol):
    """Optional adapter capability: audit one just-assembled record."""

    def on_recorded_step(self, t: int, record: dict[str, JsonValue | torch.Tensor]) -> None:
        """Inspect the record for determinism/stream audits."""
        ...


def _store_tensor(
    store: ValueStore,
    name: str,
    *,
    num_envs: int,
    required: bool,
) -> torch.Tensor | None:
    """Read one tensor value, failing on a non-tensor payload."""
    payload = store.get(name)
    if payload is None:
        if required:
            raise ValueError(f"required value {name!r} is absent from the value store")
        return None
    if not isinstance(payload, torch.Tensor):
        raise TypeError(
            f"value {name!r} must carry a torch.Tensor payload, got {type(payload).__name__}"
        )
    if payload.ndim < 1 or int(payload.shape[0]) != num_envs:
        raise ValueError(
            f"value {name!r} must have leading dimension num_envs={num_envs}, "
            f"got shape {tuple(payload.shape)}"
        )
    return payload


def _store_json_mapping(store: ValueStore, name: str) -> Mapping[str, JsonValue] | None:
    """Read one optional JSON object value."""
    payload = store.get(name)
    if payload is None:
        return None
    if isinstance(payload, torch.Tensor) or not isinstance(payload, Mapping):
        raise TypeError(
            f"value {name!r} must carry a JSON object payload, got {type(payload).__name__}"
        )
    return payload


def _due_event(store: ValueStore, name: str, *, num_envs: int) -> tuple[int, ...]:
    """Read and validate one due-event selection by value name."""
    envelope = store.latest(name)
    if envelope is None:
        return ()
    if envelope.metadata.kind != "event":
        raise ValueError(f"value {name!r} must be an event, got {envelope.metadata.kind!r}")
    payload = envelope.payload
    if not isinstance(payload, Mapping):
        raise TypeError(f"value {name!r} must carry a JSON object, got {type(payload).__name__}")
    raw_ids = payload.get("env_ids")
    if not isinstance(raw_ids, (list, tuple)):
        raise TypeError(f"value {name!r}.env_ids must be a list, got {type(raw_ids).__name__}")
    due: list[int] = []
    seen: set[int] = set()
    for env_id in raw_ids:
        if isinstance(env_id, bool) or not isinstance(env_id, int):
            raise TypeError(f"value {name!r}.env_ids contains a non-int {env_id!r}")
        if env_id < 0 or env_id >= num_envs:
            raise ValueError(f"value {name!r} env id {env_id} is outside [0, num_envs={num_envs})")
        if env_id in seen:
            raise ValueError(f"value {name!r}.env_ids must be duplicate-free, got {raw_ids!r}")
        seen.add(env_id)
        due.append(env_id)
    return tuple(sorted(due))


def read_due_ids(store: ValueStore, *, num_envs: int) -> tuple[int, ...]:
    """Read and validate the merged reset-due selection for this tick."""
    due = set(_due_event(store, RESET_DUE_VALUE, num_envs=num_envs))
    due.update(_due_event(store, TERMINATION_DUE_VALUE, num_envs=num_envs))
    return tuple(sorted(due))


def _reset_state(
    store: ValueStore,
    *,
    num_envs: int,
) -> list[dict[str, JsonValue]] | None:
    """Read and validate the optional per-env reset facts."""
    payload = store.get(RESET_STATE_VALUE)
    if payload is None:
        return None
    if (
        isinstance(payload, torch.Tensor)
        or not isinstance(payload, Sequence)
        or isinstance(payload, (str, bytes))
    ):
        raise TypeError(
            f"value {RESET_STATE_VALUE!r} must carry a JSON list, got {type(payload).__name__}"
        )
    if len(payload) != num_envs:
        raise ValueError(
            f"value {RESET_STATE_VALUE!r} must have {num_envs} rows, got {len(payload)}"
        )
    rows: list[dict[str, JsonValue]] = []
    for index, item in enumerate(payload):
        if not isinstance(item, Mapping):
            raise TypeError(f"value {RESET_STATE_VALUE!r}[{index}] must be a JSON object")
        rows.append(dict(item))
    return rows


class CollectOutputComponent:
    """The built-in collect output component for one ``after_step`` phase.

    Build-owned resources (writer, logger, recorder, language generator) are
    passed at construction; per-tick data comes only from the value store.  The
    component owns no live env and never writes physics.
    """

    name: str = "output:collect"
    phase: ComponentPhase = "after_step"
    priority: int = 0
    requires: tuple[str, ...] = ()

    def __init__(
        self,
        *,
        writer: ShardWriter,
        logger: DataCollectLogger,
        language_gen: LanguageGenerator | None,
        lang_interval: int,
        recorder: FrameRecorder | None,
        adapter: Adapter | None,
        controls: Mapping[ControlKey, ResolvedControl] | Sequence[ResolvedControl],
        articulation_facts: Mapping[str, Mapping[str, JsonValue]],
        num_envs: int,
        total_steps: int,
        device: str | torch.device,
        policy_dt: float,
        out_dir: str,
        seed: int,
        command_dim: int,
        action_groups: Sequence[OrderedActionGroup] = (),
        obs_values: Sequence[str] = (),
        record_values: Sequence[str] = (),
        obs_frame_value: str | None = None,
        record_source_prefix: str = OBSERVATION_PREFIX,
    ) -> None:
        self._writer = writer
        self._logger = logger
        self._language_gen = language_gen
        self._lang_interval = _require_positive_int(lang_interval, field="output lang_interval")
        self._recorder = recorder
        self._adapter = adapter
        if language_gen is not None and adapter is None:
            raise ValueError("CollectOutputComponent language_gen requires an adapter")
        self._controls = MappingProxyType(_control_table(controls))
        self._articulation_facts: Mapping[str, Mapping[str, JsonValue]] = MappingProxyType(
            {name: MappingProxyType(dict(facts)) for name, facts in articulation_facts.items()}
        )
        self._num_envs = _require_positive_int(num_envs, field="output num_envs")
        self._total_steps = int(total_steps)
        if self._total_steps < 0:
            raise ValueError(f"output total_steps must be >= 0, got {total_steps!r}")
        self._device = torch.device(device)
        self._policy_dt = _require_finite_non_negative(policy_dt, field="output policy_dt")
        self._out_dir = out_dir
        self._seed = seed
        self._command_dim = _require_non_negative_int(command_dim, field="output command_dim")
        self._obs_values = _require_string_sequence(obs_values, field="output obs_values")
        self._record_values = _require_string_sequence(record_values, field="output record_values")
        if not isinstance(record_source_prefix, str) or not record_source_prefix:
            raise ValueError(
                "output record_source_prefix must be a non-empty str, "
                f"got {record_source_prefix!r}"
            )
        self._record_source_prefix = record_source_prefix
        if obs_frame_value is not None and (
            not isinstance(obs_frame_value, str) or not obs_frame_value
        ):
            raise ValueError(
                "output obs_frame_value must be a non-empty str or None, "
                f"got {obs_frame_value!r}"
            )
        self._obs_frame_value = obs_frame_value
        if obs_frame_value is not None and self._obs_values:
            raise ValueError(
                "output obs_frame_value and obs_values are mutually exclusive; "
                "the dataset observation column has one source"
            )
        if action_groups:
            self._action_groups: list[dict[str, JsonValue]] | None = _action_group_contract(
                tuple(action_groups)
            )
            self._writer.meta["action_groups"] = self._action_groups
        else:
            self._action_groups = None
        self._validate_language_sources()

        self._episode_step = torch.zeros(self._num_envs, dtype=torch.int64, device=self._device)
        self._episode_id = torch.zeros(self._num_envs, dtype=torch.int64, device=self._device)
        self._rec_frames: list[np.ndarray] = []
        self._rec_ep_id = 0
        self._n_episodes = self._num_envs
        self._last_language: list[str] = [""] * self._num_envs
        self._last_record: dict[str, JsonValue | torch.Tensor] | None = None
        self._summary: dict[str, JsonValue] | None = None
        self._closed = False
        self._t0 = time.time()

    # ------------------------------------------------------------------ #
    # construction helpers
    # ------------------------------------------------------------------ #
    def _validate_language_sources(self) -> None:
        """Require the record state leaves language/metrics depend on."""
        if self._language_gen is not None:
            control = _policy_runtime(self._controls)
            for leaf in _LANGUAGE_STATE_LEAVES:
                key = _state_key(control, leaf)
                if key not in self._record_values:
                    raise ValueError(
                        "CollectOutputComponent language requires record_values to include "
                        f"{key!r}"
                    )
        for control in _policy_runtimes(self._controls):
            for leaf in ("base_lin_vel_b", "base_pos_w"):
                key = _state_key(control, leaf)
                if key not in self._record_values:
                    raise ValueError(
                        "CollectOutputComponent metrics require record_values to include "
                        f"{key!r}"
                    )

    @property
    def summary(self) -> dict[str, JsonValue] | None:
        """The summary written by :meth:`on_close`, or ``None`` before close."""
        return self._summary

    @property
    def last_record(self) -> Mapping[str, JsonValue | torch.Tensor] | None:
        """The most recently appended record, or ``None`` before the first tick.

        The mapping is the borrowed just-appended record; an output consumer
        must not mutate or retain it past the current tick.
        """
        return self._last_record

    # ------------------------------------------------------------------ #
    # after_step
    # ------------------------------------------------------------------ #
    def on_tick(self, ctx: RunnerContext) -> None:
        """Assemble and append one record, then finalize any due episode."""
        self._require_backend(ctx)
        all_ids = tuple(range(self._num_envs))
        if ctx.env_ids != all_ids:
            raise ValueError(
                "CollectOutputComponent after_step requires all env ids: "
                f"expected {all_ids}, got {ctx.env_ids}"
            )
        self._episode_step += 1
        record = self._canonical_record(ctx)
        rec: dict[str, JsonValue | torch.Tensor] = {
            _record_key(key): value for key, value in record.items()
        }
        if self._obs_frame_value is not None:
            obs = _store_tensor(
                ctx.value_store,
                self._obs_frame_value,
                num_envs=self._num_envs,
                required=True,
            )
            assert obs is not None  # required=True
            rec["obs"] = obs
        elif self._obs_values:
            rec["obs"] = self._concat_obs(ctx)
        raw = _store_tensor(
            ctx.value_store,
            ACTION_RAW_VALUE,
            num_envs=self._num_envs,
            required=False,
        )
        rec["action_raw"] = raw
        rec["step_index"] = self._episode_step.clone()
        rec["time_s"] = self._time_in_episode()
        rec["time_in_episode"] = self._time_in_episode()
        rec["episode_id"] = self._episode_id.clone()
        reset_state = _reset_state(ctx.value_store, num_envs=self._num_envs)
        if reset_state is not None:
            rec["reset_index"] = torch.zeros(self._num_envs, dtype=torch.int64, device=self._device)
            valid_values: list[int] = []
            for row in reset_state:
                reset_valid = row.get("reset_valid")
                if reset_valid is None:
                    valid_values.append(-1)
                elif isinstance(reset_valid, bool) or not isinstance(reset_valid, int):
                    raise TypeError(
                        f"value {RESET_STATE_VALUE!r}.reset_valid must be an int or None, "
                        f"got {type(reset_valid).__name__}"
                    )
                else:
                    valid_values.append(reset_valid)
            rec["reset_valid"] = torch.tensor(valid_values, dtype=torch.int8, device=self._device)
            rec["reset_reason"] = [str(row.get("reset_reason") or "") for row in reset_state]
        self._record_action_groups(ctx, rec)
        in_recovery = self._recovery_state()
        if in_recovery is not None:
            rec["in_recovery"] = in_recovery
        command = _store_tensor(
            ctx.value_store,
            ACTION_COMMAND_VALUE,
            num_envs=self._num_envs,
            required=False,
        )
        if command is not None:
            rec["command"] = command
        self._record_language(ctx, record, command, rec)
        if isinstance(self._adapter, _StepAuditSource):
            self._adapter.on_recorded_step(int(ctx.tick), rec)
        self._writer.append(rec)
        self._last_record = rec
        self._capture_frame(ctx)
        self._finalize_due(ctx)
        self._log_step(ctx, record, in_recovery)

    def _canonical_record(self, ctx: RunnerContext) -> dict[str, torch.Tensor]:
        """Read the named record columns from ``obs/<key>`` values."""
        record: dict[str, torch.Tensor] = {}
        for key in self._record_values:
            value = _store_tensor(
                ctx.value_store,
                f"{self._record_source_prefix}{key}",
                num_envs=self._num_envs,
                required=True,
            )
            assert value is not None  # required=True
            record[key] = value
        return record

    def _concat_obs(self, ctx: RunnerContext) -> torch.Tensor:
        """Concatenate the configured ``obs/<key>`` values into the ``obs`` column."""
        parts: list[torch.Tensor] = []
        for key in self._obs_values:
            value = _store_tensor(
                ctx.value_store,
                f"{OBSERVATION_PREFIX}{key}",
                num_envs=self._num_envs,
                required=True,
            )
            assert value is not None  # required=True
            parts.append(value)
        return torch.cat(parts, dim=-1)

    def _record_action_groups(
        self,
        ctx: RunnerContext,
        rec: dict[str, JsonValue | torch.Tensor],
    ) -> None:
        """Write one authored column per configured action group."""
        if self._action_groups is None:
            return
        values: dict[tuple[str, str], torch.Tensor] = {}
        for entry in self._action_groups:
            articulation = entry["articulation"]
            group = entry["group"]
            assert isinstance(articulation, str) and isinstance(group, str)
            name = f"{ACTION_GROUP_PREFIX}{articulation}/{group}"
            value = _store_tensor(
                ctx.value_store,
                name,
                num_envs=self._num_envs,
                required=True,
            )
            assert value is not None  # required=True
            values[(articulation, group)] = value
        for entry in self._action_groups:
            column = entry["column"]
            articulation = entry["articulation"]
            group = entry["group"]
            assert isinstance(column, str)
            assert isinstance(articulation, str) and isinstance(group, str)
            rec[column] = values[(articulation, group)]

    def _recovery_state(self) -> torch.Tensor | None:
        """Optional adapter recovery switch state recorded per step."""
        if isinstance(self._adapter, _RecoverySource):
            return self._adapter.in_recovery.detach().clone()
        return None

    def _record_language(
        self,
        ctx: RunnerContext,
        record: Mapping[str, torch.Tensor],
        command: torch.Tensor | None,
        rec: dict[str, JsonValue | torch.Tensor],
    ) -> None:
        """Generate and cache the per-env language string for the record."""
        language_gen = self._language_gen
        adapter = self._adapter
        if language_gen is None or adapter is None:
            return
        t = int(ctx.tick)
        if t % self._lang_interval == 0 or t == self._total_steps - 1:
            control = _policy_runtime(self._controls)
            lin = record[_state_key(control, "base_lin_vel_b")]
            ang = record[_state_key(control, "base_ang_vel_b")]
            pos = record[_state_key(control, "base_pos_w")]
            extra = {
                "vx": lin[:, 0],
                "vy": lin[:, 1],
                "wz": ang[:, 2],
                "base_z": pos[:, 2],
            }
            lang_command = (
                command
                if command is not None
                else torch.zeros(self._num_envs, self._command_dim, device=self._device)
            )
            states = adapter.build_language_states(extra, lang_command)
            self._last_language = language_gen.describe(states, lang_command)
        rec["language"] = list(self._last_language)

    def _time_in_episode(self) -> torch.Tensor:
        """The per-env episode-local time (seconds) for the current tick."""
        return self._episode_step.to(torch.float32) * float(self._policy_dt)

    def _capture_frame(self, ctx: RunnerContext) -> None:
        """Capture one recorder frame when the recorder asks for this tick."""
        recorder = self._recorder
        if recorder is None or not recorder.enabled:
            return
        if int(ctx.tick) % int(recorder.record_interval) != 0:
            return
        frame = recorder.capture_frame()
        if frame is not None:
            self._rec_frames.append(frame)

    def _finalize_due(self, ctx: RunnerContext) -> None:
        """Log ending episodes and request the video write before the reset."""
        due = read_due_ids(ctx.value_store, num_envs=self._num_envs)
        if not due:
            return
        duration = self._time_in_episode()
        for env_id in due:
            self._logger.log_episode({"duration_s": float(duration[env_id])})
        recorder = self._recorder
        if recorder is not None and recorder.enabled and recorder.record_env in due:
            self._write_recorder_video(recorder)
            self._rec_ep_id += 1
        self._n_episodes += len(due)

    def _write_recorder_video(self, recorder: FrameRecorder) -> None:
        """Write the buffered frames for the recorded env episode."""
        if not self._rec_frames:
            return
        path = os.path.join(
            self._out_dir,
            f"video_env{recorder.record_env}_ep{self._rec_ep_id}.mp4",
        )
        recorder.write_video(
            self._rec_frames,
            path,
            fps=int(round(1.0 / self._policy_dt)) if self._policy_dt > 0 else 1,
        )
        print(f"[collect] wrote {path} ({len(self._rec_frames)} frames)", flush=True)
        self._rec_frames = []

    def _log_step(
        self,
        ctx: RunnerContext,
        record: Mapping[str, torch.Tensor],
        in_recovery: torch.Tensor | None,
    ) -> None:
        """Feed the per-step metrics to the logger (the ``on_step_end`` role)."""
        step_metrics: dict[str, float] = {"shards": float(self._writer.shard_count)}
        alive = _store_tensor(
            ctx.value_store,
            RUNTIME_ALIVE_VALUE,
            num_envs=self._num_envs,
            required=False,
        )
        if alive is not None:
            step_metrics["alive"] = float(alive.to(torch.float32).mean())
        term_metrics = _store_json_mapping(ctx.value_store, RUNTIME_TERM_METRICS_VALUE)
        if term_metrics is not None:
            for key, value in term_metrics.items():
                if not isinstance(value, (int, float)) or isinstance(value, bool):
                    raise TypeError(
                        f"value {RUNTIME_TERM_METRICS_VALUE!r}[{key!r}] must be a number, "
                        f"got {type(value).__name__}"
                    )
                step_metrics[key] = float(value)
        runtimes = _policy_runtimes(self._controls)
        for control in runtimes:
            suffix = "" if len(runtimes) == 1 else f"/{control.name}"
            lin = record.get(_state_key(control, "base_lin_vel_b"))
            if lin is not None:
                step_metrics[f"vx{suffix}"] = float(lin[:, 0].to(torch.float32).mean())
            pos = record.get(_state_key(control, "base_pos_w"))
            if pos is not None:
                step_metrics[f"base_z{suffix}"] = float(pos[:, 2].to(torch.float32).mean())
        if in_recovery is not None:
            step_metrics["in_recovery"] = float(in_recovery.to(torch.float32).mean())
        self._logger.log_step(int(ctx.tick), step_metrics)

    # ------------------------------------------------------------------ #
    # reset / close
    # ------------------------------------------------------------------ #
    def on_terminate(self, ctx: RunnerContext) -> None:
        """Finalize an explicit terminate boundary for the named envs."""
        self._require_backend(ctx)
        ids = tuple(ctx.env_ids)
        if not ids:
            return
        duration = self._time_in_episode()
        for env_id in ids:
            self._logger.log_episode({"duration_s": float(duration[env_id])})
        recorder = self._recorder
        if recorder is not None and recorder.enabled and recorder.record_env in ids:
            self._write_recorder_video(recorder)
            self._rec_ep_id += 1
        self._n_episodes += len(ids)

    def after_reset(self, ctx: RunnerContext) -> None:
        """Clear per-episode clocks after the runner's backend reset."""
        self._require_backend(ctx)
        for env_id in ctx.env_ids:
            self._episode_step[env_id] = 0
            self._episode_id[env_id] += 1

    def on_close(self, ctx: RunnerContext) -> None:
        """Finalize the writer, write the summary and flush the recorder once."""
        del ctx
        if self._closed:
            return
        self._closed = True
        recorder = self._recorder
        if recorder is not None and recorder.enabled and self._rec_frames:
            self._write_recorder_video(recorder)
        self._writer.finalize()
        wall = time.time() - self._t0
        total_records = self._writer.total_steps * self._num_envs
        summary_extra: dict[str, JsonValue] = {
            "wall_time_s": wall,
            "num_episodes": self._n_episodes,
            "seed": self._seed,
            "policy_dt": self._policy_dt,
            "articulations": {
                name: dict(facts) for name, facts in self._articulation_facts.items()
            },
            "command_dim": self._command_dim,
            "language_generator": (
                type(self._language_gen).__name__ if self._language_gen is not None else None
            ),
            "language_interval_steps": self._lang_interval,
            "camera_enabled": bool(recorder is not None and recorder.enabled),
        }
        if isinstance(self._adapter, _RunReportSource):
            recovery_stats = self._adapter.recovery_stats
            if recovery_stats is not None:
                summary_extra["recovery_stats"] = dict(recovery_stats)
            run_report = self._adapter.run_report
            if run_report is not None:
                summary_extra["adapter_report"] = dict(run_report)
        summary = self._logger.write_summary(
            total_records=total_records,
            shards=self._writer.shard_count,
            extra=summary_extra,
        )
        print(
            "[collect] summary:\n" + json.dumps(summary, indent=2, ensure_ascii=False),
            flush=True,
        )
        self._summary = summary

    # ------------------------------------------------------------------ #
    # internal
    # ------------------------------------------------------------------ #
    def _require_backend(self, ctx: RunnerContext) -> None:
        num_envs = ctx.backend.settings.num_envs
        if num_envs != self._num_envs:
            raise ValueError(
                "CollectOutputComponent num_envs does not match the backend: "
                f"{self._num_envs} != {num_envs}"
            )


class FanOutOutputComponent:
    """Compose output components behind one component, in construction order.

    Children keep their own names; the composite's ``on_tick`` calls each
    child's ``on_tick`` synchronously, and ``after_reset``/``on_close`` forward to
    every child.  ``on_close`` attempts every child even after one raises and
    re-raises the first error, so one failing child cannot leak another child's
    resources.
    """

    requires: tuple[str, ...] = ()

    def __init__(
        self,
        children: Sequence[OutputComponent],
        *,
        name: str = "output:fanout",
        phase: ComponentPhase = "after_step",
        priority: int = 0,
    ) -> None:
        if not isinstance(name, str) or not name:
            raise ValueError(f"FanOutOutputComponent name must be a non-empty str, got {name!r}")
        if phase not in ("before_step", "after_step"):
            raise ValueError(
                f"FanOutOutputComponent phase must be before_step/after_step, got {phase!r}"
            )
        if isinstance(priority, bool) or not isinstance(priority, int):
            raise TypeError(f"FanOutOutputComponent priority must be an int, got {priority!r}")
        if isinstance(children, (str, bytes)) or not isinstance(children, Sequence) or not children:
            raise ValueError(
                "FanOutOutputComponent requires a non-empty sequence of output components"
            )
        seen: set[str] = set()
        validated: list[OutputComponent] = []
        for child in children:
            if not isinstance(child, OutputComponent):
                raise TypeError(
                    "FanOutOutputComponent children must expose name/phase/priority and the "
                    f"on_tick/after_reset/on_close hooks, got {type(child).__name__}"
                )
            if child.name in seen:
                raise ValueError(f"FanOutOutputComponent duplicate child name {child.name!r}")
            if child.phase != phase:
                raise ValueError(
                    f"FanOutOutputComponent child {child.name!r} phase {child.phase!r} "
                    f"does not match the composite phase {phase!r}"
                )
            seen.add(child.name)
            validated.append(child)
        self.name = name
        self.phase: ComponentPhase = phase
        self.priority = priority
        self._children = tuple(validated)

    @property
    def children(self) -> tuple[OutputComponent, ...]:
        """The composed output components in construction order."""
        return self._children

    def on_tick(self, ctx: RunnerContext) -> None:
        """Run every child's post-step hook in construction order."""
        for child in self._children:
            child.on_tick(ctx)

    def after_reset(self, ctx: RunnerContext) -> None:
        """Forward the post-reset hook to every child."""
        for child in self._children:
            child.after_reset(ctx)

    def on_close(self, ctx: RunnerContext) -> None:
        """Close every child, re-raising the first error after all were tried."""
        first_error: BaseException | None = None
        for child in self._children:
            try:
                child.on_close(ctx)
            except BaseException as exc:  # noqa: BLE001 - attempt every child
                if first_error is None:
                    first_error = exc
        if first_error is not None:
            raise first_error
