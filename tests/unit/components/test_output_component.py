"""The collect output component reproduces CollectSink from value-store inputs."""

from __future__ import annotations

import os
from collections.abc import Sequence

import numpy as np
import pytest
import torch

from unigym.components.base import RunnerContext
from unigym.components.output import (
    ACTION_COMMAND_VALUE,
    ACTION_GROUP_PREFIX,
    ACTION_RAW_VALUE,
    RESET_DUE_VALUE,
    RESET_STATE_VALUE,
    RUNTIME_ALIVE_VALUE,
    RUNTIME_TERM_METRICS_VALUE,
    CollectOutputComponent,
    FanOutOutputComponent,
)
from unigym.adapters.base import Adapter, AdapterEnv
from unigym.observation import ObsSnapshot
from unigym.io.writer import ShardWriter
from unigym.language.base import LanguageGenerator
from unigym.logger import DataCollectLogger
from unigym.runtime.actions import ActionGroupValue, NamedAction, OrderedActionGroup
from unigym.runtime.controllers import ResolvedControl
from unigym.values import ValueStore

from tests._support.fakes.backend_contract import ARTICULATION_NAME, JOINT_NAMES, FakeSceneBackend

OBS_JOINT = f"articulation/{ARTICULATION_NAME}/joint_pos"
OBS_POS = f"articulation/{ARTICULATION_NAME}/base_pos_w"
OBS_LIN = f"articulation/{ARTICULATION_NAME}/base_lin_vel_b"
OBS_ANG = f"articulation/{ARTICULATION_NAME}/base_ang_vel_b"


def _control(*, role: str = "body") -> ResolvedControl:
    return ResolvedControl(
        name="body",
        articulation=ARTICULATION_NAME,
        adapter="manual",
        joint_set=None,
        source="manual",
        joint_names=JOINT_NAMES,
        drive="torque",
        target="torque",
        q0=(0.0, 0.0),
        role=role,
    )


def _group() -> OrderedActionGroup:
    return OrderedActionGroup(
        name="body",
        articulation=ARTICULATION_NAME,
        joints=JOINT_NAMES,
        target="torque",
        role="body",
    )


def _component(
    tmp_path,
    *,
    num_envs: int = 2,
    total_steps: int = 4,
    controls=(),
    obs_values=(OBS_JOINT,),
    record_values=(OBS_POS, OBS_LIN, OBS_ANG),
    action_groups=(),
    language_gen=None,
    adapter=None,
    writer=None,
    logger=None,
    out_dir=None,
    recorder=None,
) -> CollectOutputComponent:
    directory = str(out_dir or tmp_path)
    return CollectOutputComponent(
        writer=writer or ShardWriter(directory, shard_steps=100),
        logger=logger
        or DataCollectLogger({}, directory, num_envs, total_steps=total_steps, policy_dt=0.02),
        language_gen=language_gen,
        lang_interval=1,
        recorder=recorder,
        adapter=adapter,
        controls=tuple(controls),
        articulation_facts={ARTICULATION_NAME: {"mass": 1.0}},
        num_envs=num_envs,
        total_steps=total_steps,
        device="cpu",
        policy_dt=0.02,
        out_dir=directory,
        seed=7,
        command_dim=2,
        action_groups=tuple(action_groups),
        obs_values=obs_values,
        record_values=record_values,
    )


def _context(store: ValueStore, num_envs: int, tick: int, *, env_ids=None) -> RunnerContext:
    backend = FakeSceneBackend(num_envs=num_envs)
    return RunnerContext(
        backend=backend,
        value_store=store,
        tick=tick,
        env_ids=tuple(range(num_envs)) if env_ids is None else tuple(env_ids),
        component_count=1,
    )


def _publish_step(
    store: ValueStore,
    *,
    tick: int,
    num_envs: int = 2,
    due=(),
    step_index: torch.Tensor | None = None,
    episode_id: torch.Tensor | None = None,
    joint: torch.Tensor | None = None,
    raw: torch.Tensor | None = None,
    command: torch.Tensor | None = None,
    groups: dict[str, torch.Tensor] | None = None,
    alive: torch.Tensor | None = None,
    term_metrics: dict[str, float] | None = None,
) -> None:
    store.begin_tick(tick)
    store.publish(
        "test",
        f"obs/{OBS_JOINT}",
        joint if joint is not None else torch.zeros(num_envs, 2),
    )
    store.publish("test", f"obs/{OBS_POS}", torch.ones(num_envs, 3))
    store.publish("test", f"obs/{OBS_LIN}", torch.full((num_envs, 3), 0.5))
    store.publish("test", f"obs/{OBS_ANG}", torch.full((num_envs, 3), 0.25))
    store.publish("test", ACTION_RAW_VALUE, raw if raw is not None else torch.zeros(num_envs, 2))
    if command is not None:
        store.publish("test", ACTION_COMMAND_VALUE, command)
    for name, value in (groups or {}).items():
        store.publish("test", f"{ACTION_GROUP_PREFIX}{ARTICULATION_NAME}/{name}", value)
    if alive is not None:
        store.publish("test", RUNTIME_ALIVE_VALUE, alive)
    if term_metrics is not None:
        store.publish("test", RUNTIME_TERM_METRICS_VALUE, term_metrics)
    if due:
        store.emit("test", RESET_DUE_VALUE, {"env_ids": list(due), "tick": tick})


def _finish_tick(store: ValueStore) -> None:
    store.end_tick()


def test_output_component_is_an_after_step_low_priority_component(tmp_path) -> None:
    """The output component runs after observations, not before them."""
    component = _component(tmp_path)
    assert component.name == "output:collect"
    assert component.phase == "after_step"
    assert component.priority == 0


def test_output_component_records_obs_action_and_command_columns(tmp_path) -> None:
    """Value-store obs/action values become the historical record columns."""
    num_envs = 2
    store = ValueStore(num_envs=num_envs, device="cpu")
    joint = torch.tensor([[0.1, -0.2], [0.3, -0.4]])
    raw = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
    command = torch.tensor([[0.5, -0.5], [0.6, -0.6]])
    groups = {"body": torch.tensor([[7.0, 8.0], [9.0, 10.0]])}
    component = _component(
        tmp_path,
        num_envs=num_envs,
        controls=(_control(),),
        action_groups=(_group(),),
    )
    _publish_step(
        store,
        tick=0,
        num_envs=num_envs,
        joint=joint,
        raw=raw,
        command=command,
        groups=groups,
        alive=torch.ones(num_envs),
        term_metrics={"terminated": 0.0},
    )

    component.on_tick(_context(store, num_envs, 0))
    _finish_tick(store)
    component.on_close(_context(store, num_envs, 0))

    with np.load(os.path.join(str(tmp_path), "shard_0000.npz")) as shard:
        np.testing.assert_array_equal(shard["obs"][0], joint.numpy())
        np.testing.assert_array_equal(shard["action_raw"][0], raw.numpy())
        np.testing.assert_array_equal(shard["action_target/body"][0], groups["body"].numpy())
        np.testing.assert_array_equal(shard["command"][0], command.numpy())
        np.testing.assert_array_equal(shard["articulation/arm/base_pos"][0], np.ones((num_envs, 3)))
        np.testing.assert_array_equal(shard["step_index"][0], np.ones(num_envs, dtype=np.int64))
        np.testing.assert_allclose(shard["time_s"][0], np.full(num_envs, 0.02))
        np.testing.assert_array_equal(shard["episode_id"][0], np.zeros(num_envs, dtype=np.int64))
    summary = component.summary
    assert summary is not None
    assert summary["num_episodes"] == num_envs
    assert summary["seed"] == 7
    assert summary["policy_dt"] == 0.02
    assert summary["command_dim"] == 2


def test_output_component_finalizes_due_episode_before_reset(tmp_path) -> None:
    """A reset-due event logs the episode and the reset clears its episode clock."""
    num_envs = 2
    store = ValueStore(num_envs=num_envs, device="cpu")
    component = _component(tmp_path, num_envs=num_envs, controls=(_control(),))

    _publish_step(store, tick=0, num_envs=num_envs)
    component.on_tick(_context(store, num_envs, 0))
    _finish_tick(store)

    _publish_step(store, tick=1, num_envs=num_envs, due=(0,))
    component.on_tick(_context(store, num_envs, 1))
    _finish_tick(store)
    component.on_reset(_context(store, num_envs, 1, env_ids=(0,)))

    _publish_step(store, tick=2, num_envs=num_envs)
    component.on_tick(_context(store, num_envs, 2))
    _finish_tick(store)
    component.on_close(_context(store, num_envs, 2))

    with np.load(os.path.join(str(tmp_path), "shard_0000.npz")) as shard:
        assert shard["step_index"][:, 0].tolist() == [1, 2, 1]
        assert shard["step_index"][:, 1].tolist() == [1, 2, 3]
        assert shard["episode_id"][:, 0].tolist() == [0, 0, 1]

    summary = component.summary
    assert summary is not None
    assert summary["num_episodes"] == num_envs + 1
    assert summary["episodes"]["count"] == 1
    assert summary["episodes"]["duration_s"]["mean"] == pytest.approx(0.04)


def test_output_component_close_is_idempotent(tmp_path) -> None:
    """A second close does not re-finalize or rewrite the summary."""
    num_envs = 1
    store = ValueStore(num_envs=num_envs, device="cpu")
    component = _component(tmp_path, num_envs=num_envs, controls=())
    _publish_step(store, tick=0, num_envs=num_envs)
    component.on_tick(_context(store, num_envs, 0))
    _finish_tick(store)

    ctx = _context(store, num_envs, 0)
    component.on_close(ctx)
    first = component.summary
    component.on_close(ctx)

    assert component.summary is first
    assert first is not None
    assert first["total_records"] == num_envs


def test_output_component_rejects_a_missing_required_value(tmp_path) -> None:
    """An absent raw action is a loud error, never a silent zero record."""
    num_envs = 1
    store = ValueStore(num_envs=num_envs, device="cpu")
    store.begin_tick(0)
    store.publish("test", f"obs/{OBS_JOINT}", torch.zeros(num_envs, 2))
    store.publish("test", f"obs/{OBS_POS}", torch.ones(num_envs, 3))
    store.publish("test", f"obs/{OBS_LIN}", torch.zeros(num_envs, 3))
    store.publish("test", f"obs/{OBS_ANG}", torch.zeros(num_envs, 3))
    component = _component(tmp_path, num_envs=num_envs, controls=())

    with pytest.raises(ValueError, match=ACTION_RAW_VALUE):
        component.on_tick(_context(store, num_envs, 0))


def test_output_component_requires_record_values_for_metrics(tmp_path) -> None:
    """A body control without its state record columns fails at construction."""
    with pytest.raises(ValueError, match="base_lin_vel_b"):
        _component(
            tmp_path,
            controls=(_control(),),
            record_values=(OBS_POS,),
        )


def test_output_component_requires_an_adapter_for_language(tmp_path) -> None:
    """Language generation is explicit: a generator without an adapter is invalid."""

    class _Language(LanguageGenerator):
        def describe(self, states: dict, command: torch.Tensor) -> list[str]:
            del states, command
            return [""]

    with pytest.raises(ValueError, match="requires an adapter"):
        _component(tmp_path, language_gen=_Language())


class _StaticAdapter(Adapter):
    """The minimal real adapter surface the language path touches."""

    def __init__(self, num_envs: int) -> None:
        self._num_envs = num_envs

    @property
    def obs_dim(self) -> int:
        return 2

    @property
    def control_dt(self) -> float:
        return 0.02

    def compute_obs(self, obs: ObsSnapshot, env: AdapterEnv) -> torch.Tensor:
        del obs, env
        return torch.zeros(self._num_envs, 2)

    def act(self, obs: torch.Tensor | None) -> torch.Tensor:
        del obs
        return torch.zeros(self._num_envs, 2)

    def postprocess_action(self, raw: torch.Tensor) -> Sequence[NamedAction]:
        del raw
        return ()


class _ScriptLanguage(LanguageGenerator):
    """A deterministic language generator over the ``vx`` state."""

    def describe(self, states: dict, command: torch.Tensor) -> list[str]:
        del command
        vx = states["vx"]
        return [f"vx={float(value):.2f}" for value in vx]


def test_output_component_records_generated_language(tmp_path) -> None:
    """A configured generator records one language string per env."""
    num_envs = 2
    store = ValueStore(num_envs=num_envs, device="cpu")
    component = _component(
        tmp_path,
        num_envs=num_envs,
        total_steps=1,
        controls=(_control(),),
        language_gen=_ScriptLanguage(),
        adapter=_StaticAdapter(num_envs),
    )
    store.begin_tick(0)
    store.publish("test", f"obs/{OBS_JOINT}", torch.zeros(num_envs, 2))
    store.publish("test", f"obs/{OBS_POS}", torch.ones(num_envs, 3))
    store.publish("test", f"obs/{OBS_LIN}", torch.full((num_envs, 3), 0.5))
    store.publish("test", f"obs/{OBS_ANG}", torch.full((num_envs, 3), 0.25))
    store.publish("test", ACTION_RAW_VALUE, torch.zeros(num_envs, 2))

    component.on_tick(_context(store, num_envs, 0))
    _finish_tick(store)
    component.on_close(_context(store, num_envs, 0))

    with np.load(os.path.join(str(tmp_path), "shard_0000.npz"), allow_pickle=True) as shard:
        assert shard["language"][0].tolist() == ["vx=0.50", "vx=0.50"]


class _SpyOutput:
    """A minimal output component recording the hook calls it receives."""

    phase = "after_step"
    priority = 0

    def __init__(self, name: str, calls: list[str], *, error: bool = False) -> None:
        self.name = name
        self._calls = calls
        self._error = error

    def on_tick(self, ctx: RunnerContext) -> None:
        del ctx
        self._calls.append(f"tick:{self.name}")

    def on_reset(self, ctx: RunnerContext) -> None:
        del ctx
        self._calls.append(f"reset:{self.name}")

    def on_close(self, ctx: RunnerContext) -> None:
        del ctx
        self._calls.append(f"close:{self.name}")
        if self._error:
            raise RuntimeError(f"close failed: {self.name}")


def test_fanout_output_component_forwards_in_construction_order() -> None:
    """A fan-out runs every child's hooks in construction order."""
    calls: list[str] = []
    fan = FanOutOutputComponent(
        (_SpyOutput("a", calls), _SpyOutput("b", calls)),
        name="output:test",
    )
    store = ValueStore(num_envs=1, device="cpu")
    ctx = _context(store, 1, 0)

    fan.on_tick(ctx)
    fan.on_reset(ctx)
    fan.on_close(ctx)

    assert calls == ["tick:a", "tick:b", "reset:a", "reset:b", "close:a", "close:b"]


def test_fanout_output_component_rejects_duplicate_names() -> None:
    """Two children may not share a name."""
    calls: list[str] = []
    with pytest.raises(ValueError, match="duplicate child name"):
        FanOutOutputComponent((_SpyOutput("a", calls), _SpyOutput("a", calls)))


def test_fanout_output_component_closes_every_child_after_an_error() -> None:
    """One failing child does not stop the remaining children from closing."""
    calls: list[str] = []
    fan = FanOutOutputComponent(
        (_SpyOutput("a", calls, error=True), _SpyOutput("b", calls)),
    )
    store = ValueStore(num_envs=1, device="cpu")
    ctx = _context(store, 1, 0)

    with pytest.raises(RuntimeError, match="close failed: a"):
        fan.on_close(ctx)
    assert calls == ["close:a", "close:b"]


def test_collect_output_component_matches_collect_sink_core_records(tmp_path) -> None:
    """The component reproduces CollectSink records and summary core fields."""
    from unigym.runner.sinks.collect import CollectSink

    num_envs = 2
    total_steps = 3
    sink_dir = tmp_path / "sink"
    component_dir = tmp_path / "component"
    sink_dir.mkdir()
    component_dir.mkdir()
    sink_writer = ShardWriter(str(sink_dir), shard_steps=100)
    sink_logger = DataCollectLogger(
        {}, str(sink_dir), num_envs, total_steps=total_steps, policy_dt=0.02
    )
    sink = CollectSink(
        writer=sink_writer,
        logger=sink_logger,
        language_gen=None,
        lang_interval=1,
        recorder=None,
        adapter=None,
        controls={("arm", "body"): _control()},
        articulation_facts={ARTICULATION_NAME: {"mass": 1.0}},
        num_envs=num_envs,
        total_steps=total_steps,
        device="cpu",
        policy_dt=0.02,
        out_dir=str(sink_dir),
        seed=7,
        command_dim=2,
        action_groups=(_group(),),
    )
    component = _component(
        component_dir,
        num_envs=num_envs,
        total_steps=total_steps,
        controls=(_control(),),
        action_groups=(_group(),),
    )
    store = ValueStore(num_envs=num_envs, device="cpu")

    episode_id = torch.zeros(num_envs, dtype=torch.int64)
    episode_step = torch.zeros(num_envs, dtype=torch.int64)
    for tick in range(total_steps):
        episode_step += 1
        step_index = episode_step.clone()
        joint = torch.full((num_envs, 2), float(tick))
        raw = torch.full((num_envs, 2), float(tick) + 1.0)
        command = torch.full((num_envs, 2), 0.5)
        group_values = torch.full((num_envs, 2), float(tick) + 2.0)
        position = torch.full((num_envs, 3), 1.0)
        linear = torch.full((num_envs, 3), 0.5)
        angular = torch.full((num_envs, 3), 0.25)
        alive = torch.ones(num_envs)
        term_metrics = {"terminated": 0.0, "fallen": 0.0}
        due = (0,) if tick == 1 else ()
        reset_state = {
            index: {"reset_index": 0, "reset_valid": 0, "reset_reason": "init"}
            for index in range(num_envs)
        }
        record = {
            OBS_POS: position,
            OBS_LIN: linear,
            OBS_ANG: angular,
            "time_in_episode": step_index.to(torch.float32) * 0.02,
            "episode_id": episode_id.clone(),
        }
        bundle = {
            "raw": raw,
            "targets": (),
            "obs_collect": joint,
            "record": record,
            "cmd": command,
            "action_group_values": [ActionGroupValue(group=_group(), values=group_values)],
            "alive": alive,
            "term_metrics": term_metrics,
            "step_index": step_index,
            "time_s": step_index.to(torch.float32) * 0.02,
            "reset_state": reset_state,
            "view": None,
        }
        sink.on_step(tick, bundle)

        _publish_step(
            store,
            tick=tick,
            num_envs=num_envs,
            due=due,
            joint=joint,
            raw=raw,
            command=command,
            groups={"body": group_values},
            alive=alive,
            term_metrics=term_metrics,
        )
        store.publish("test", f"obs/{OBS_POS}", position)
        store.publish("test", f"obs/{OBS_LIN}", linear)
        store.publish("test", f"obs/{OBS_ANG}", angular)
        store.publish(
            "test",
            RESET_STATE_VALUE,
            [{"reset_valid": 0, "reset_reason": "init"} for _ in range(num_envs)],
        )
        component.on_tick(_context(store, num_envs, tick))

        if due:
            sink.on_episode_end(torch.tensor(due), bundle)
            component.on_reset(_context(store, num_envs, tick, env_ids=due))
            episode_step[list(due)] = 0
            episode_id[list(due)] += 1
        sink.on_step_end(tick, bundle)
        _finish_tick(store)

    sink_summary = sink.on_run_end()
    component.on_close(_context(store, num_envs, total_steps))

    with (
        np.load(os.path.join(str(sink_dir), "shard_0000.npz"), allow_pickle=True) as sink_shard,
        np.load(
            os.path.join(str(component_dir), "shard_0000.npz"), allow_pickle=True
        ) as component_shard,
    ):
        assert set(sink_shard.files) == set(component_shard.files)
        for key in sink_shard.files:
            np.testing.assert_array_equal(component_shard[key], sink_shard[key], err_msg=key)

    component_summary = component.summary
    assert component_summary is not None
    for key in (
        "num_envs",
        "steps",
        "duration_s",
        "total_records",
        "shards",
        "num_episodes",
        "seed",
        "policy_dt",
        "articulations",
        "command_dim",
        "language_generator",
        "language_interval_steps",
        "camera_enabled",
        "terminations",
        "episodes",
        "stats",
    ):
        assert component_summary[key] == sink_summary[key], key
