"""The user-facing ``Run`` facade over spec -> live session (S1a/S1b).

``Run`` is a lazy builder and session: it owns a :class:`~unigym.run.spec.
RunSpec` from the first call, builds the live env/runner/bridge on demand (the
first live access, or :meth:`Run.build`) and returns itself from
:meth:`Run.build`.  Static introspection (``spec``) never requires a runner;
the live faces (``step`` / ``steps`` / ``reset``) build the one runner kind
fixed at construction.

Three construction forms share the ONE ``build_spec`` -> ``build_live`` path
(no second config parser); all require ``runner="sync" | "external"``:

* ``Run.from_config(path, runner=...)`` / ``Run(cfg_dict, runner=...)`` -- an
  existing run yaml;
* ``Run(world=..., world_base=..., cameras=[...], adapter=..., robot=...,
  runner=..., ...)`` -- a programmatic assembly whose pieces are builder
  objects that emit the existing config schema (see :mod:`unigym.world` /
  :mod:`unigym.camera`); ``robot`` is required here;
* ``Run()`` / ``Run.minimal()`` with neither a cfg nor a world/base raise
  :class:`~unigym.errors.ConfigError`: there is no zero-argument default
  model: ``DEFAULT_MJ_MODEL`` and ``env.params.mj_model`` were removed.

The live and static surfaces are deliberately separate:

* ``run.env`` -- the live backend (profiles, controls, articulations,
  declared cameras and managers); ``run.env.model`` is the frozen
  :class:`~unigym.model.set.ModelSet`: one backend-neutral ``ModelIR`` per
  articulation plus the whole-scene ``merged`` IR (``None`` when the backend
  cannot merge losslessly);
* ``run.runner`` -- the active runner object for the construction kind
  (sync: adapter/outputs/rewind/stop; external: caller-driven clock only);
* ``run.env.query`` -- typed on-demand runtime reads (state, kinematics,
  geometry, contacts, actuators); ``run.env.model`` stays the static IR
  source.
"""

from __future__ import annotations

import contextlib
import copy
import io
import logging
import os
import tempfile
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import replace
from types import TracebackType
from typing import TYPE_CHECKING, TypeAlias, Unpack

from unigym._typing import JsonValue
from unigym.camera import CameraSet
from unigym.run._build._shared import _existing_section, _section
from unigym.run._build.assembly import (
    _coerce_sink_spec,
    _coerce_sink_specs,
    _robot_profile,
    _world_base_section,
    assemble_from_cfg,
    assemble_minimal,
)
from unigym.run._build.spec_inputs import (
    _RunInputs,
    freeze_spec,
    load_config_mapping,
)
from unigym.runner.sinks.declarations import CollectSinkSpec, SinkSpec
from unigym.run.spec import (
    RunSpec,
    RunnerKind,
    require_runner_kind,
)

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    import torch

    from unigym.env.backends.base import EnvBackend
    from unigym.packs.loader import PackLoader
    from unigym.robots.base import RobotProfile
    from unigym.run._build.spec_inputs import _FromConfigKwargs
    from unigym.runner.sinks.declarations import SinkContext
    from unigym.runner.base import Runner, StepResult
    from unigym.runtime.actions import NamedAction, OrderedActionSpec, PolicyBinding
    from unigym.runtime.bridge import Bridge
    from unigym.sink import Sink
    from unigym.world import World

    SinkInput: TypeAlias = SinkSpec | str | Callable[[SinkContext], Sink] | None
    ActionSpecInput: TypeAlias = OrderedActionSpec | Sequence[Mapping[str, JsonValue]]
    PolicyInput: TypeAlias = Sequence[PolicyBinding | Mapping[str, JsonValue]]


__all__ = ["Run", "load"]

_LOG = logging.getLogger(__name__)


class Run:
    """A lazy run builder + session.

    The object is cheap: constructing it only records the config and the
    override knobs.  :meth:`build` (or the first live access) runs the
    existing ``build_spec`` -> ``build_live`` path exactly once; the live
    env/runner/bridge stay owned by this ``Run`` and are closed by
    :meth:`close` (idempotent, also on context exit).

    Construction forms:

    * ``Run(cfg_dict, runner=...)`` / ``Run.from_config(path, runner=...)`` --
      existing configs; the runner kind is required;
    * ``Run(world=..., world_base=..., cameras=..., adapter=..., robot=...,
      runner=...)`` -- assemble the config from programmatic builders
      (``robot`` required);
    * ``Run()`` / ``Run.minimal()`` with no cfg/world/base raise
      :class:`~unigym.errors.ConfigError` -- the removal of
      ``DEFAULT_MJ_MODEL`` / ``env.params.mj_model`` leaves no implicit
      world, and there is no implicit default robot.

    A static ``spec`` read does not need a runner.  Live reads (``step``,
    ``steps``, ``reset``) build the one runner kind fixed at construction.
    ``run.env.model`` stays readable after ``close`` because the IR is pure
    data; the live faces refuse once the run is closed.

    Runner ownership: the required ``runner`` kind freezes into the spec and
    :meth:`build` constructs exactly that runner.  ``sync`` owns the collect
    output stack; ``external`` owns no sink/writer/logger/recorder/bridge and
    leaves output to the caller.  :attr:`runner` returns the active object.

    Args:
        cfg: An existing run config mapping (``None`` selects the
            programmatic form; a world/base is then required).
        runner: Required runner kind: ``"sync"`` (adapter-driven collect
            rollout with the output stack) or ``"external"`` (caller-driven
            env steps with no output stack).
        world: A :class:`unigym.world.World` declaration.
        world_base: An explicit world asset (``{mjcf|urdf|usd: <path>}`` or a
            path string normalized to ``mjcf``) merged into the run config top
            level.
        cameras: Camera-spec dicts (``unigym.Camera.*``) or a ``CameraSet``.
        observations: The run's ``observations:`` declaration mapping (or an
            :class:`~unigym.env.obs.ObservationConfig`).
        adapter: ``None`` (ManualAdapter) / a registered adapter name.
        robot: A complete :class:`~unigym.robots.base.RobotProfile`, a
            registered robot name, or a robot declaration mapping
            (``{name, params?, actuation?}``).  Required for world/minimal
            construction; optional when *cfg* already declares articulations.
            An explicitly provided robot replaces the first articulation and
            its controls in *cfg*.  A profile supplies its own assets,
            actuation and topology; the legacy string/dict forms remain for
            config compatibility.
        spawn: Optional run-owned root spawn mapping (``{"pos": (x, y, z),
            "yaw": radians?}`` or ``{"pos": (x, y, z), "quat_wxyz":
            (w, x, y, z)}``) written on the robot articulation entry.  The
            world never owns a robot or its spawn.
        action_spec: Explicit action layout for the profile path (an
            ``OrderedActionSpec`` or its group mappings).  Required with
            ``robot=<RobotProfile>``; the profile path never derives it from
            the body joint set.
        policies: Explicit ``PolicyBinding`` sequence for the profile path.
        robot_profiles: Optional complete profiles keyed by articulation name
            for a config that declares articulations without a registry
            lookup (the facade declaration path).  Non-serialized: the
            profiles bypass only the factory lookup.
        backend: Environment backend; one of the five canonical names
            (``mujoco`` / ``mjwarp`` / ``isaaclab2`` / ``isaaclab3_physx`` /
            ``isaaclab3_newton``).  Required: there is no implicit default and
            the ``isaaclab`` / ``isaaclab3`` aliases were removed.
        backend_options: Backend-private options mapping
            (``env.backend_options``), e.g.
            ``{"mujoco": {"compose": {"auto_prefix": True}}}``.
        num_envs: Environment count (default 1).
        seed: Run seed (default 0).
        inspect: Build quietly (stdout captured into :attr:`logs`, no
            artifacts, temp output dir).
        pack_runtime: An explicit pack runtime for a config that needs one;
            ``None`` keeps the ambient discovery fallback.  The injected
            runtime is used as-is and is never replaced by discovery.
        discover_runtime: Allow ambient entry-point discovery when the config
            needs a runtime and none was injected (default ``True``).  The
            facade passes ``False`` so its owner boundary never discovers.
        sink: An optional custom sink declaration: a
            :class:`~unigym.run.SinkSpec`, a ``module:callable`` factory path,
            or a callable factory.  It is recorded as construction data; the
            factory is not imported or invoked by this facade.
        sinks: An explicit ordered sink selection: a sequence of
            :class:`~unigym.run.CollectSinkSpec` (core built-in ``collect``)
            and/or :class:`~unigym.run.SinkSpec` (custom factory) declarations.
            It overrides any ``sink:`` / ``sinks:`` section in *cfg*.  It is
            mutually exclusive with ``sink=``.
        **overrides: Extra top-level config keys (existing schema only).
    """

    def __init__(
        self,
        cfg: dict[str, JsonValue] | None = None,
        *,
        runner: RunnerKind,
        world: World | None = None,
        world_base: JsonValue = None,
        cameras: CameraSet | JsonValue = None,
        observations: JsonValue = None,
        adapter: JsonValue = None,
        robot: JsonValue | None = None,
        spawn: Mapping[str, JsonValue] | None = None,
        action_spec: ActionSpecInput | None = None,
        policies: PolicyInput | None = None,
        robot_profiles: Mapping[str, RobotProfile] | None = None,
        backend: str | None = None,
        backend_options: dict[str, JsonValue] | None = None,
        num_envs: int | None = None,
        seed: int | None = None,
        device: str | None = None,
        steps: int | None = None,
        output_dir: str | None = None,
        label: str | None = None,
        set: Sequence[str] = (),
        adapter_params: dict[str, JsonValue] | None = None,
        no_artifacts: bool = False,
        inspect: bool = False,
        pack_runtime: PackLoader | None = None,
        discover_runtime: bool = True,
        sink: SinkInput = None,
        sinks: Sequence[CollectSinkSpec | SinkSpec] | None = None,
        _config_path: str | None = None,
        **overrides: JsonValue,
    ) -> None:
        runner_kind = require_runner_kind(runner, "Run")
        if cfg is not None and not isinstance(cfg, dict):
            raise TypeError(f"Run() config must be a mapping, got {type(cfg).__name__}")
        if "episode_length_s" in overrides:
            from unigym.errors import ConfigError

            raise ConfigError(
                "Run(episode_length_s=...) was removed: core no longer owns an "
                "episode clock. End episodes with runner.terminate(), a sink "
                "terminal, or a backend-owned due mask | hint: delete the "
                "episode_length_s argument"
            )
        if sink is not None and sinks is not None:
            from unigym.errors import ConfigError

            raise ConfigError(
                "Run(...) accepts either sink= (one custom sink shorthand) or "
                "sinks= (an explicit list), not both"
            )
        sink_spec = _coerce_sink_spec(sink)
        sink_specs = _coerce_sink_specs(sinks)
        if cfg is None and world is None and world_base is None:
            from unigym.errors import ConfigError

            raise ConfigError(
                "Run() needs an explicit construction source: pass a config "
                "(Run(cfg, runner=...) / Run.from_config(path, runner=...)), "
                "a World declaration "
                "(Run(world=World.base(mjcf=...))), or world_base=...; "
                "v101 A1 removed the zero-argument default and "
                "env.params.mj_model"
            )
        if cfg is None and robot is None:
            from unigym.errors import ConfigError

            raise ConfigError(
                "Run(world=...) / Run.minimal(...) needs an explicit robot: "
                "pass a RobotProfile, a registered robot name, or a robot "
                "declaration {name, params?}; there is no implicit default robot"
            )
        resolved_backend_options = (
            copy.deepcopy(backend_options) if backend_options is not None else None
        )
        raw: dict[str, JsonValue]
        if cfg is None:
            raw = assemble_minimal(
                world=world,
                cameras=cameras,
                observations=observations,
                adapter=adapter,
                robot=robot,
                spawn=spawn,
                action_spec=action_spec,
                policies=policies,
                backend=backend,
                num_envs=num_envs,
                seed=seed,
                steps=steps,
            )
            if world_base is not None:
                raw["world_base"] = _world_base_section(world_base)
            if resolved_backend_options is not None:
                _section(raw, "env")["backend_options"] = copy.deepcopy(resolved_backend_options)
        else:
            raw = assemble_from_cfg(
                cfg,
                world=world,
                world_base=world_base,
                backend_options=backend_options,
                cameras=cameras,
                observations=observations,
                adapter=adapter,
                robot=robot,
                spawn=spawn,
                action_spec=action_spec,
                policies=policies,
            )
        for key, value in overrides.items():
            raw[key] = copy.deepcopy(value)
        env_section = _existing_section(raw, "env")
        self._display_name_value = str(raw.get("run_name") or "<unnamed>")
        self._display_backend: JsonValue = backend or env_section.get("backend") or "<unset>"
        self._display_num_envs: JsonValue = (
            num_envs if num_envs is not None else env_section.get("num_envs", "?")
        )
        self._inspect = bool(inspect)
        self._logs = ""
        profile = _robot_profile(robot)
        injected: dict[str, RobotProfile] = {}
        if profile is not None:
            injected[profile.name] = profile
        if robot_profiles is not None:
            injected.update(robot_profiles)
        self._inputs: _RunInputs | None = _RunInputs(
            raw_cfg=raw,
            config_path=_config_path or "<memory>",
            runner_kind=runner_kind,
            num_envs=num_envs,
            seed=seed,
            backend=backend,
            device=device,
            steps=steps,
            output_dir=output_dir,
            label=label,
            set=tuple(set or ()),
            adapter_params=adapter_params,
            no_artifacts=bool(no_artifacts),
            pack_runtime=pack_runtime,
            robot_profiles=injected or None,
            discover_runtime=bool(discover_runtime),
            sink_spec=sink_spec,
            sink_specs=sink_specs,
            world=world,
        )
        self._spec: RunSpec | None = None
        self._env: EnvBackend | None = None
        self._runner: Runner | None = None
        self._bridge: Bridge | None = None
        self._artifact_paths: tuple[Path | None, str | None] | None = None
        self._closed = False

    @classmethod
    def minimal(
        cls,
        *,
        runner: RunnerKind,
        world: World | None = None,
        world_base: JsonValue = None,
        cameras: CameraSet | JsonValue = None,
        observations: JsonValue = None,
        adapter: JsonValue = None,
        robot: JsonValue | None = None,
        spawn: Mapping[str, JsonValue] | None = None,
        action_spec: ActionSpecInput | None = None,
        policies: PolicyInput | None = None,
        backend: str | None = None,
        backend_options: dict[str, JsonValue] | None = None,
        num_envs: int | None = None,
        seed: int | None = None,
        device: str | None = None,
        steps: int | None = None,
        output_dir: str | None = None,
        label: str | None = None,
        set: Sequence[str] = (),
        adapter_params: dict[str, JsonValue] | None = None,
        no_artifacts: bool = False,
        inspect: bool = False,
        sink: SinkInput = None,
        sinks: Sequence[CollectSinkSpec | SinkSpec] | None = None,
    ) -> Run:
        """Same as ``Run(**kwargs)``; runner, world/base and robot are required."""
        return cls(
            None,
            runner=runner,
            world=world,
            world_base=world_base,
            cameras=cameras,
            observations=observations,
            adapter=adapter,
            robot=robot,
            spawn=spawn,
            action_spec=action_spec,
            policies=policies,
            backend=backend,
            backend_options=backend_options,
            num_envs=num_envs,
            seed=seed,
            device=device,
            steps=steps,
            output_dir=output_dir,
            label=label,
            set=set,
            adapter_params=adapter_params,
            no_artifacts=no_artifacts,
            inspect=inspect,
            sink=sink,
            sinks=sinks,
        )

    @classmethod
    def from_config(
        cls,
        path: str | os.PathLike[str],
        *,
        runner: RunnerKind,
        num_envs: int | None = None,
        seed: int | None = None,
        backend: str | None = None,
        device: str | None = None,
        steps: int | None = None,
        output_dir: str | None = None,
        label: str | None = None,
        set: Sequence[str] = (),
        adapter_params: dict[str, JsonValue] | None = None,
        no_artifacts: bool = False,
        inspect: bool = False,
        pack_runtime: PackLoader | None = None,
        discover_runtime: bool = True,
        sink: SinkInput = None,
        sinks: Sequence[CollectSinkSpec | SinkSpec] | None = None,
    ) -> Run:
        """Load a run yaml and return a lazy :class:`Run` for it.

        Args:
            path: Run config path (``.yaml``).
            runner: Required runner kind (``sync`` or ``external``).
            num_envs: Override ``env.num_envs``.
            seed: Override the run seed.
            backend: Override ``env.backend``.
            device: Torch device label (default ``cpu``).
            steps: Override ``collect.steps``.
            output_dir: Override the run output directory.
            label: Display-only run label.
            set: ``key=value`` config overrides (collector ``-s``).
            adapter_params: Adapter-section overlay mapping.
            no_artifacts: Disable per-run scene artifacts.
            inspect: Build quietly with a temp output dir.
            pack_runtime: The explicit pack runtime for a config that needs
                one; ``None`` keeps the ambient discovery fallback.
            discover_runtime: Allow ambient entry-point discovery when the
                config needs a runtime and none was injected (default
                ``True``).  ``False`` raises a teaching ``ConfigError``
                naming ``pack_set=`` / ``pack_runtime=`` instead.
            sink: An optional custom sink declaration (``SinkSpec``,
                ``module:callable`` path or callable factory); it overrides a
                ``sink:`` section already present in the loaded config.
            sinks: An explicit ordered sink selection (``CollectSinkSpec`` /
                ``SinkSpec`` declarations); it overrides a ``sink:`` or
                ``sinks:`` section already present in the loaded config and is
                mutually exclusive with ``sink=``.

        Returns:
            A lazy ``Run`` whose spec is built on first access.
        """
        cfg, config_path = load_config_mapping(path)
        return cls(
            cfg,
            runner=runner,
            num_envs=num_envs,
            seed=seed,
            backend=backend,
            device=device,
            steps=steps,
            output_dir=output_dir,
            label=label,
            set=set,
            adapter_params=adapter_params,
            no_artifacts=no_artifacts,
            inspect=inspect,
            pack_runtime=pack_runtime,
            discover_runtime=discover_runtime,
            sink=sink,
            sinks=sinks,
            _config_path=config_path,
        )

    @classmethod
    def _from_spec(cls, spec: RunSpec) -> Run:
        """Create a Run around an already frozen spec (no config re-parse)."""
        run = cls.__new__(cls)
        run._spec = spec
        run._inputs = None
        run._display_name_value = spec.run_name
        run._display_backend = spec.backend
        run._display_num_envs = spec.num_envs
        run._inspect = False
        run._logs = ""
        run._env = None
        run._runner = None
        run._bridge = None
        run._artifact_paths = None
        run._closed = False
        return run

    def _prepare_inspect(self) -> None:
        """Force the quiet build knobs (temp output, no artifacts)."""
        temp = tempfile.mkdtemp(prefix="unigym_inspect_")
        if self._spec is None:
            inputs = self._inputs
            if inputs is None:
                raise RuntimeError("Run construction inputs are no longer available")
            self._inputs = replace(inputs, no_artifacts=True, output_dir=temp)
        else:
            self._spec = replace(
                self._spec,
                output=replace(self._spec.output, out_dir=temp, artifacts=False),
            )

    def build(self, inspect: bool = False) -> Run:
        """Build (once) and return this live session.

        Args:
            inspect: Build quietly for inspection: ``[collect]`` /
                ``[mujoco_env]`` / ``[bridge]`` stdout is captured into
                :attr:`logs`, artifacts are disabled and the output dir is a
                temp directory.  The model still compiles (``run.env.model``).

        Returns:
            This run, now owning the live env/runner/bridge.  A previously
            built run keeps returning itself after :meth:`close`; a never-built
            closed run raises the teaching ``RuntimeError``.
        """
        if self._env is not None:
            return self
        if self._closed:
            raise RuntimeError("Run is closed; create a new Run to build again")
        quiet = bool(inspect or self._inspect)
        if quiet:
            self._prepare_inspect()
            buffer = io.StringIO()
            with contextlib.redirect_stdout(buffer):
                self._build_now()
            self._logs += buffer.getvalue()
        else:
            self._build_now()
        return self

    def _build_now(self) -> None:
        """Run the one existing construction path (``build_live``)."""
        _LOG.debug("Run(%s): building live resources lazily", self._display_name())
        from ._build import build_live

        live = build_live(self.spec)
        self._env = live.env
        self._runner = live.runner
        self._bridge = live.bridge
        self._artifact_paths = (live.artifacts_dir, live.out_dir)

    def close(self) -> None:
        """Close runner -> bridge -> env once; repeated calls are no-ops.

        ``_env`` is retained after close so static ``run.env.model`` reads remain
        valid (the model set is pure data, not a live handle).
        """
        if self._closed:
            return
        self._closed = True
        runner = self._runner
        self._runner = None
        try:
            if runner is not None:
                runner.close()
        finally:
            try:
                if self._bridge is not None:
                    self._bridge.close()
            finally:
                if self._env is not None:
                    self._env.close()

    def __enter__(self) -> Run:
        """Enter the session (the run builds on first live access)."""
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        """Exit the session, closing the owned instance."""
        self.close()

    # ------------------------------------------------------------------ #
    # representation
    # ------------------------------------------------------------------ #
    def _display_name(self) -> str:
        """The declared run name without forcing a spec build."""
        return self._display_name_value

    def __repr__(self) -> str:
        """``<Run name=... backend=... num_envs=... built=...>``."""
        return (
            f"<Run name={self._display_name()!r} backend={self._display_backend!r} "
            f"num_envs={self._display_num_envs} built={self.built}>"
        )

    def _repr_html_(self) -> str:
        """A small HTML table for notebooks (same facts as ``__repr__``)."""
        rows: dict[str, JsonValue] = {
            "name": self._display_name(),
            "backend": self._display_backend,
            "num_envs": self._display_num_envs,
            "built": self.built,
        }
        body = "".join(f"<tr><th>{key}</th><td>{value}</td></tr>" for key, value in rows.items())
        return f"<table><tbody>{body}</tbody></table>"

    @property
    def logs(self) -> str:
        """Captured stdout of the last quiet (inspect) build."""
        return self._logs

    @property
    def built(self) -> bool:
        """True once the live env/runner/bridge have been constructed."""
        return self._env is not None

    @property
    def artifacts_dir(self) -> Path | None:
        """The scene-artifact directory the build resolved, or None."""
        if self._artifact_paths is None:
            return None
        return self._artifact_paths[0]

    @property
    def out_dir(self) -> str | None:
        """The run output directory the build resolved, or None."""
        if self._artifact_paths is None:
            return None
        return self._artifact_paths[1]

    # ------------------------------------------------------------------ #
    # introspection (static)
    # ------------------------------------------------------------------ #
    @property
    def spec(self) -> RunSpec:
        """The frozen :class:`RunSpec` (built lazily, no engine objects)."""
        if self._spec is None:
            inputs = self._inputs
            if inputs is None:
                raise RuntimeError("Run construction inputs are no longer available")
            self._spec = freeze_spec(inputs)
            self._inputs = None
        return self._spec

    @property
    def env(self) -> EnvBackend:
        """The live backend env (builds on first access)."""
        if self._env is None:
            self.build()
        env = self._env
        if env is None:
            raise RuntimeError("Run has no live env; build the run first")
        return env

    @property
    def runner(self) -> Runner:
        """The active runner object for the kind fixed at construction."""
        if self._runner is None:
            self.build()
        runner = self._runner
        if runner is None:
            raise RuntimeError("Run has no live runner; build the run first")
        return runner

    @property
    def bridge(self) -> Bridge:
        """The live run bridge (builds on first access)."""
        if self._bridge is None:
            self.build()
        bridge = self._bridge
        if bridge is None:
            if self.spec.runner_kind == "external":
                raise RuntimeError(
                    "the external runner owns no bridge: construct the run with "
                    "runner='sync' for the collect bridge"
                )
            raise RuntimeError("Run has no live bridge; build the run first")
        return bridge

    # ------------------------------------------------------------------ #
    # live faces
    # ------------------------------------------------------------------ #
    def reset(self, env_ids: Sequence[int] | None = None) -> StepResult:
        """Reset the named envs (all when *None*) via the active runner.

        Returns:
            The runner's :class:`~unigym.runner.base.StepResult`.
        """
        return self.runner.reset(env_ids)

    def step(
        self,
        actions: Sequence[NamedAction] | None = None,
        command: torch.Tensor | None = None,
    ) -> StepResult:
        """Advance one tick and return its ``StepResult``.

        The external driver requires ``actions`` and forwards ``command`` to
        ``env.step``; the sync runner reads its command from the adapter and
        rejects a caller-supplied ``command``.

        Args:
            actions: ``Sequence[NamedAction]`` for this tick.  Required for
                the external driver; optional (adapter hook) for sync.
            command: Optional command tensor for the external driver only.
        """
        runner = self.runner
        if self.spec.runner_kind == "external":
            from unigym.runner.external import ExternalRunner

            if not isinstance(runner, ExternalRunner):
                raise RuntimeError(
                    "runner='external' did not build an ExternalRunner; the "
                    "live runner kind is inconsistent with the frozen spec"
                )
            if actions is None:
                raise RuntimeError(
                    "the external runner has no policy clock: pass "
                    "actions=... to Run.step(); construct a sync run for an "
                    "adapter-driven tick"
                )
            return runner.step(actions, command=command)
        if command is not None:
            raise ValueError(
                "command= is only accepted by the external runner; the sync "
                "runner forwards its adapter/sampler command internally"
            )
        if actions is None:
            return runner.tick()
        return runner.tick(actions_override=actions)

    def steps(self, n: int | None = None) -> Iterator[StepResult]:
        """Yield ``StepResult`` objects for *n* ticks (remaining by default).

        Args:
            n: Number of ticks.  ``None`` yields until the spec's
                ``total_steps`` budget is exhausted.

        Raises:
            RuntimeError: The run was constructed with ``runner='external'``;
                an external run has no fixed rollout length.
        """
        if self.spec.runner_kind == "external":
            raise RuntimeError(
                "the external runner has no fixed rollout length; call "
                "Run.step(actions) with each tick's Sequence[NamedAction]"
            )
        runner = self.runner
        if n is None:
            n = max(int(self.spec.total_steps) - int(runner.ticks_done), 0)
        for _ in range(int(n)):
            yield self.step()


def load(
    path: str | os.PathLike[str],
    *,
    runner: RunnerKind,
    **kwargs: Unpack[_FromConfigKwargs],
) -> Run:
    """Load a run config path into a lazy :class:`Run`.

    Args:
        path: Run config path.
        runner: Required runner kind (``sync`` or ``external``).
        **kwargs: Same override knobs as :meth:`Run.from_config`.

    Returns:
        A lazily built ``Run``.
    """
    return Run.from_config(path, runner=runner, **kwargs)
