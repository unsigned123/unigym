"""SyncRunner: backend-agnostic, synchronous rollout skeleton (B0/R2).

Extracted from collect.py's main loop.  Per policy step the runner runs
``act -> postprocess -> env.step -> sampler.update -> compute_obs`` and the
unified termination check, then hands a *bundle* to the consumer-side sink:

    sink.on_step(t, bundle)                       # record (pre-reset data side)
    [due mask = backend due | sink terminals | reset policy]  #
    sink.on_episode_end(due, bundle)              # BEFORE env.reset_envs
    sampler.on_episode_end(due, episode_results)  # AFTER sinks, BEFORE reset
    if auto_reset:                                # Gym Env sets this False
        env.reset_envs(due); adapter.on_reset(due)  # reset chain (fixed order)
        sampler.reset(due)                          #
    sink.on_step_end(t, bundle)                   # post-reset per-step metrics
    ... loop ...
    sink.on_run_end() -> dict                     # final summary

The runner owns control flow only: recording, video, logging and
statistics all live in the sink (docs/contracts/runner_contract.md).  The
post-step/pre-reset boundary builds one read-only ``EnvView``, evaluates the
group's detail exactly once and derives terminated/alive/facts from that same
detail — pure tensor ops, no RNG consumption, so the rollout remains
bit-exact.  That same view is the tick's single Sink boundary view: it rides
``bundle["view"]`` through ``on_step``/``on_episode_end`` and is closed before
the reset chain and ``on_step_end``.
"""

from __future__ import annotations

import math
import operator
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING, cast

import numpy as np
import torch

from unigym.core.episode_termination import (
    EpisodeOutcome,
    EpisodeTermination,
    Termination,
    TerminationSource,
)
from unigym.evaluation import EnvStepContext, EnvView, EvalContext
from unigym.runner.base import StepResult
from unigym.runtime.actions import (
    LEGAL_ACTION_KINDS,
    NamedAction,
    OrderedActionGroup,
    OrderedActionSpec,
    resolve_control_dt,
)
from unigym.runtime.bridge import RewindBoundary
from unigym.values import StepValues, ValueStore, ValueView

if TYPE_CHECKING:
    from unigym.adapters.base import Adapter
    from unigym.commands.base import CommandSampler
    from unigym.env.backends.base import EnvBackend
    from unigym.io.writer import ShardWriter
    from unigym.logger import DataCollectLogger
    from unigym.recorder import Recorder
    from unigym.runtime.controllers import ControlRuntime
    from unigym.runtime.rewind_providers import RewindStateProvider
    from unigym.sink import Sink
    from unigym.terminations.composite import TerminationGroup
    from unigym.trace.replay import TraceReplay


def _value_snapshot(store: ValueStore | None) -> ValueView:
    """Return this tick's immutable value view, empty without a store.

    ``ValueStore`` and ``StepValues`` both satisfy ``ValueView`` at runtime.
    ``EnvStepContext`` re-validates the protocol at construction; the explicit
    structural check here keeps the boundary honest before the static cast.
    The cast only bridges the static ``Mapping.get`` overload set, which
    pyright cannot match against the protocol's single read method.
    """
    snapshot = store.snapshot() if store is not None else StepValues({})
    if not all(
        callable(getattr(snapshot, member, None)) for member in ("get", "snapshot", "__contains__")
    ):
        raise TypeError(f"value snapshot must satisfy ValueView, got {type(snapshot).__name__}")
    return cast(ValueView, snapshot)


def _joint_target(
    articulation: object, joint: object, value: object, what: str
) -> tuple[tuple[str, str], str]:
    """Validate one adapter-owned ``(articulation, joint) -> kind`` entry."""
    if not isinstance(articulation, str) or not articulation:
        raise ValueError(f"{what} has an empty or non-string articulation: {articulation!r}")
    if not isinstance(joint, str) or not joint:
        raise ValueError(f"{what} has an empty or non-string joint name: {joint!r}")
    if not isinstance(value, str) or value not in LEGAL_ACTION_KINDS:
        raise ValueError(
            f"{what} joint {(articulation, joint)!r} has an illegal target kind "
            f"{value!r}; legal kinds: {list(LEGAL_ACTION_KINDS)}"
        )
    return (articulation, joint), value


def _normalize_joint_targets(targets: object, adapter_name: str) -> dict[tuple[str, str], str]:
    """Normalize one adapter's ``{(articulation, joint): kind}`` partition.

    The partition is authoring/validation metadata: a joint is owned by the
    adapter and expects exactly one target kind.  Duplicate joints would make
    validation ambiguous and fail loud.
    """
    if not isinstance(targets, Mapping):
        raise ValueError(
            f"adapter {adapter_name!r} joint targets must be a mapping of "
            f"(articulation, joint) -> kind, got {type(targets).__name__}"
        )
    out: dict[tuple[str, str], str] = {}
    for raw_key, kind in targets.items():
        if not isinstance(raw_key, tuple) or len(raw_key) != 2:
            raise ValueError(
                f"adapter {adapter_name!r} joint target key {raw_key!r} must be "
                f"an (articulation, joint) tuple"
            )
        key, target = _joint_target(raw_key[0], raw_key[1], kind, f"adapter {adapter_name!r}")
        if key in out:
            raise ValueError(
                f"adapter {adapter_name!r} declares joint {key!r} more than once; "
                f"adapter joint targets must be unique"
            )
        out[key] = target
    return out


def _controls_joint_targets(
    controls: Iterable[ControlRuntime],
) -> dict[tuple[str, str], str]:
    """Derive ``{(articulation, joint): kind}`` from physical control rows."""
    targets: dict[tuple[str, str], str] = {}
    for control in controls:
        for joint in control.joint_names:
            key = (str(control.articulation), str(joint))
            if key in targets:
                raise ValueError(
                    f"control rows declare joint {key!r} more than once; joint "
                    f"ownership must be unique"
                )
            targets[key] = str(control.target)
    return targets


def _adapter_joint_targets_for(
    env: EnvBackend | None, name: str | None
) -> dict[tuple[str, str], str] | None:
    """The named adapter's joint -> kind partition (build-time metadata).

    The run's build step derives ``env.adapter_joint_targets`` from
    ``RunSpec.policies`` plus backend-declared prop controls; this helper
    reads that partition for one adapter name.  A run with no controls (test
    doubles) keeps the historical no-validation path returning ``None``.
    """
    if env is None:
        return None
    controls = env.controls
    if not controls:
        return None
    partitions = getattr(env, "adapter_joint_targets", None)
    if partitions is not None:
        if name in partitions:
            return _normalize_joint_targets(partitions[name], str(name))
        raise ValueError(
            f"adapter {name!r} has no entry in env.adapter_joint_targets "
            f"(declared adapters: {sorted(partitions)})"
        )
    if not name:
        # test doubles / direct construction: the body control joints are a
        # cardinality fact, not a guess.
        owned = [c for c in controls.values() if getattr(c, "role", None) == "body"]
        if owned:
            return _controls_joint_targets(owned)
        raise ValueError(
            "cannot resolve the adapter's joint targets: no registry name on "
            "the adapter and no env.adapter_joint_targets partition"
        )
    owned = [c for c in controls.values() if c.adapter == name]
    if not owned:
        raise ValueError(
            f"adapter {name!r} owns no control row in env.controls; declared "
            f"rows: {[(c.name, c.adapter) for c in controls.values()]}"
        )
    return _controls_joint_targets(owned)


def _adapter_joint_targets(instance) -> dict[tuple[str, str], str] | None:
    """The instance adapter's joint -> kind partition (see :func:`_adapter_joint_targets_for`)."""
    adapter = getattr(instance, "adapter", None)
    name = getattr(adapter, "_unigym_name", None) or getattr(
        getattr(instance, "spec", None), "adapter_name", None
    )
    return _adapter_joint_targets_for(getattr(instance, "env", None), name)


def _all_adapter_joint_targets(instance) -> dict[tuple[str, str], str] | None:
    """The union of every adapter's joint -> kind partition.

    :class:`~unigym.runner.external.ExternalRunner` is driven by the caller,
    not by one adapter: its action surface is the whole action spec, so its
    validation partition is the union of every policy-owned joint.
    """
    env = getattr(instance, "env", None)
    partitions = getattr(env, "adapter_joint_targets", None)
    if partitions:
        merged: dict[tuple[str, str], str] = {}
        for adapter_name, entries in partitions.items():
            for key, kind in _normalize_joint_targets(entries, str(adapter_name)).items():
                if key in merged:
                    raise ValueError(
                        f"action joint {key!r} is declared by more than one "
                        f"policy; the external action surface must be unique"
                    )
                merged[key] = kind
        return merged
    controls = getattr(env, "controls", None)
    if not controls:
        return None
    return _controls_joint_targets(controls.values()) or None


def _instance_action_groups(instance) -> tuple[OrderedActionGroup, ...] | None:
    """The run's consumer-side action table (authored groups + props).

    The build step stamps it on the instance and on the env; test doubles may
    omit it entirely (``None`` -> no authoring projection in the bundle).
    """
    groups = getattr(instance, "action_groups", None)
    if groups is None:
        groups = getattr(getattr(instance, "env", None), "effective_action_groups", None)
    if groups is None:
        return None
    return tuple(groups)


def _instance_control_dt(instance) -> float | None:
    """The effective policy period of a live instance (binding beats adapter).

    The run's ``policies`` bindings are the timing authority; the adapter's
    own ``control_dt`` is the explicit fallback when no binding of that
    adapter declares one.  ``None`` means neither source is available (test
    doubles), not a silent default.
    """
    spec = getattr(instance, "spec", None)
    adapter = getattr(instance, "adapter", None)
    fallback = getattr(adapter, "control_dt", None)
    policies = tuple(getattr(spec, "policies", ()) or ())
    name = getattr(adapter, "_unigym_name", None) or getattr(spec, "adapter_name", None)
    if not policies or not name:
        return None if fallback is None else float(fallback)
    return resolve_control_dt(policies, str(name), fallback)


_RESET_SAMPLE_PREFIXES = ("articulation/", "object/", "contact/", "site/", "joints/")


def _reset_sample_arrays(snapshot) -> dict[str, np.ndarray]:
    """Selected pre-policy-step arrays from an obs snapshot.

    Cameras and free-form frames are deliberately excluded (memory): the
    reset sample keeps state-like keys only, never full frames.
    """
    values = getattr(snapshot, "values", None) or {}
    out: dict[str, np.ndarray] = {}
    for key, value in values.items():
        if not key.startswith(_RESET_SAMPLE_PREFIXES):
            continue
        if torch.is_tensor(value):
            out[key] = value.detach().cpu().numpy()
        else:
            out[key] = np.asarray(value)
    return out


class SyncRunner:
    """Drives the act/step/record/reset loop against any EnvBackend.

    Args:
        cfg: full run config dict (``collect.steps`` supplies the rollout
            length).
        adapter: Adapter (act / postprocess_action / compute_obs /
            on_reset; ``generates_command``/``last_command`` honoured).
        sampler: command sampler or None (self-commanding adapters).
        term_group: TerminationGroup used for the unified terminated/alive
            computation (detection + optional reset policy below).
        env: EnvBackend (env/backends/base.py contract).
        sink: consumer object (see runner/sinks/ and docs/contracts/runner_contract.md).
        reset_on_termination: when True, envs whose termination fired are
            merged into the due mask and reset the same step.  Default False
            keeps collection mode (episodes end only through explicit
            boundaries: a core termination, a backend-owned due, or a sink
            terminal).
        reset_mask_fn: optional callable ``bundle -> LongTensor(env_ids)``
            fully replacing the terminated-rows term of the reset policy
            (future reset strategies, e.g. graded failure).  Default None.
        replay: optional trace replay source (``unigym.trace.replay.
            TraceReplay``, contract docs/contracts/trace_contract.md §7).
            Two injection points per tick: obs mode feeds the recorded
            policy frame BEFORE ``adapter.act``; action mode replaces the
            adapter's raw output with the recorded raw AFTER ``act`` and
            BEFORE ``postprocess_action`` (design §3.2).  When the trace
            is exhausted the loop STOPS (declared semantics, §7.3).
            Default None = plain rollout, bit-exact unchanged.
        auto_reset: when False the tick still reports ``reset_env_ids`` (the
            due mask) and still calls ``sink.on_episode_end`` for recording,
            but skips the ``env.reset_envs``/``adapter.on_reset``/
            ``sampler.reset`` chain -- the classic single-env ``gym.Env``
            leaves the terminal state in place until the caller resets.
            Default True keeps the historical collect loop bit-identical.
        control_dt: the effective policy period (s) used to advance the
            command clock.  When set it is authoritative over
            ``adapter.control_dt``; ``None`` falls back to the adapter's own
            value (and a run with a sampler and no period fails loud).  The
            run's ``policies`` bindings supply it through
            :func:`unigym.runtime.actions.resolve_control_dt`.
        action_groups: optional effective action table (authored groups +
            backend-declared prop groups).  When present, every tick exposes
            ``bundle["action_group_values"]`` for sinks/watchers/trace; it is
            consumer metadata, never an action identity or routing input.
        values: optional run-scoped :class:`~unigym.values.ValueStore`.  Each
            tick snapshots it into ``bundle["step"].values``; an episode-end
            tick snapshots it again into ``bundle["final_step"].values`` after
            ``on_step`` publications.  ``None`` yields an empty
            :class:`~unigym.values.StepValues` and creates no store.
        writer/logger/recorder: the run's output stack; the runner stores them
            for consumers and closes only the recorder on :meth:`close`.
        rewind_providers: the run's checkpoint providers (the build owns the
            list and appends the runner lifecycle provider once).
        stop_when: optional sink-owned early-stop predicate.
        artifacts_dir/out_dir: output locations handed to the runner for its
            sink/output wiring consumers.

    Rewind seam (Round B B1): ``_tick`` is the
    loop counter as INSTANCE state.  The rewind controller sets it back to
    ``restored_tick + 1`` and arms a one-shot :class:`RewindBoundary`
    raise inside ``bridge.tick``; the loop catches it around
    ``sink.on_step``, restores the snapshot's iteration state (obs frame /
    command / torch RNG) and continues from the restored timeline — the
    abandoned branch's episode-end and reset chain never run.  Sinks are
    notified via the duck-typed ``on_rewind(info)`` (episode buffers open
    at the rewind mark themselves ``rewound``).
    """

    @classmethod
    def from_build(
        cls,
        cfg,
        runner_cfg: Mapping[str, object],
        env: EnvBackend,
        *,
        adapter: Adapter,
        sampler: CommandSampler | None,
        termination: TerminationGroup,
        sink: Sink,
        writer: ShardWriter,
        logger: DataCollectLogger,
        recorder: Recorder,
        replay: TraceReplay | None,
        values: ValueStore,
        rewind_providers: list[RewindStateProvider],
        stop_when: Callable[[], bool] | None,
        artifacts_dir: Path | None,
        out_dir: str | None,
        reset_on_termination: bool,
        reset_mask_fn=None,
        auto_reset: bool = True,
        adapter_joint_targets: Mapping[tuple[str, str], str] | None = None,
        action_groups: Sequence[OrderedActionGroup] | None = None,
        control_dt: float | None = None,
    ) -> SyncRunner:
        """Build the one default SyncRunner from the run's constructed resources.

        The build composition root constructs every output/rewind resource and
        passes it here; this factory owns no construction and imports no run
        module.  A run whose ``adapter_groups`` names more than one policy
        adapter fails fast: one SyncRunner is exactly one policy adapter.
        """
        declared = getattr(env, "adapter_groups", None) or {}
        if len(declared) > 1:
            raise ValueError(
                "SyncRunner v0 supports exactly one policy adapter; the run "
                f"declares {sorted(declared)} | hint: bind every action group "
                "to one composite adapter, or drive the run with ExternalRunner"
            )
        return cls(
            cfg,
            adapter,
            sampler,
            termination,
            env,
            sink,
            reset_on_termination=reset_on_termination,
            reset_mask_fn=reset_mask_fn,
            replay=replay,
            auto_reset=auto_reset,
            adapter_joint_targets=adapter_joint_targets,
            action_groups=action_groups,
            control_dt=control_dt,
            values=values,
            writer=writer,
            logger=logger,
            recorder=recorder,
            rewind_providers=rewind_providers,
            stop_when=stop_when,
            artifacts_dir=artifacts_dir,
            out_dir=out_dir,
        )

    def __init__(
        self,
        cfg,
        adapter: Adapter,
        sampler: CommandSampler | None,
        term_group: TerminationGroup,
        env: EnvBackend,
        sink: Sink | None,
        reset_on_termination: bool = False,
        reset_mask_fn=None,
        replay: TraceReplay | None = None,
        auto_reset: bool = True,
        adapter_joint_targets: Mapping[tuple[str, str], str] | None = None,
        action_groups: Sequence[OrderedActionGroup] | None = None,
        control_dt: float | None = None,
        values: ValueStore | None = None,
        writer: ShardWriter | None = None,
        logger: DataCollectLogger | None = None,
        recorder: Recorder | None = None,
        rewind_providers: list[RewindStateProvider] | None = None,
        stop_when: Callable[[], bool] | None = None,
        artifacts_dir: Path | None = None,
        out_dir: str | None = None,
    ):
        self.cfg = cfg
        self.adapter = adapter
        self.sampler = sampler
        self.term_group = term_group
        self.env = env
        self.sink = sink
        self.writer = writer
        self.logger = logger
        self.recorder = recorder
        self.replay = replay
        self.values = values
        self.rewind_providers = rewind_providers if rewind_providers is not None else []
        self.stop_when = stop_when
        self.artifacts_dir = artifacts_dir
        self.out_dir = out_dir
        self.reset_on_termination = bool(reset_on_termination)
        self.reset_mask_fn = reset_mask_fn
        self.auto_reset = bool(auto_reset)
        self.adapter_name = getattr(adapter, "_unigym_name", None) or type(adapter).__name__
        resolved_dt = control_dt if control_dt is not None else getattr(adapter, "control_dt", None)
        self.control_dt = None if resolved_dt is None else float(resolved_dt)
        self.controls = dict(getattr(env, "controls", None) or {})
        # v104.3: the build-time policies partition names exactly the
        # (articulation, joint) rows this adapter owns, with the target kind
        # each joint expects.  None = no control surface (test doubles /
        # direct construction) -> historical behavior.
        self.adapter_joint_targets = (
            None
            if adapter_joint_targets is None
            else _normalize_joint_targets(adapter_joint_targets, self.adapter_name)
        )
        # authoring projection for sinks/watchers/trace: the effective action
        # table (authored groups + backend-declared prop groups).  Additive
        # bundle data only -- never an action identity and never backend input.
        self.action_groups = None if not action_groups else tuple(action_groups)
        self._action_spec = (
            None if self.action_groups is None else OrderedActionSpec(self.action_groups)
        )
        self.total_steps = int(cfg["collect"]["steps"])
        # rewind seam: the resumable loop counter + the snapshot's
        # iteration state, both written only by the rewind controller
        self._tick = 0
        self._rewind_state: dict | None = None
        # per-tick iteration state that must survive across tick() calls
        # (the former run()-local ``cmd`` / ``obs_frame`` pair)
        self._started = False
        self._cmd = None
        self._obs_frame = None
        # episode facts: per-env reset sample/legality and the run identity
        # (stamped on the env by the run build).  Test doubles may carry no
        # env surface at all; those facts then stay empty while the
        # historical runner behavior is untouched.
        self._num_envs = int(getattr(env, "num_envs", 0) or 0)
        # per-env EPISODE-LOCAL policy step counter: frame 0 is tick 1 and the
        # tick resets to 0 on that env's reset (never the global run step).
        self._episode_step = [0] * self._num_envs
        # per-env open/closed lifecycle: an env is open until an explicit
        # terminate(reset=False); only reset(env_ids) reopens it.
        self._closed = [False] * self._num_envs
        self._reset_samples: list[dict[str, np.ndarray] | None] = [None] * self._num_envs
        self._reset_valid: list[bool | None] = [None] * self._num_envs
        self._reset_reason: list[str | None] = [None] * self._num_envs
        self.run_identity = getattr(env, "run_identity", None)
        self._outputs_closed = False

    def _notify_rewind(self, info: dict) -> None:
        """Notify the sink of a rewind; composites forward to their children."""
        fn = getattr(self.sink, "on_rewind", None)
        if callable(fn):
            fn(info)

    def _validate_targets(self, actions) -> None:
        """Validate one tick's action surface against the adapter partition.

        ``actions`` must be a sequence of self-describing
        :class:`~unigym.runtime.actions.NamedAction` entries.  Every addressed
        ``(articulation, joint)`` must be owned by this adapter, carry the
        owned target kind, and be addressed exactly once; every owned joint
        must be covered.  No controls (``adapter_joint_targets is None``)
        keeps the historical pass-through for test doubles.
        """
        partition = self.adapter_joint_targets
        if partition is None:
            return
        if isinstance(actions, (str, bytes)) or not isinstance(actions, Sequence):
            raise TypeError(
                f"adapter {self.adapter_name!r} returned "
                f"{type(actions).__name__}, expected a sequence of NamedAction"
            )
        addressed: set[tuple[str, str]] = set()
        for entry in actions:
            if not isinstance(entry, NamedAction):
                raise TypeError(
                    f"adapter {self.adapter_name!r} returned a "
                    f"{type(entry).__name__} entry; every action entry must "
                    f"be a NamedAction carrying joint-addressed values"
                )
            for joint in entry.joint_names:
                key = (entry.articulation, joint)
                expected = partition.get(key)
                if expected is None:
                    accepted = sorted(j for a, j in partition if a == entry.articulation)
                    raise ValueError(
                        f"adapter {self.adapter_name!r}: unknown action joint "
                        f"{joint!r} for articulation {entry.articulation!r}; "
                        f"accepted joints: {accepted}"
                    )
                if entry.kind != expected:
                    raise ValueError(
                        f"adapter {self.adapter_name!r}: articulation "
                        f"{entry.articulation!r} joint {joint!r} has action kind "
                        f"{entry.kind!r} but the adapter-owned target kind is "
                        f"{expected!r}; legal kinds: {list(LEGAL_ACTION_KINDS)}"
                    )
                if key in addressed:
                    raise ValueError(
                        f"adapter {self.adapter_name!r}: articulation "
                        f"{entry.articulation!r} joint {joint!r} is addressed "
                        f"more than once in one tick"
                    )
                addressed.add(key)
        missing = sorted(key for key in partition if key not in addressed)
        if missing:
            details = "; ".join(
                f"articulation {articulation!r}: joints "
                f"{[joint for a, joint in missing if a == articulation]}"
                for articulation in sorted({a for a, _ in missing})
            )
            raise ValueError(
                f"adapter {self.adapter_name!r}: adapter-owned joints are "
                f"unaddressed: {details}"
            )

    def _start(self) -> None:
        """Reset the run-scoped iteration state (cmd / obs frame)."""
        all_ids = torch.arange(self.env.num_envs, device=self.env.device)
        self._cmd = None if self.sampler is None else self.sampler.reset(all_ids)
        observations = getattr(self.env, "observations", None)
        if getattr(observations, "command", False):
            self.env.obs.set_command(self._cmd)
        self._obs_frame = None
        self._started = True
        # canonical reset tick 0: the initial spawn state is the reset sample
        # of every env's still-open episode (never recorder frame 0).
        self._record_reset_facts(all_ids.tolist())

    # ------------------------------------------------------------------ #
    # episode facts (reset / termination / timeline)
    # ------------------------------------------------------------------ #
    def _record_reset_facts(self, env_ids) -> None:
        """Capture the post-reset/pre-policy-step sample + legality per env."""
        if self._num_envs <= 0:
            return
        snapshot = self.env.obs.snapshot()
        arrays = _reset_sample_arrays(snapshot)
        outcomes = getattr(self.env, "last_reset_outcomes", None) or {}
        for raw in env_ids:
            ei = int(raw)
            sample = {key: value[ei] for key, value in arrays.items() if ei < len(value)}
            outcome = outcomes.get(ei)
            initializer_sample = getattr(outcome, "sample", None) if outcome is not None else None
            if not sample and initializer_sample is not None:
                sample = {str(k): np.asarray(v) for k, v in initializer_sample.items()}
            self._reset_samples[ei] = sample or None
            self._reset_valid[ei] = None if outcome is None else outcome.valid
            self._reset_reason[ei] = None if outcome is None else outcome.reason

    def _reset_fact(self, ei: int) -> dict:
        # reset_index is the canonical reset tick of the sample (episode
        # relative: always 0, before the first post-step frame tick 1).
        return {
            "reset_index": 0,
            "reset_sample": self._reset_samples[ei],
            "reset_valid": self._reset_valid[ei],
            "reset_reason": self._reset_reason[ei],
        }

    def _termination_facts(
        self, detail: dict[str, torch.Tensor], clock_due
    ) -> dict[int, EpisodeTermination]:
        """Per-env core terminations for this tick (term group + deadline).

        Every stamped ``step_index``/``time_s`` is EPISODE-LOCAL (frame 0 is
        tick 1), so it lines up with ``bundle["step_index"]``.
        """
        by_env: dict[int, list[Termination]] = {}

        def stamp(ei: int) -> dict:
            index = int(self._episode_step[ei])
            time_s = None if self.control_dt is None else float(index) * float(self.control_dt)
            return {"step_index": index, "time_s": time_s}

        for name, mask in detail.items():
            code = f"env.{name}"
            for ei in torch.nonzero(mask).squeeze(-1).tolist():
                by_env.setdefault(int(ei), []).append(
                    Termination(
                        outcome=EpisodeOutcome.FAILURE,
                        code=code,
                        source=TerminationSource.ENVIRONMENT,
                        **stamp(int(ei)),
                    )
                )
        # core engine horizon: a backend-owned due mask fired.
        due = getattr(clock_due, "tolist", lambda: [])()
        for ei in due:
            by_env.setdefault(int(ei), []).append(
                Termination(
                    outcome=EpisodeOutcome.DEADLINE,
                    code="runtime.episode_horizon",
                    source=TerminationSource.RUNTIME,
                    **stamp(int(ei)),
                )
            )
        return {
            ei: EpisodeTermination.from_terminations(terms) for ei, terms in by_env.items() if terms
        }

    def _drain_sink_terminations(self) -> dict[int, Termination]:
        """Validate and stamp this tick's sink terminal facts.

        A :class:`~unigym.sink.TerminalSink` requests per-env episode ends
        through ``drain_terminations`` after ``on_step`` returns.  The runner
        owns the boundary: it rejects malformed returns, non-custom provenance
        and any stamp that does not match the episode-local clock before the
        bundle or the due mask is touched.  Sink terminals are core
        ``Termination`` facts stamped like the core termination facts (frame 0
        is tick 1), never the global run tick.  The canonical ``time_s`` is the
        tick's float32 ``step_index * policy_dt`` (the same value as
        ``bundle["time_s"]``); the tolerance only absorbs float32 rounding.
        """
        drain = getattr(self.sink, "drain_terminations", None)
        if not callable(drain):
            return {}
        drained = drain()
        if not isinstance(drained, Mapping):
            raise TypeError(
                f"sink.drain_terminations returned {type(drained).__name__}, "
                f"expected a Mapping[int, Termination]"
            )
        stamped: dict[int, Termination] = {}
        for raw_env_id, termination in drained.items():
            if isinstance(raw_env_id, bool):
                raise TypeError(
                    f"sink.drain_terminations env id {raw_env_id!r} is a bool; "
                    f"expected an integer in [0, {self._num_envs})"
                )
            try:
                env_id = operator.index(raw_env_id)
            except TypeError as err:
                raise TypeError(
                    f"sink.drain_terminations env id {raw_env_id!r} is not an "
                    f"integer; expected a key in [0, {self._num_envs})"
                ) from err
            if env_id < 0 or env_id >= self._num_envs:
                raise ValueError(
                    f"sink.drain_terminations env id {env_id!r} is outside "
                    f"[0, {self._num_envs})"
                )
            stamped[env_id] = self._stamp_custom_termination(
                env_id, termination, what="sink.drain_terminations"
            )
        return stamped

    def _stamp_custom_termination(
        self, env_id: int, termination: object, *, what: str
    ) -> Termination:
        """Validate one custom fact and stamp its canonical episode-local clock.

        ``what`` names the boundary in every error (the sink drain and the
        explicit ``terminate`` mapping share this single judgment).
        """
        if not isinstance(termination, Termination):
            raise TypeError(
                f"{what}[{env_id}] is " f"{type(termination).__name__}, expected a Termination"
            )
        if termination.source is not TerminationSource.CUSTOM:
            raise ValueError(
                f"{what}[{env_id}] source is "
                f"{termination.source.value!r}; a sink terminal must use "
                f"TerminationSource.CUSTOM"
            )
        if not termination.code.startswith("custom."):
            raise ValueError(
                f"{what}[{env_id}] code " f"{termination.code!r} must be namespaced 'custom.<name>'"
            )
        canonical_index = int(self._episode_step[env_id])
        if termination.step_index is None:
            step_index = canonical_index
        elif termination.step_index != canonical_index:
            raise ValueError(
                f"{what}[{env_id}] step_index "
                f"{termination.step_index!r} is not the episode-local step "
                f"{canonical_index}; a sink terminal is stamped with the "
                f"episode step, never the global run tick"
            )
        else:
            step_index = termination.step_index
        canonical_time = (
            None
            if self.control_dt is None
            else float(torch.tensor(canonical_index, dtype=torch.float32) * float(self.control_dt))
        )
        if termination.time_s is None:
            time_s = canonical_time
        elif canonical_time is None:
            time_s = termination.time_s
        elif not math.isclose(termination.time_s, canonical_time, rel_tol=1e-6, abs_tol=1e-6):
            raise ValueError(
                f"{what}[{env_id}] time_s "
                f"{termination.time_s!r} is not the episode-local time "
                f"{canonical_time!r}"
            )
        else:
            time_s = termination.time_s
        return replace(termination, step_index=step_index, time_s=time_s)

    # ------------------------------------------------------------------ #
    # explicit lifecycle: terminate / reset / reset notification
    # ------------------------------------------------------------------ #
    def _normalize_env_ids(self, env_ids, *, what: str, allow_empty: bool) -> list[int]:
        """Normalize one explicit env-id argument to sorted unique ints.

        Rejects bools, non-integers, duplicate ids and ids outside
        ``[0, num_envs)`` before any state changes.
        """
        if isinstance(env_ids, torch.Tensor):
            if env_ids.ndim != 1:
                raise TypeError(
                    f"{what} must be a 1-D int tensor, got shape {tuple(env_ids.shape)}"
                )
            raw = env_ids.tolist()
        elif isinstance(env_ids, bool):
            raise TypeError(f"{what} must be an int or a 1-D sequence of ints, got a bool")
        elif isinstance(env_ids, int):
            raw = [env_ids]
        elif isinstance(env_ids, Sequence) and not isinstance(env_ids, (str, bytes)):
            raw = list(env_ids)
        else:
            raise TypeError(
                f"{what} must be an int or a 1-D sequence of ints, " f"got {type(env_ids).__name__}"
            )
        ids: list[int] = []
        for raw_id in raw:
            if isinstance(raw_id, bool):
                raise TypeError(f"{what} contains a bool id {raw_id!r}; expected ints")
            try:
                env_id = operator.index(raw_id)
            except TypeError as err:
                raise TypeError(
                    f"{what} id {raw_id!r} is not an integer; expected a key in "
                    f"[0, {self._num_envs})"
                ) from err
            if env_id < 0 or env_id >= self._num_envs:
                raise ValueError(f"{what} id {env_id!r} is outside [0, {self._num_envs})")
            ids.append(env_id)
        if not allow_empty and not ids:
            raise ValueError(f"{what} must name at least one env")
        duplicates = sorted({env_id for env_id in ids if ids.count(env_id) > 1})
        if duplicates:
            raise ValueError(
                f"{what} contains duplicate env ids {duplicates}; each env is named once"
            )
        return sorted(ids)

    def _normalize_terminations(
        self, terminations: object, env_ids: Sequence[int]
    ) -> dict[int, Termination]:
        """Validate the exact ``env_id -> Termination`` mapping of a terminate."""
        if not isinstance(terminations, Mapping):
            raise TypeError(
                f"terminate terminations must be a Mapping[int, Termination], "
                f"got {type(terminations).__name__}"
            )
        facts: dict[int, Termination] = {}
        for raw_env_id, termination in terminations.items():
            if isinstance(raw_env_id, bool):
                raise TypeError(
                    f"terminate terminations env id {raw_env_id!r} is a bool; "
                    f"expected an integer in [0, {self._num_envs})"
                )
            try:
                env_id = operator.index(raw_env_id)
            except TypeError as err:
                raise TypeError(
                    f"terminate terminations env id {raw_env_id!r} is not an "
                    f"integer; expected a key in [0, {self._num_envs})"
                ) from err
            if env_id < 0 or env_id >= self._num_envs:
                raise ValueError(
                    f"terminate terminations env id {env_id!r} is outside " f"[0, {self._num_envs})"
                )
            facts[env_id] = self._stamp_custom_termination(
                env_id, termination, what="terminate terminations"
            )
        requested = set(env_ids)
        missing = sorted(requested - set(facts))
        extra = sorted(set(facts) - requested)
        if missing or extra:
            raise ValueError(
                f"terminate terminations keys must match env_ids exactly: "
                f"missing {missing}, unexpected {extra}"
            )
        return facts

    def _reset_aware(self) -> bool:
        """True when the bound sink accepts the reset notification."""
        declared = getattr(self.sink, "reset_aware", None)
        if isinstance(declared, bool):
            return declared
        return callable(getattr(self.sink, "on_reset", None))

    def _notify_reset(self, due: torch.Tensor) -> None:
        """Call ``ResetAwareSink.on_reset`` after a real reset chain."""
        fn = getattr(self.sink, "on_reset", None)
        if callable(fn):
            fn(due.tolist())

    def _make_view(self, record, obs_snapshot) -> EnvView:
        """Build the tick's one read-only boundary view for these facts."""
        env = self.env

        def _query_factory():
            try:
                return env.query
            except AttributeError as exc:
                raise NotImplementedError(
                    f"backend {type(env).__name__!r} has no runtime query"
                ) from exc

        return EnvView(
            record=record,
            obs=obs_snapshot,
            env_id=None,
            num_envs=self._num_envs,
            device=env.device,
            backend=str(getattr(env, "_backend_label", None) or type(env).__name__),
            query_factory=_query_factory,
            articulations=getattr(env, "articulations", None) or {},
            controls=getattr(env, "controls", None) or {},
        )

    def _reset_chain(self, due: torch.Tensor, *, reset_sampler: bool = True) -> None:
        """Run the fixed reset chain, reopen the ids and notify the sink."""
        env = self.env
        env.reset_envs(due)
        self.adapter.on_reset(due)
        if self.sampler is not None and reset_sampler:
            self._cmd = self.sampler.reset(due)
        observations = getattr(env, "observations", None)
        if getattr(observations, "command", False):
            env.obs.set_command(self._cmd)
        if getattr(observations, "prev_action", False):
            env.obs.set_prev_action(None)
        for raw in due.tolist():
            env_id = int(raw)
            self._episode_step[env_id] = 0
            self._closed[env_id] = False
        self._record_reset_facts(due.tolist())
        self._notify_reset(due)

    def _effective_command(self, cmd):
        """The archived command: sampler output or the adapter's self-command."""
        if cmd is None and bool(getattr(self.adapter, "generates_command", False)):
            return self.adapter.last_command
        return cmd

    def _close_boundary(self, view: EnvView, bundle: dict) -> None:
        """Close the tick's one boundary view and clear its bundle visibility."""
        view.close()
        if "view" in bundle:
            bundle["view"] = None
        if "step" in bundle:
            bundle["step"] = None
        if "final_step" in bundle:
            bundle["final_step"] = None

    def _end_episodes(
        self,
        due: torch.Tensor,
        bundle: dict,
        *,
        reset: bool,
        mark_closed: bool,
    ) -> None:
        """The one episode-end boundary shared by ``tick`` and ``terminate``.

        Records the ending episode facts, builds the final context, runs the
        sink/sampler episode-end callbacks, then either closes the boundary
        view and runs the reset chain (``reset=True``) or, for an explicit
        closed end, marks the ids closed.  ``on_episode_end`` sees the live
        view; ``env.reset_envs`` never runs with an open view.  ``tick`` with
        ``auto_reset=False`` keeps the historical open state.
        """
        if due.numel() == 0:
            return
        bundle["reset_facts"] = {int(ei): self._reset_fact(int(ei)) for ei in due.tolist()}
        bundle["final_step"] = EnvStepContext(
            view=bundle["view"],
            values=_value_snapshot(self.values),
            t=bundle["t"],
            step_index=bundle["step_index"],
            time_s=bundle["time_s"],
            cmd=bundle["cmd"],
            reset_state=bundle["reset_state"],
        )
        self.sink.on_episode_end(due, bundle)
        if self.sampler is not None:
            on_episode_end = getattr(self.sampler, "on_episode_end", None)
            if callable(on_episode_end):
                results = bundle.get("episode_results") or {}
                on_episode_end(due, MappingProxyType(dict(results)))
        if reset:
            self._close_boundary(bundle["view"], bundle)
            self._reset_chain(due)
        elif mark_closed:
            for raw in due.tolist():
                self._closed[int(raw)] = True

    @property
    def ticks_done(self) -> int:
        """Policy ticks completed so far (rewind jumps included)."""
        return int(self._tick)

    def tick(self, actions_override=None) -> StepResult:
        """Advance exactly one policy tick; returns its :class:`StepResult`.

        ``actions_override`` is the additive external-driver hook:
        when it is a ``Sequence[NamedAction]`` the adapter forward and its
        postprocess are skipped and the provided actions go straight to
        ``env.step``.  Every other line (obs refresh, termination, sink
        callbacks, reset chain, RNG order) is shared verbatim with the
        adapter-driven path; ``None`` reproduces that path exactly.
        """
        if not self._started:
            self._start()
        closed_ids = [env_id for env_id, closed in enumerate(self._closed) if closed]
        if closed_ids:
            raise RuntimeError(
                f"cannot tick: env ids {closed_ids} are closed; call "
                f"reset({closed_ids}) to start a new episode before stepping"
            )
        adapter, sampler, env = self.adapter, self.sampler, self.env
        device = env.device
        policy_dt = self.control_dt
        cmd = self._cmd
        obs_frame = self._obs_frame

        t = int(self._tick)
        if actions_override is None:
            # 1) policy forward (history-managing adapters use their internal
            # history; the first step has zero history)
            # replay obs mode: the recorded policy frame feeds act (§7.2)
            if self.replay is not None:
                injected = self.replay.obs_for(t, obs_frame)
                if injected is not None:
                    obs_frame = injected
            raw = adapter.act(obs_frame)
            # replay action mode: recorded raw replaces the adapter output
            # BEFORE postprocess (§7.2 injection point; None = pre-roll,
            # the live action runs)
            if self.replay is not None:
                injected_raw = self.replay.raw_for(t, raw)
                if injected_raw is not None:
                    raw = injected_raw
            # 2) action -> self-describing sequence[NamedAction] (by identity)
            targets = adapter.postprocess_action(raw)
        else:
            # external driver: no policy forward, no postprocess
            raw = None
            targets = actions_override
        # 3) action validation: exactly the adapter's owned control groups
        # (build-time controls[] partition) and each entry's kind must match
        # the group's configured target.
        self._validate_targets(targets)
        # 3b) authoring projection for consumers: one value row per effective
        # group, in group-joint order.  Absent table -> None (no projection).
        group_values = (
            None if self._action_spec is None else self._action_spec.project_groups(targets)
        )
        # 4) physics (interval DR events applied internally)
        step = env.step(targets, raw_action=raw, cmd=cmd)
        # episode-local clock: every env advances one policy tick in its OWN
        # episode; a reset below returns that env to tick 0.
        for i in range(self._num_envs):
            self._episode_step[i] += 1
        # 5) command resample (self-commanding adapter: cmd stays None)
        if sampler is not None:
            if policy_dt is None:
                raise RuntimeError(
                    f"adapter {self.adapter_name!r} declares no control_dt and no "
                    f"policy binding sets one; the command clock needs an "
                    f"explicit policy period"
                )
            cmd = sampler.update(policy_dt, cmd)
        # 5b) command/prev_action injection AFTER the sampler update: the
        # observation always carries the post-sampler command, never the
        # pre-step value.
        observations = getattr(env, "observations", None)
        if getattr(observations, "command", False):
            env.obs.set_command(cmd)
        if getattr(observations, "prev_action", False):
            env.obs.set_prev_action(raw)
        obs_snapshot = env.obs.snapshot()
        if self.values is not None:
            env.obs.publish_values(self.values.publisher("observation"))
        # 6) obs frame (embeds this step's action, rolling history)
        obs_frame = adapter.compute_obs(obs_snapshot, env)
        # dataset-facing frame (default returns obs_frame itself: the
        # recorded "obs" stays the policy frame unless an adapter
        # overrides compute_obs_collect)
        obs_collect = adapter.compute_obs_collect(obs_frame, obs_snapshot, env)
        # effective recorded/language command: sampler output, or the
        # adapter's self-generated cascade command (available after act)
        eff_cmd = self._effective_command(cmd)
        # unified live termination boundary (post-step/pre-reset; pure tensor
        # ops, no RNG consumption).  The runner builds ONE read-only boundary
        # view per tick, uses it for the termination check and hands that same
        # view to the sink.  It stays valid through on_step/on_episode_end; the
        # shared end helper closes it before the reset chain, and the finally
        # closes any non-reset path before on_step_end.
        record = step.record

        view = self._make_view(record, obs_snapshot)
        due = step.reset_env_ids
        bundle: dict = {}
        try:
            eval_ctx = EvalContext(env=view, t=t)
            detail = self.term_group.check_detail(eval_ctx)
            terminated = self.term_group.combine(detail)
            if terminated is None:
                terminated = torch.zeros(
                    eval_ctx.num_envs, dtype=torch.bool, device=eval_ctx.env.device
                )
            alive = (~terminated) & torch.isfinite(obs_frame).all(dim=-1)
            term_metrics = {
                "terminated": float(terminated.float().mean()),
                "fallen": float(terminated.float().mean()),
            }
            if len(self.term_group) > 1:
                for k, m in detail.items():
                    term_metrics[f"term_{k}"] = float(m.float().mean())
            # structured per-env terminations for this tick (term-group
            # reasons + the core engine horizon).  Core-neutral
            # outcome/source vocabulary; no Gym language here.
            terminations = self._termination_facts(detail, step.reset_env_ids)
            step_index = torch.tensor(self._episode_step, dtype=torch.int64, device=device)
            time_s = (
                None
                if self.control_dt is None
                else step_index.to(torch.float32) * float(self.control_dt)
            )
            reset_state = {
                int(ei): {
                    "reset_index": 0,
                    "reset_valid": self._reset_valid[ei],
                    "reset_reason": self._reset_reason[ei],
                }
                for ei in range(self._num_envs)
            }
            # the tick context is a boundary snapshot: sink publications during
            # on_step are deliberately absent from it and present in final_step.
            step_ctx = EnvStepContext(
                view=view,
                values=_value_snapshot(self.values),
                t=t,
                step_index=step_index,
                time_s=time_s,
                cmd=eff_cmd,
                reset_state=reset_state,
            )
            bundle = {
                "t": t,
                "raw": raw,
                "targets": targets,
                "obs": obs_snapshot,
                "obs_frame": obs_frame,
                "obs_collect": obs_collect,
                "record": record,
                "cmd": eff_cmd,
                "action_group_values": group_values,
                "terminated": terminated,
                "alive": alive,
                "term_metrics": term_metrics,
                "terminations": terminations,
                "step_index": step_index,
                "time_s": time_s,
                "reset_state": reset_state,
                "run_identity": self.run_identity,
                "view": view,
                "step": step_ctx,
            }
            try:
                self.sink.on_step(t, bundle)
            except RewindBoundary as rb:
                # rewind boundary (Round B B1): close the boundary view FIRST,
                # then drop the rest of this iteration (episode-end + reset
                # chain + step-end belong to the abandoned timeline branch),
                # adopt the snapshot's iteration state and continue from the
                # restored tick.
                view.close()
                bundle["view"] = None
                self._tick = int(rb.next_tick)
                st, self._rewind_state = self._rewind_state, None
                if st is not None:
                    obs_frame = st.get("obs_frame")
                    cmd = st.get("cmd")
                self._obs_frame = obs_frame
                self._cmd = cmd
                self._notify_rewind(dict(getattr(rb, "info", {}) or {}))
                return StepResult(
                    t=t,
                    obs=obs_snapshot,
                    record=record,
                    reset_env_ids=torch.zeros(0, dtype=torch.int64, device=device),
                    terminated=terminated,
                )
            # sink terminal drain: only after on_step returned (a RewindBoundary
            # or any other on_step failure owns the abandoned branch and never
            # drains).  Validation/stamping happens before runner state changes.
            sink_terminations = self._drain_sink_terminations()
            if sink_terminations and not self.auto_reset:
                raise RuntimeError(
                    f"sink.drain_terminations requested terminal env ids "
                    f"{sorted(sink_terminations)} but this runner has "
                    f"auto_reset=False; a sink terminal end requires the reset "
                    f"chain. Enable auto_reset or do not terminate envs."
                )
            if sink_terminations:
                merged = dict(bundle["terminations"])
                for env_id, termination in sink_terminations.items():
                    existing = merged.get(env_id)
                    terms = (termination,) if existing is None else (*existing.all, termination)
                    merged[env_id] = EpisodeTermination.from_terminations(terms)
                bundle["terminations"] = merged
                sink_due = torch.tensor(sorted(sink_terminations), dtype=torch.int64, device=device)
                due = torch.unique(torch.cat([due.to(torch.int64), sink_due]))
            self._tick = t + 1
            # reset policy: backend due | (terminated | custom mask)
            added = None
            if self.reset_mask_fn is not None:
                added = torch.as_tensor(
                    self.reset_mask_fn(bundle), dtype=torch.int64, device=device
                )
            elif self.reset_on_termination:
                added = torch.nonzero(terminated).squeeze(-1).to(torch.int64)
            if added is not None and added.numel() > 0:
                due = torch.unique(torch.cat([due.to(torch.int64), added]))
            self._end_episodes(
                due,
                bundle,
                reset=self.auto_reset,
                mark_closed=False,
            )
            if due.numel() > 0 and self.auto_reset:
                cmd = self._cmd
        finally:
            # the tick's ONE boundary view: valid through on_step and
            # on_episode_end, closed before the reset chain and on_step_end.
            self._close_boundary(view, bundle)

        self.sink.on_step_end(t, bundle)
        self._obs_frame = obs_frame
        self._cmd = cmd
        return StepResult(
            t=t, obs=obs_snapshot, record=record, reset_env_ids=due, terminated=terminated
        )

    def run(self, stop_when: Callable[[], bool] | None = None) -> dict:
        """Run the rollout; returns the sink's summary dict.

        Args:
            stop_when: optional predicate checked at the top of every step;
                when True the loop ends early and the normal ``on_run_end``
                teardown runs (a sink-owned early-stop decision).
                Default None reproduces the fixed-length rollout bitwise.
        """
        self._start()
        while int(self._tick) < self.total_steps:
            if stop_when is not None and stop_when():
                break
            # declared-exhaustion stop: an adapter may expose
            # actions_exhausted() when it serves a finite action stream
            # (shard playback) -- the run ends HONESTLY when the actions
            # run dry: no hold-last, the normal on_run_end teardown runs
            exhausted = getattr(self.adapter, "actions_exhausted", None)
            if callable(exhausted) and exhausted():
                break
            if self.replay is not None and not self.replay.has_tick(int(self._tick)):
                break  # trace exhausted (§7.3: stop)
            self.tick()

        return self.sink.on_run_end()

    def terminate(
        self,
        env_ids: int | Sequence[int] | torch.Tensor,
        terminations: Mapping[int, Termination],
        *,
        reset: bool,
    ) -> StepResult:
        """End the named open episodes through the tick's episode-end boundary.

        Args:
            env_ids: One integer or a 1-D sequence/tensor of open env ids.
            terminations: Exactly one core ``Termination`` per requested env.
                Every fact must use ``TerminationSource.CUSTOM``, a
                ``custom.*`` code and either no stamp or the canonical
                episode-local stamp.
            reset: Required.  ``True`` runs the existing reset chain, reopens
                the ids and notifies a reset-aware sink.  ``False`` leaves the
                ids closed until an explicit ``reset(env_ids)``; it requires a
                sink with ``on_reset`` and never silently starts a new episode.

        Returns:
            The boundary ``StepResult`` for the ended episodes.  No policy
            tick is consumed and ``ticks_done`` does not advance.
        """
        if not isinstance(reset, bool):
            raise TypeError(f"terminate reset must be a bool, got {reset!r}")
        if not reset and not self._reset_aware():
            sink_name = type(self.sink).__name__ if self.sink is not None else "None"
            raise RuntimeError(
                f"terminate(..., reset=False) requires a ResetAwareSink with a "
                f"callable on_reset; sink {sink_name} does not declare it | "
                f"hint: implement on_reset or call terminate(..., reset=True)"
            )
        ids = self._normalize_env_ids(env_ids, what="terminate env_ids", allow_empty=False)
        facts = self._normalize_terminations(terminations, ids)
        closed_ids = [env_id for env_id in ids if self._closed[env_id]]
        if closed_ids:
            raise ValueError(
                f"terminate env ids {closed_ids} are already closed; "
                f"call reset({closed_ids}) before terminating them again"
            )
        if not self._started:
            self._start()
        env = self.env
        device = env.device
        due = torch.tensor(ids, dtype=torch.int64, device=device)
        record = env.record()
        obs_snapshot = env.obs.snapshot()
        view = self._make_view(record, obs_snapshot)
        step_index = torch.tensor(self._episode_step, dtype=torch.int64, device=device)
        time_s = (
            None
            if self.control_dt is None
            else step_index.to(torch.float32) * float(self.control_dt)
        )
        reset_state = {
            env_id: {
                "reset_index": 0,
                "reset_valid": self._reset_valid[env_id],
                "reset_reason": self._reset_reason[env_id],
            }
            for env_id in range(self._num_envs)
        }
        terminated = torch.zeros(self._num_envs, dtype=torch.bool, device=device)
        terminated[due] = True
        terminations_bundle = {
            env_id: EpisodeTermination.from_terminations((facts[env_id],)) for env_id in ids
        }
        t = max(int(self._tick) - 1, 0)
        eff_cmd = self._effective_command(self._cmd)
        bundle: dict = {
            "t": t,
            "raw": None,
            "targets": None,
            "obs": obs_snapshot,
            "obs_frame": self._obs_frame,
            "obs_collect": None,
            "record": record,
            "cmd": eff_cmd,
            "action_group_values": None,
            "terminated": terminated,
            "alive": ~terminated,
            "term_metrics": {
                "terminated": float(terminated.float().mean()),
                "fallen": float(terminated.float().mean()),
            },
            "terminations": terminations_bundle,
            "step_index": step_index,
            "time_s": time_s,
            "reset_state": reset_state,
            "run_identity": self.run_identity,
            "view": view,
            "step": EnvStepContext(
                view=view,
                values=_value_snapshot(self.values),
                t=t,
                step_index=step_index,
                time_s=time_s,
                cmd=eff_cmd,
                reset_state=reset_state,
            ),
        }
        try:
            self._end_episodes(
                due,
                bundle,
                reset=reset,
                mark_closed=not reset,
            )
        finally:
            self._close_boundary(view, bundle)
        return StepResult(
            t=t,
            obs=obs_snapshot,
            record=record,
            reset_env_ids=due,
            terminated=terminated,
        )

    def reset(self, env_ids=None) -> StepResult:
        """Explicitly reset the named/all envs and start fresh episodes.

        ``env_ids=None`` resets every env.  This is the protocol's external
        reset entry point; the collect loop never calls it.  A pre-start reset
        is the initial start.  Resetting is legal for an open or a closed env:
        it runs the same reset chain, reopens the ids and records the new
        episode facts.  It never finalizes an episode; the returned StepResult
        has the post-reset observation/record because no policy tick ran.
        """
        env = self.env
        fresh = not self._started
        if env_ids is None:
            ids = list(range(int(env.num_envs)))
        else:
            ids = self._normalize_env_ids(env_ids, what="reset env_ids", allow_empty=True)
        if fresh:
            self._start()
        device = env.device
        due = torch.tensor(ids, dtype=torch.int64, device=device)
        if due.numel() > 0:
            self._reset_chain(due, reset_sampler=not (fresh and env_ids is None))
        return StepResult(
            t=int(self._tick),
            obs=env.obs.snapshot(),
            record=env.record(),
            reset_env_ids=due,
            terminated=None,
        )

    def close(self) -> None:
        """Close the runner-owned recorder idempotently.

        The env is borrowed and stays open; writer finalization belongs to
        ``CollectSink.on_run_end`` and deliberately never happens here.
        """
        if self._outputs_closed:
            return
        self._outputs_closed = True
        close = getattr(self.recorder, "close", None)
        if callable(close):
            close()
