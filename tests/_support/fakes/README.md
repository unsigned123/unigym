# tests/_support/fakes

Test doubles for external boundaries that cannot be exercised with real core
objects. This directory is not collected and contains no tests.

## Manifest

| Module | Protocol / boundary | Reset semantics |
| --- | --- | --- |
| `backend_contract.py` | `unigym.backend_contract.Backend` — the neutral engine-access boundary (explicit typed reads/writes, step/on_reset/close plus descriptors) | one `FakeSceneBackend` per test; `step` integrates the held actuator target and advances `step_count`/`contact_cache_epoch`, `on_reset` clears the transient epoch and stale flags without moving `q`/root arrays or the step count, `close` is idempotent; construction rejects the camera/contact/jacobian/geometry/model-edit/native capabilities it does not implement |
| `closing.py` | close-only manager/prop boundary for lifecycle fault injection | stateful counters; `RecordingClose` counts successful close calls, `FailingClose` raises on every close call |
| `command_sampler.py` | `unigym.commands.base.CommandSampler` — the custom sampler factory seam | `RecordingSampler` stores its factory parameters, records `bind_values` / `on_episode_end` calls verbatim; `ClosedLoopValueSampler` binds a `ValueView`, records the value observed by each `update` and the command that tick used, and turns the observed value into the next command |
| `external_sink.py` | public `unigym.sink.Sink` plus the `SinkConfig` factory/context boundary (four callbacks, optional `stop_when` / terminal `drain_terminations`, bridge metrics feed); `ExternalSink` / `make_external_sink` are the stateful real-run double and its importable factory; `ViewProbeSink` records the per-tick bundle and can inject a callback failure to prove boundary-view lifetime; `TerminalDrainSink` returns a fixed drain payload, `ScriptedTerminalSink` drains one queued payload per tick and records the episode-end stream, `TerminalRequestSink` / `make_terminal_request_sink` request one real-run terminal on a configured tick and record per-tick episode facts, `ValuePublishingSink` / `make_value_publishing_sink` publish one level value per tick through `SinkContext.values` (CPU-only) and record the publication log, and `NonCallableDrainSink` declares a non-callable terminal capability | construct one fresh instance per test; `RecordingSink.calls`, `StopPollingSink.polls`, `TerminalDrainSink.drain_calls`, `ScriptedTerminalSink` queues/counters/bundles, `TerminalRequestSink` counters/lists, `ValuePublishingSink` publication log, `ViewProbeSink` bundles and `ExternalSink` counters are the only state; no reset method and no shared state |
| `step_clock.py` | the bridge/metrics step-clock capability (`step_dt` plus optional `decimation`) | stateless; `StepClockEnv` carries only the configured period/decimation, never physics or observation state |

Every Python module in this directory (except the package marker) must appear
in the manifest table; `tests/meta/test_stub_policy.py` enforces this.

## `backend_contract.py` — `FakeSceneBackend`

Purpose: prove the neutral `Backend` contract and the conformance layer without
MuJoCo, IsaacLab, MJWarp, assets, network, subprocesses or a GPU.

Boundary: one articulation `arm` with joints `shoulder`/`elbow`, one rigid prop
and one jointed prop. It implements the typed joint/root/body/site/COM reads,
the joint/root/actuator writes and the `step`/`on_reset`/`close` lifecycle. It
does not implement camera, contact, jacobian, geometry or model-edit
capabilities, so a capabilities object that turns any of them on is rejected at
construction rather than silently half-supported.

Behavior:

- `step(steps)` advances the held actuator target and `step_count` without
  resetting; `on_reset(env_ids)` clears transient targets/flags only.
- `close()` is idempotent.

Limitations (deliberate, no production seam is added for them):

- no physics, integration, contacts, feet, termination or episode bookkeeping;
- no cameras, depth, events, recorder or snapshots;
- one articulation, CPU only, fixed identity joint order.

One fake per external boundary: do not add per-test fakes, a fake hierarchy or
a configurable universal fake. Add a new manifest row only when a new external
boundary appears.
