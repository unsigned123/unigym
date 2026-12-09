# External component contract

External packs may register in-process component factories.  A component is a
phase-ordered runtime unit driven by the one core `ComponentRunner`; a pack
ships a `ComponentSpec`, not a second runner, backend, output stack or engine
clock.  The authoritative implementation is `unigym.components` plus
`unigym.packs.loader`.

## Scope

In scope:

- a process-global `ComponentSpec` factory registry gated by
  `PackFace.COMPONENT` during `ACTIVATE`;
- a frozen build context and a namespaced value-write scope;
- one build-time `configure_backend(build)` callback per spec, run before the
  neutral backend is constructed;
- dependency ordering through `requires`, with the historical priority/tie
  order preserved when no dependencies exist;
- manifest `providers` items with `kind: component` and dynamic registration
  through `unigym.pack_api.register_component`;
- run-config selection by component name or registered component profile;
- a read-only external `on_terminate(ctx, env_ids, reason)` notification on the
  explicit terminate boundary.

Out of scope:

- dynamic unload, hot swap or process isolation;
- custom tick phases or replacement of a core component;
- external output resources; core collect output remains the only record
  writer and the output `TerminateNotice` finalization stays core-owned;
- `on_tick_override`, `due_requests` and a component-level `stop_when`; these
  removed control-flow hooks are rejected at the build boundary;
- a general pack dependency resolver.

## `ComponentSpec`

```python
@dataclass(frozen=True, slots=True)
class ComponentSpec:
    pack: str
    name: str
    phase: ComponentPhase          # "before_step" | "after_step"
    priority: int                  # signed; higher runs earlier
    factory: ComponentFactory      # Callable[[ComponentBuildContext], Component]
    configure_backend: ConfigureBackend | None = None
    requires: tuple[str, ...] = ()
    api: int = COMPONENT_API       # 2
    requires_unigym: str | None = None
    may_request_terminal: bool = False
    may_request_reset: bool = False
    may_request_stop: bool = False
```

Construction fails fast with `ComponentRegistrationError` for a malformed pack,
name, phase, priority, dependency tuple, non-callable factory, non-callable
`configure_backend` or non-bool request capability.  `api` must equal
`COMPONENT_API` (2); a v1 spec is rejected without an alias.  `requires_unigym`
must use the restricted grammar below.  Both version mismatches raise
`ComponentVersionError`.

Names are always namespaced:

```text
<pack>.<local>
<local> = [a-z][a-z0-9_]*(?:\.[a-z][a-z0-9_]*)*
```

The first segment is exactly the declaring pack.  External names may not use
`:`, and core names (`action`, `observation`, `reset`, `condition`,
`output:collect`, `output:bridge`, `action:command`, `action:observation`) are
reserved.  One factory object owns exactly one name.

## Restricted `requires.unigym`

A manifest or spec may declare a dependency-free range:

```text
range      := clause ("," clause)*
clause     := (">=" | ">" | "<=" | "<" | "==") dotted-int
dotted-int := [0-9]+ ("." [0-9]+)*
```

Dotted integers compare numerically segment by segment; a missing segment is
zero.  An unsupported operator, empty clause or malformed version is a
`ComponentVersionError` (never a silent pass).  A failed check names the
pack/component, required range, actual version and failing clause.  The running
version comes from `importlib.metadata.version("unigym")`.

A manifest `requires.unigym` is checked during activation before the pack
entrypoint is imported.  A spec `requires_unigym` is checked immediately before
registration.  The module is standard-library only; no `packaging` dependency
is added.

## `ComponentBuildContext` and value scope

The factory is called exactly once per selected component per build with a
frozen context:

```python
@dataclass(frozen=True, slots=True)
class ComponentBuildContext:
    pack: str
    name: str
    num_envs: int
    device: torch.device
    policy_dt: float
    options: Mapping[str, JsonValue]   # deep-frozen JSON
    values: ComponentValueScope
    requests: ControlRequestChannel    # permanently bound, spec-authorized
    output_dir: str | None             # None for external runs
    run_dir: str | None                # optional caller writable root
```

It carries no live backend, run, writer, logger or metadata bag.  `options` is
selected by the run config or component profile; component metadata never lives
in YAML.  `requests` is the component's typed request face.  `output_dir` is
the core collect directory (always `None` for an external run); `run_dir` is an
optional caller-provided writable root.  Components may write ordinary files
under these paths, by convention under `run_dir/component/<name>/`; there is no
artifact API or sandbox.  Components must not rewrite collect-owned files and
must not write after `on_close`.

`ComponentValueScope` is the only sanctioned external write face.  It exposes
`publish`, `emit` and `clear` over local names and prefixes every write with
`component/<component-name>/`.  Local names are slash-separated lowercase snake
paths and may not claim the core `action`, `obs`, `runtime` or `condition`
roots.  The scope has no read face; reads use the shared
`RunnerContext.value_store`.  This is a correctness fence for trusted
in-process code, not a sandbox.

## Build-time backend configuration

A spec may declare one build-time callback:

```python
ConfigureBackend = Callable[[BackendConfigurator], None]
```

The core resolves the selected specs, then runs each selected external
component's `configure_backend` exactly once at `ASSEMBLE`, before
`BACKEND_BUILD` and before any engine/scene allocation.  Selection order is the
invocation order; runtime `priority`/`requires` do not reorder this
configuration pass.  Core built-in names are skipped.  The callback must return
`None`; a non-`None` return, an exception or a malformed request aborts the
build with `ConfigError` naming the config path and component, and later
callbacks do not run.

`BackendConfigurator` is the complete and only face a callback receives:

```python
class BackendConfigurator(Protocol):
    pack: str
    name: str
    num_envs: int
    device: torch.device
    policy_dt: float
    options: Mapping[str, JsonValue]   # deep-frozen selection options

    def request_contact_capture(
        self,
        *,
        body_info: bool = False,
        point_info: bool = False,
        point_detail: bool = False,
        bodies: Sequence[str] = (),
        max_points: int | None = None,
    ) -> None: ...
```

It exposes no backend, scene, value store, runner, writer, logger, action
writer, control channel, env ids or output/run path.  The per-component face is
sealed after its callback returns; a retained reference raises `RuntimeError`
on any later request.  This is a correctness fence for trusted in-process pack
code, not a sandbox.

Delivered request family is contact capture.  Requests are merged into one
superset (a component must consume the raw record defensively and filter
locally; it may not assume it is the only consumer):

| Knob | Merge rule |
| --- | --- |
| `body_info` | logical OR |
| `point_info` | logical OR |
| `point_detail` | logical OR (requires `point_info`) |
| `bodies` | ordered union, duplicate-free; an empty `bodies` in any request means all scene bodies |
| `max_points` | `None` if any point request is `None`, else the maximum |
| `body_match` | fixed `"any"` in this slice; consumers filter both-sides locally |

Each callback request is first validated as a standalone
`BackendContactConfig` (`body_match="any"`), then the aggregate is validated
again.  Requested contact body names are validated against the compiled scene at
backend construction, so a typo fails the build before the runner starts.
Camera/renderer knobs are deliberately deferred; a future non-monotone knob must
use exact-match conflict semantics naming both components, never first/last
wins.

## Factory registry

`unigym.components.registry` owns two name tables plus provenance side tables:

```python
COMPONENT_FACTORY_REGISTRY: dict[str, ComponentSpec]

register_component(spec, *, origin=None) -> ComponentSpec
component_origin(name) -> ProviderOrigin
component_providers(kind=None) -> tuple[ProviderRef, ...]
snapshot_component_registry() / restore_component_registry(snapshot)
register_component_profile(profile, *, origin=None) -> ComponentProfile
component_profile(name) -> ComponentProfile
snapshot_component_profiles() / restore_component_profiles(snapshot)
```

`ComponentProfile(pack, name, components, options)` declares a named selection;
its component names are core names or external components from the same pack,
and option keys must be a subset of the selected components.

Registration checks, in order: the `PackFace.COMPONENT` window, the spec's
`requires_unigym`, reserved names, duplicate names (naming both origins) and the
one-factory-one-name alias rule.  A failed check mutates nothing.
`unigym.pack_api.register_component` and `register_component_profile` are lazy
wrappers; importing `unigym.pack_api` stays torch-free.

## Manifest and activation

`kind: component` is one provider kind on the existing `providers` face; there
is no `unigym.pack/2` bump.  A pack that declares one must declare
`api == 1`.

```yaml
schema: unigym.pack/1
name: acme
version: 1.2.0
api: 1
trust: code
entrypoint: acme_pack:register
requires:
  unigym: ">=0.111,<0.112"
provides:
  providers:
    - id: acme.reward_shaper
      kind: component
      entrypoint: acme_pack:reward_shaper_spec
```

- The item is entrypoint-only; `resource` and `params` are rejected.
- The entrypoint resolves to a `ComponentSpec` value (not a class, instance or
  bare factory).
- The spec `pack` must equal the manifest name and `spec.name` must equal the
  item id.
- Manifest items register as `ProviderOrigin(kind="manifest", ...)`; components
  a pack registers itself during the activation window are `kind="pack-code"`.
- Activation validates every item before registering any, snapshots component
  specs, profiles and origins, and restores them on failure.
- Repeated activation returns the cached pack snapshot.

Dynamic registration uses the pack API:

```python
from unigym.pack_api import register_component, register_component_profile

def register(context):
    register_component(ComponentSpec(...))
    register_component_profile(ComponentProfile(...))
```

Activated `kind: component` items report `ItemStatus.REGISTERED`.

## Config selection

A run config selects explicit names or one profile, never both:

```yaml
components:
  - name: acme.reward_shaper
    options:
      weight: 0.5
  - name: acme.curriculum
```

```yaml
component_profile: acme.research_stack
```

Rules:

- `name` must be a registered external name or a core built-in name.  Core
  built-ins are always built and are legal only as dependency targets; they take
  no options.
- `options` is optional JSON passed to the factory context.
- `components` and `component_profile` are mutually exclusive; a profile cannot
  be overridden by an inline list.
- Only `name` and `options` are legal selection fields.  `factory`,
  `entrypoint`, `class`, `phase`, `priority`, `requires`, `api`, `template`,
  `components` and unknown keys fail with `ConfigError`.
- An unknown name, duplicate selection or missing `requires` target fails at
  `SPEC`; dependencies are never auto-added.  Profile expansion is not
  serialized into the config.

## Build, ordering and lifecycle

`SPEC` resolves names/profiles.  `ASSEMBLE` runs each selected component's
`configure_backend` callback once, before `BACKEND_BUILD`.  The aggregated
backend request then feeds `build_backend`, so the constructed backend reports
the requested contact capabilities.  After the backend exists, the build calls
each selected factory once, validates the returned component against its
spec (name, phase, priority, `requires` and the three request capabilities) and
against the hook access matrix below.  `before_substep`, `before_reset`,
`after_reset` and the read-only `on_terminate` notification are available to
component API v2 code; `on_tick_override`, `due_requests`, `stop_when` and a
runtime component attribute named `configure_backend` are rejected by name.
External components are appended to the built-in stack; the
`ComponentRegistry` then orders and validates them.  An
after-step component that can request `terminal`/`reset` must precede the first
output component; the build raises `ComponentOrderError` otherwise.

`requires` ordering:

- dependencies always run before dependents, even at lower priority;
- unrelated components keep the historical `(-priority, registration_index)`
  order;
- a `before_step` component may not require an `after_step` component;
- missing dependencies, duplicates, self edges and cycles raise
  `ComponentDependencyError` (cycles print the path).

`lifecycle()`/reset uses a stable total dependency order.  `close_order()`
closes dependents before dependencies; with no dependency edges it is exactly
the historical close order.  The runner owns `backend.step`, reset decisions,
the sole canonical `backend.on_reset` (after every `before_reset` writer), and
`backend.close`.  `after_reset` replaces the removed `on_reset` hook; there is
no alias.  A request-capable component declares its booleans on both the spec
and the runtime instance; the build rejects a mismatch.

## External hook access

The external build is the authorization boundary.  For every selected factory
result, the build rejects the removed/control-flow hooks by attribute name and
validates the allowed optional hooks.  The check is structural, not a security
sandbox: trusted in-process pack code can still publish raw value-store events,
but the runner-owned control-flow shape stays unambiguous.

| Hook | Decision | Authorization | Phase / order |
| --- | --- | --- | --- |
| `before_substep` | allow external v2 | callable hook on a `before_step` component; action writes only through `ctx.action_writer`; control requests only with the matching spec capability | same ordered `before_step` list as `on_tick`; runs before every engine substep |
| `before_reset` | allow external v2 | callable hook; only for the normalized due ids | after due facts are final and before the runner's sole `backend.on_reset`; state writes only |
| `on_tick_override` | reject | none | no runner hook exists |
| `due_requests` | reject | none | no runner hook exists |
| `stop_when` | reject as a component attribute | none; caller/runner `stop_when` stays | no runner hook exists |
| `on_terminate` | allow external as notification | callable `on_terminate(ctx, env_ids, reason)`; read-only | after the termination decision and every output `TerminateNotice` finalization, before any reset; action writer and control requests unbound |

Rules:

- `before_substep` and `before_reset` are authorized by the presence of a
  callable hook, not by a new `ComponentSpec` boolean.  A present but
  non-callable hook is rejected.
- `before_substep` is legal only on a `before_step` component.  The same
  mismatch is a `ValueError` at `ComponentRegistry` construction (core or
  external) and a `ComponentRegistrationError` at the external build boundary;
  it is never silently ignored.
- `before_reset` may write state through documented backend verbs, but not an
  action target: `ctx.action_writer` is unbound during reset hooks and rejects
  the call with `ActionWriteContextError`.  `ctx.control_requests` is also
  unbound, so a reset hook cannot request another reset/terminal/stop.
- `before_substep` action writes are traced with the writing component name and
  `hook="before_substep"`.  Under the default `last_wins` policy a later
  substep write replaces an earlier target; `strict_disjoint` detects a
  cross-component conflict between the canonical action producer and an
  external substep writer.
- The three control-request kinds stay explicitly authorized by the existing
  `ComponentSpec` booleans (`may_request_terminal`, `may_request_reset`,
  `may_request_stop`) and are drained only at the runner's safe points.  Use
  `ctx.control_requests` for terminal/reset/stop, and the caller-level
  `ExternalRunner.run(stop_when=...)` for caller stop.
- `on_terminate(ctx, env_ids, reason)` is the read-only external notification
  for the explicit `ComponentRunner.terminate` boundary.  It runs after the
  termination decision and after every output component has finalized the
  record, and before any reset.  `reason` is a read-only mapping from each
  notified env id to its core `Termination` fact.  The observer may read
  values and the backend and write its own files; it must not mutate control,
  reset the backend, replace the output record, or request terminal/reset/stop.
  `ctx.action_writer` and `ctx.control_requests` are unbound during the
  notification, so an action write or control request fails instead of
  changing the run.
- The output `TerminateNotice` hook keeps its one-argument finalize signature
  and is core-owned; external components receive only the notification
  signature.  A component that exposes `on_terminate` must therefore accept
  `(ctx, env_ids, reason)`.

## Failure modes

| Failure | Boundary | Error |
| --- | --- | --- |
| malformed spec/name/phase/priority | `ComponentSpec` | `ComponentRegistrationError` |
| core reserved / duplicate / alias name | registration | `ComponentRegistrationError` |
| incompatible component or pack API | registration/activation | `ComponentVersionError` |
| incompatible `requires.unigym` | activation/registration | `ComponentVersionError` |
| unknown selected name | config `SPEC` | `ConfigError` |
| missing selected dependency | config `SPEC` | `ConfigError` |
| unknown/duplicate/self/cycle/later-phase dependency | registry | `ComponentDependencyError` |
| external exposed `on_tick_override`/`due_requests`/`stop_when` | build | `ComponentRegistrationError` |
| runtime component exposes `configure_backend` | build | `ComponentRegistrationError` |
| callback exception, non-`None` return or malformed contact request | configure pass | `ConfigError` |
| selected callback component no longer registered | configure pass | `ConfigError` |
| `before_substep`/`before_reset`/`on_terminate` present but not callable | build | `ComponentRegistrationError` |
| action write or control request during an `on_terminate` notification | runtime | `ActionWriteContextError` / `ControlRequestError` |
| `before_substep` on an `after_step` component | build / registry | `ComponentRegistrationError` / `ValueError` |
| request capability mirror mismatch | build | `ComponentRegistrationError` |
| requester ordered after output | build | `ComponentOrderError` |
| factory/component identity mismatch | build | `ComponentRegistrationError` |
| raising factory | build | `ConfigError` |

Pack activation wraps registry failures in `PackError` naming the pack, item id
and entrypoint, with the original exception as cause.
