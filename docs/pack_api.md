# Pack API: manifest schema, pack set and loader

Status: Phases 1 through 9 and the ScenePreset/SceneProvider cutover are
implemented. `unigym.pack/1` plus `PackLoader` is the only pack loader:

```text
discover -> pack set -> resource/asset -> activate
```

The legacy `unigym.packs` mount, manifest, resolve and load modules are
deleted; there is no dual-read period, compatibility shim or implicit
repository mount. Scene presets resolve only through the loader `scene_presets`
face; run config references resolve only as absolute file paths or exact
runtime `runs` catalog ids. Asset references resolve once at the
composition/domain boundary into an `unigym.assets.plan.AssetResolver`: prop
templates, generated `AssetDefinition` files, scene assets and MJCF documents
reach backend code with absolute paths only. `UNIGYM_ASSET_ROOT` /
`UNIGYM_ASSET_PACK` were removed from the known placeholder vocabulary. Code
packs activate explicitly through `PackLoader.activate_all()` at the daemon
and CLI composition boundaries. The asset CLI resolves pack roots and selection
faces through the explicit loader; catalog build/search keep their external
collector contract because `tools/build_asset_catalog.py` is not part of the
public core.

Parent plan: the "unigym external pack API" draft and its phase briefs in the
planning repository (`plans/drafts/unigym-pack-api.md`,
`plans/drafts/pack-api-phase1-contract.md`,
`plans/drafts/pack-api-phase3-discovery.md`,
`plans/drafts/pack-api-phase3b-sources.md`,
`plans/drafts/pack-api-phase4-resource-lookup.md`,
`plans/drafts/pack-api-phase5-runtime-parity.md`,
`plans/drafts/pack-api-phase6a-scene-cutover.md`,
`plans/drafts/pack-api-phase6b-run-cutover.md`,
`plans/drafts/pack-api-phase7b-asset-cutover.md`,
`plans/drafts/pack-api-phase9-retire-asset-root.md`,
`plans/drafts/legacy-loader-cutover.md`).

## Public imports

The pack contract is exported from `unigym.pack_api`:

```python
from unigym.pack_api import (
    ActuatorLawDescriptor,
    AssetResourceRef,
    BackendRegistrationPolicy,
    EntrypointLocator,
    Face,
    ItemStatus,
    Locator,
    Pack,
    PackContext,
    PackFace,
    PackItem,
    PackLoader,
    PackSet,
    PhaseWindow,
    ProviderOrigin,
    ProviderRef,
    RegistrationGate,
    RegistrationPhase,
    ResourceLocator,
    ScenePresetRef,
    SceneProvider,
    SceneProviderContext,
    SceneProviderRef,
    build_scene_from_provider,
    discover,
    discover_set,
    installed,
    load_asset_manifest,
    load_manifest_v1,
    register_actuator_law,
    register_adapter,
    register_prop_template,
    register_robot,
    register_scene_content_filler,
    register_scene_provider,
    register_termination,
    registered_scene_providers,
    require,
)

from unigym.packs import (
    AssetResourceRef,
    EntrypointLocator,
    Face,
    ItemStatus,
    Locator,
    Pack,
    PackError,
    PackItem,
    PackLoader,
    PackSet,
    ProviderOrigin,
    ProviderRef,
    ResourceLocator,
    ScenePresetRef,
    SceneProviderRef,
    discover_set,
    installed,
    require,
)
from unigym.scene_presets import (
    BackendBinding,
    ScenePresetResolution,
    ScenePreset,
    ScenePresetError,
    apply_scene_preset,
    load_scene_preset,
    resolve_scene_plan,
)
from unigym.world import World
```

The removed helper exports `find`, `resolve`, `code_pack_root`, `load_table`
and `asset_path` no longer exist. Pack code reaches its own resources only
through `PackContext`, and every resource resolves through `PackLoader`.
`unigym.packs` exports `PackError`, the stored model (`Pack`, `PackItem`, `Face`,
`ItemStatus`, `PackSet`, locators), the loader (`PackLoader`), the typed refs
(`AssetResourceRef`, `ScenePresetRef`, `SceneProviderRef`) and the read-only
front door (`installed`, `require`, `discover_set`). `MANIFEST_NAME`,
`FACE_NAMES` and the manifest types live in `unigym.packs.schema`. Importing
`unigym.pack_api` or `unigym.packs` never imports pack Python.

## Manifest document

A pack root carries one `unigym.pack.yaml`:

```yaml
schema: unigym.pack/1
name: acme
version: 1.2.0
api: 1
trust: code
entrypoint: acme_unigym:register

requires:
  unigym: ">=0.110,<0.111"

provides:
  scene_presets:
    - id: acme.tabletop
      resource: scene_presets/tabletop.yaml
  runs:
    - id: acme.demo
      resource: runs/demo.yaml
  assets:
    - id: acme.cup
      resource: assets/cup/asset.yaml
  providers:
    - id: acme.dynamic_assets
      kind: asset_generator
      entrypoint: acme_unigym.assets:register
    - id: acme.arm
      kind: robot
      resource: robots/acme_arm.yaml
    - id: acme.table_top
      kind: scene
      entrypoint: acme_scenes:table_top
      params:
        style: {type: int, default: 1}
        seed: {type: int}
```

### Required fields

| Field | Form |
| --- | --- |
| `schema` | exactly `unigym.pack/1` |
| `name` | `[a-z][a-z0-9_]*` |
| `version` | dotted numeric version, e.g. `1.2.0` |
| `api` | positive integer |
| `trust` | `content` or `code` |
| `provides` | mapping of declared face to a list of items |

The document is fail-closed. Unknown top-level keys and unknown faces are
rejected; missing or malformed required fields raise `unigym.packs.PackError`
with the offending field and the expected form.

### Optional fields

| Field | Form |
| --- | --- |
| `entrypoint` | `module:attribute`, allowed only with `trust: code` |
| `requires` | string to string mapping; stored, not evaluated |

There is no `shadow` key in `unigym.pack/1`. A manifest that declares it is
rejected as an unknown top-level key; duplicate pack names are always an error.

`requires` records the compatibility range a pack intends. Requirement
resolution belongs to a later loader phase and is not part of the runtime.

## Provided items

The face vocabulary is explicit:

```text
runs  scene_presets  assets  props  terminations  providers  selection
```

Each item is a mapping with:

| Key | Rule |
| --- | --- |
| `id` | required, non-empty string; namespaced by convention as `<pack>.<item>`; every `providers` id uses the adapter/robot grammar `[a-z][a-z0-9_]*(?:\.[a-z][a-z0-9_]*)*` |
| `resource` | exactly one of `resource` / `entrypoint` |
| `entrypoint` | exactly one of `resource` / `entrypoint`; `module:attribute` |
| `kind` | optional non-empty string naming a provider kind, e.g. `asset_generator`, `adapter`, `robot` or `scene` |
| `params` | optional inline provider parameter schema; legal only on a `providers` item with `kind: scene` |

An item with neither locator or with both locators is rejected. An
`entrypoint` on any item requires the manifest `trust: code`. Unknown item keys
are rejected. A `kind: robot` provider is either entrypoint-backed (a factory)
or resource-backed (one `unigym.robot/1` document); a `kind: adapter` provider
is entrypoint-only. A `kind: scene` provider is entrypoint-only, may declare
`params`, and requires `trust: code`. A `scene_presets` item is resource-only:
`entrypoint`, `kind` and `params` are rejected on that face.

### Provider parameter schema

A `kind: scene` provider item may declare its parameter schema inline:

```yaml
params:
  style:  {type: int, default: 1}
  seed:   {type: int}                  # no default -> required
  layout: {type: str, default: default, choices: [default, dense]}
```

One declaration carries `type` and `default` together; there is no separate
defaults table. The declaration keys are `type` (required), `default`
(optional) and `choices` (optional); unknown keys are rejected. `type` is one
of `int`, `float`, `str`, `bool`, `list`, `dict`, `null`. Python `bool` is not
an `int`; `float` accepts JSON integers and floats but not booleans. A parameter
without a default is required; one with a default is optional and filled at
dispatch. `choices` is a non-empty list of distinct values compatible with the
type, and an explicit default must be one of them.

The manifest schema is the public authority. Provider code may mirror it at
registration (the `register_scene_provider(..., params=...)` compact form); the
mirror must normalize equal. A differing schema, and equally a one-sided
declaration (the manifest item declares `params` but the code registration does
not, or the reverse), is an activation `PackError` naming the provider, both
schemas and the differing keys. Declare the schema on both sides or on neither.
An empty `params: {}` mapping declares zero parameters: dispatch then rejects
every supplied key. It is therefore a declaration on that side, not
interchangeable with omitting `params`, so it drifts against a code mirror that
declares no schema (and the reverse). The stored schema is deep-frozen:
mappings are read-only and sequences are tuples, so callers cannot mutate a
validated declaration. At dispatch the runtime fills defaults, rejects unknown
supplied keys and validates types/choices before calling the provider; the
provider may still reject a value semantically.

### Resource rules

`resource` is relative to the manifest root and must:

- be a non-empty relative path;
- not be absolute and not contain `..`;
- resolve inside the manifest root (symlink escapes are rejected);
- exist as a file or directory under the root.

The loader validates the path but does not parse the resource. Domain schemas
(scene, asset, task, run) stay owned by their existing modules.

### Trust model

- `trust: content` forbids executable declarations: a manifest-level
  `entrypoint` or any item `entrypoint` is rejected.
- `trust: code` allows one manifest-level `entrypoint` and item entrypoints.
  Trusted pack Python is normal Python; the schema only validates the string
  and never imports it.

`load_manifest_v1(root)` reads `unigym.pack.yaml` and validates the document.
It never imports pack Python, so enumerating manifests does not execute a pack.

## Pack set

`PackSet` is the pure, immutable index over already-loaded `Pack` declarations:

```python
from unigym.pack_api import PackSet

pack_set = PackSet((pack_a, pack_b))
pack_set.packs()               # (Pack, Pack), discovery order
pack_set.pack("alpha")         # Pack
pack_set.items()               # every PackItem, declaration order
pack_set.items(face="scene_presets")  # filtered by face
pack_set.item("scene_presets", "alpha.tabletop")  # one PackItem by exact id
pack_set.provider("scene", "alpha.table_top")     # one PackItem by kind/name
```

A stored `PackItem` carries `pack`, `face`, `name`, `kind`, one locator
(`resource` path or `entrypoint`), deep-frozen `params`, `origin` and `status`.

`pack_set.item(face, name)` is an exact lookup of one already-loaded item. It
validates `face` against the declared vocabulary, then matches `name` on that
face. An unknown face raises `PackError` with the known faces; an unknown id
raises `PackError` naming the face, the requested id and the known ids on that
face. The lookup is pack-set-only: it never discovers, scans, parses, imports
or activates a pack, and it resolves no resource path.

Pack-set rules:

- pack order and per-pack item order are preserved;
- pack names must be unique;
- a `(face, name)` pair must be unique across the whole pack set;
- packs and returned tuples are immutable from the caller's perspective;
- `pack`, `item`, `provider`, an unknown `items(face=...)` and an unknown
  `item(face, name)` raise `unigym.packs.PackError`;
- the pack set never discovers, scans or imports packs.

## Loader

`discover` builds a `PackLoader` from explicit roots or from the configured
pack sources:

```text
discover(roots=None, entry_points=False) -> PackLoader
  -> loader.pack_set          enumerate packs and declared items
  -> loader.resource(...)     resolve one pack-relative resource
  -> loader.resource_for(item) resolve one stored item's declared resource
  -> loader.resolve(face, id) resolve a stored item's resource by face/name
  -> loader.activate(...)     import a code pack's entrypoint once
  -> loader.activate_all()    activate every discovered pack in pack-set order
```

```python
from unigym.pack_api import discover

runtime = discover(["/packs/acme_code", "/packs/acme_content"])  # explicit
configured = discover()                                          # configured
installed = discover(entry_points=True)                          # opt-in entry points
```

### Explicit roots

Passing a non-`None` iterable reads only those roots, in order. Configured
sources are ignored, so `discover([])` is an explicit empty discovery. Every
root must contain `unigym.pack.yaml`, validated by `load_manifest_v1`; duplicate
pack names fail.

### Configured sources

`discover()` and `discover(None)` collect roots from these sources, in order:

1. `UNIGYM_PACKS`, an `os.pathsep`-separated list of pack roots;
2. `packs:` in the local overlay, `<repo>/unigym.local.yaml`;
3. installed `unigym.packs` entry points, name-sorted, only with
   `discover(entry_points=True)`;
4. every directory under `<UNIGYM_DEPS_ROOT>/unigym_packs`, sorted by name.

Rules:

- root order is preserved and canonical duplicate roots are visited once,
  including entry-point roots that repeat another source;
- every root must contain `unigym.pack.yaml`, validated by
  `load_manifest_v1`; a malformed or missing manifest in a configured root
  fails;
- duplicate pack names fail;
- an empty `UNIGYM_PACKS` entry, including a trailing or doubled separator, is
  a teaching error naming the variable and entry index;
- a missing local overlay is not an error; a malformed one fails instead of
  disabling discovery. `packs:` must be a list of non-empty strings, and
  relative entries resolve against the overlay's directory;
- an unset or empty `UNIGYM_DEPS_ROOT`, a missing deps directory, or a missing
  `unigym_packs` directory yields no roots and is not an error. A directory
  that exists under `unigym_packs` is a configured root and must carry a
  manifest;
- default discovery reads manifests and checks resource paths only. It never
  reads installed entry points and never imports pack Python.

#### Entry-point sources

`entry_points=True` is an explicit opt-in for configured discovery:

- an entry point in the `unigym.packs` group resolves to a path string
  (`str` or `os.PathLike`) or to a zero-argument callable returning one;
- resolving an entry point loads its target and may import it. This is why the
  opt-in exists: default manifest enumeration stays import-free;
- the name is the `EntryPoint` name; roots are ordered by that name;
- a broken entry point fails naming the entry point and the reason: a load
  error, a raising callable, a wrong target type or a target without a valid
  `unigym.pack.yaml`;
- `entry_points=True` with explicit roots is a teaching `PackError`, not a
  silently ignored keyword.

There is no implicit repository mount in this loader. A resource is addressed
through an explicit pack root or an absolute path outside the catalog; the
checkout itself is not added as a hidden fallback pack.

`discover(..., config_path=...)` is an optional keyword-only override for the
local-overlay path, for embedding and tests. It only affects configured
discovery; explicit roots ignore it. `None` keeps `<repo>/unigym.local.yaml`.

`PackLoader` is an explicitly stateful loader: it owns the current `PackSet`
snapshot, the resolved root per pack, the discovery label per pack and the
per-pack activation cache. The constructor rejects a root mapping that does not
name exactly the pack set's packs.

### Resources

`loader.resource(pack, rel)` returns an absolute `Path` inside that pack's
root. It applies the same rules as the schema: `rel` must be non-empty and
relative, must not contain `..`, must resolve inside the root and must exist.
Errors name both the pack and the path.

`loader.resource_for(item)` takes one stored `PackItem` and resolves its
declared `resource` through `loader.resource(item.pack, item.resource)`,
preserving the same path and existence checks. It returns the absolute resource
`Path`. `loader.resolve(face, id)` is the face/name convenience over the same
stored item.

Lookup is pack-set-only: `resource_for` never activates or imports pack code. An
entrypoint-only item has no resource path, so it raises `PackError` naming the
pack, face, id and entrypoint and pointing the caller at
`loader.activate(pack)`. An item owned by a pack outside this loader fails with
the unknown-pack error.

### Asset references (Phase 7b-1 foundation)

`loader.asset_path(value)` resolves one declared asset reference to an absolute
`Path`:

```text
pack:<pack>/<rel>        -> <pack root>/<rel>, texture leaves canonicalized
/absolute/path           -> expanded absolute path, no existence check
~/path                   -> expanded absolute path, no existence check
bare relative reference  -> teaching PackError
```

Rules:

- only a non-empty string is accepted;
- an absolute or `~` path is a run config's own asset: it is expanded and
  returned as an absolute `Path` without a pack lookup or an existence check,
  matching the run config's own absolute path;
- a `pack:<pack>/<rel>` reference is canonicalized first with the existing pure
  `unigym.assets.refs.canonical_asset_path` rule, so a texture leaf such as
  `assets/generators/tex/a/wood.png` names
  `assets/generators/tex/a/wood/wood.png` before the lookup;
- the canonicalized reference then resolves through `loader.resource(pack,
  rel)`, inheriting the non-empty, relative-only, `..`, inside-root, symlink
  escape and existence checks;
- a bare relative reference is rejected because it has no owning pack; the
  teaching error names the two accepted forms;
- an unknown pack, illegal path or absent resource is a `PackError` that names
  both the pack and the original reference.

### Boundary-resolved assets (Phase 7b-2)

`unigym.assets.plan.AssetResolver` is the one asset boundary. It takes the loader
that owns `asset_path`; there is no separate asset-context type:

```python
resolver = AssetResolver(loader)
resolver.resolve("pack:acme/assets/meshes/cup.stl")
resolver.resolve_definition(asset)   # all mesh/texture files absolute
resolver.resolve_document(mjcf_text) # placeholders + pack: file leaves resolved
```

`AssetResolver` was named `AssetPlan` before the config-vocabulary
unification; there is no compatibility alias. Rename imports and annotations
to `AssetResolver`.

Rules:

- `RunConfig.pack_runtime` carries the loader without serialization;
  `build_live` builds the resolver from it and hands it to `PropManager` and
  the env backend;
- `build_spec(..., runtime=...)` builds an `AssetResolver` and passes it to
  `expand_placeholders`; `Run`, `collect_cli` and `describe_cli` build
  `discover(entry_points=True)` at their composition boundary when the config
  declares a scene or carries any `pack:` / asset-reference string;
- `unigym.core.paths.expand_placeholders(obj, context=None)` keeps
  `${UNIGYM_REPO}` and `${UNIGYM_DEPS_ROOT}`; `${UNIGYM_ASSET_ROOT}` and
  `${UNIGYM_ASSET_PACK}` are teaching `PlaceholderError`s, and a `pack:`
  reference without a context is one too;
- `PropManager` resolves template entries and generated payload files at
  construction; backend `add_ir_body` / `_add_declarations` accept absolute
  `mesh.file` / `tex.file` only and perform no resolution;
- the scene engine's `compose(scene, asset_plan)` resolves scene material
  textures and instance payload files at the scene boundary;
- `load_spec` parses a resolved MJCF document only and rejects one that still
  carries `${...}` or a `pack:` reference (old content is not migrated);
- no backend module imports a path or asset-anchor helper; generic path tokens
  live in `unigym.core.paths`, asset path policy lives in `unigym.assets.refs`,
  and the old `unigym.packs.refs` resolver was deleted.

### File-backed asset scenes

A neutral scene may declare `AssetInstance` entries on
`Scene.asset_instances`; each is one rigid root body whose geometry lives in a
backend-native file:

```python
AssetInstance(
    id="cup",
    asset=AssetRef(usd="pack:acme/assets/cup.usda"),
    pose=Pose(xyz=(0.3, 0.0, 0.9)),
    source="scene.yaml:12",
    kind="static_rigid",   # or "dynamic_rigid"
    collision=True,
)
```

`kind` is the closed role; `pose.frame` must be `"world"`; `collision` is the
only geometry toggle. There is no conversion and no fallback to a different
declared format:

| Asset kind | `mujoco` / `mjwarp` (`mjcf`) | `isaaclab2` (`usd`, `urdf`) |
| --- | --- | --- |
| `static_rigid` | one root body, no joints | static USD; static URDF refused |
| `dynamic_rigid` | one root body + one root freejoint | dynamic USD; jointless URDF best effort |

`isaaclab3_physx` and `isaaclab3_newton` declare the same `("usd", "urdf")`
formats and use the shared IsaacLab 3 asset-scene engine. PhysX has P2
capability coverage; asset-scene lane coverage remains a follow-up for both
identities, with Newton parity in P3.

Resolve one scene's assets through the same boundary helpers:

```python
from unigym.assets.plan import AssetResolver, resolve_asset_instance
from unigym.capabilities.specs import backend_spec

fmt, path = resolve_asset_instance(
    instance.asset,
    AssetResolver(runtime),
    backend_spec("isaaclab2").asset_formats,
)
```

`select_asset_format` is the underlying per-backend preference rule for a raw
`AssetRef`; call it directly when only the selected format name is needed.
When a `RobotProfile` is available, use
`unigym.robots.select_robot_asset(profile, backend=..., backend_formats=...)`
instead: it applies the same preference order plus the profile's
`asset_backends` allow-list; the raw helper ignores that profile metadata.

`resolve_asset_instance` selects the backend's preferred declared format,
requires the resolved path to be absolute and to exist, and never converts or
falls back. MJCF documents with `pack:`/`${...}` leaves use
`AssetResolver.resolve_document`; a rewritten document must have absolute `file=`
leaves. USD/URDF relative references stay asset-owned.

Scene-provider routing is unchanged: `scene_preset` resolves to the internal
`env.params.scene_provider*` keys, the backend composes the neutral scene, and
`AssetResolver` is required only when `Scene.asset_instances` is non-empty. On
IsaacLab 2 the engine assigns `asset_<scene>_<id>` fields before
`InteractiveScene` clones them at `{ENV_REGEX_NS}/Scene_<scene>_<id>`;
`static_shapes` and a scene provider cannot both be declared. `content` and
`world_base` still fail on IsaacLab.

`describe` carries the declared refs verbatim and no resolved path; the
neutral tag is `unigym.scene.asset/1` and is not compared with the MuJoCo
`unigym.modelir/2` tag. See
[`contracts/scene_asset_contract.md`](contracts/scene_asset_contract.md) for
the field rules, backend matrix, resolution policy, digest rules and teaching
failure matrix.

### Path tokens and asset path policy (Phase 9)

The generic path helpers have one owner, `unigym.core.paths`:

```python
from unigym.core.paths import (
    PlaceholderError,
    deps_root,
    expand_placeholders,
    known_tokens,
    repo_root,
)
```

The asset path mapping has one owner, `unigym.assets.refs`:

```python
from unigym.assets.refs import canonical_asset_path, texture_payload_rel
```

Rules:

- `unigym.core.asset_root` is deleted; there is no compatibility shim and no
  second owner for either helper family;
- only `${UNIGYM_REPO}` and `${UNIGYM_DEPS_ROOT}` remain known path
  placeholders, and `known_tokens()` names exactly those two;
- `${UNIGYM_ASSET_ROOT}` and `${UNIGYM_ASSET_PACK}` stay teaching
  `PlaceholderError`s rather than becoming unknown-token typos;
- a whole-string `pack:<pack>/<rel>` reference still requires an explicit
  asset boundary (an `AssetResolver` over the loader); expansion without one is a
  teaching `PlaceholderError`;
- placeholders expand once at the run/template/asset boundary, recursively over
  the parsed document; backend render code never expands them;
- `PackLoader.asset_path` applies `assets.refs.canonical_asset_path` before its
  resource lookup, preserving the exact texture-leaf spellings;
- `unigym doctor` no longer reports `platform.asset_root` or
  `platform.asset_face`; it still sources the dependency root through
  `unigym.core.paths.deps_root` for executor discovery.

### Cameras and depth

Cameras are declared explicitly under the run's `cameras:` list. The manager
serves `cam/<name>/rgb` and `cam/<name>/depth`; a camera only renders the
streams named in its `types` (default `["rgb", "depth"]`).

Depth is served only by an explicitly declared camera selected through
`observations.camera`; adapters read it as `CameraObs.depth`. There is no
implicit depth shim and no legacy depth-image alias key.

Migration from the removed top-level `camera_depth:` key: declare the camera
under `cameras:` and reproduce the classic depth-encoder geometry explicitly:

```yaml
cameras:
  - name: depth
    rig:
      type: body
      attach: pelvis
      pos: [0.33, 0.0, 0.043]
      pitch_down_deg: 5.0
      prim_path: "{ENV_REGEX_NS}/depth_camera"
    types: [depth]
    width: 106
    height: 60
    hfov_deg: 87.0
    far_clip: 20.0
    depth_type: distance_to_camera
    interval: 1
```

`prim_path` and `attach` are optional: a body rig without `attach` uses the
effective profile's `base_body`. The removed `CameraRigConfig.depth_body_default`
factory has no replacement; code that constructed it must declare the same
`CameraRigConfig` explicitly under `cameras:`.

Metric depth is read as `CameraObs.depth`; there is no legacy depth-image
alias key.  Preprocessing stays with the adapter.

### Robot profiles and backend realization

Robot definitions are backend-neutral authoring data. A profile factory returns
`RobotProfile` with:

```text
joint_sets / default_joint_pos
assets (AssetRef: usd | mjcf | urdf refs, or None)
extra_action_sets
base_body / foot_bodies / body_sets   (canonical body ids)
body_bindings                          (canonical id -> per-format native name)
base_height                            (free-base spawn height, or None)
actuation                              (ActuationGroup tuple; may be empty)
sites                                  ({name: SiteConfig}; body-local poses)
```

`sites` declares asset-level site observations. Each `SiteConfig` names an
owner-local body (a canonical id in `body_bindings`), a body-local `pos` in
metres and a normalized `quat_wxyz`; the mapping key is the run-wide
observation name selected by `observations.site`. There is no run-level
`sites:` table and no automatic identity orientation: an invalid orientation
fails at construction.

`actuation` declares the physical drive groups for the profile's joints. A
non-empty tuple must name declared joints and cover every non-passive declared
joint exactly once (duplicate group names, unknown `joint_set` references and
overlaps fail). An empty tuple is legal for passive robots or for a run that
passes actuation explicitly; it is never silently filled from a pack.

`foot_bodies` is semantic metadata (it never implies a sensor). `body_bindings`
is robot metadata, not backend logic: the backend's selected asset format picks
the native name. Each backend declares an ordered, non-empty
`BackendSpec.asset_formats` preference tuple: `("mjcf",)` for
mujoco/mjwarp and `("usd", "urdf")` for isaaclab2/isaaclab3_*. For each
articulation the run layer selects the first preferred format present on the
effective `AssetRef` (`spec.model` when set, otherwise `profile.assets`). There
is no fallback or conversion: an effective asset with no compatible format
fails with a teaching error. The selected format is used for body bindings,
contact-group native names, the camera base mount and selected-format asset
path resolution; it is not one global backend format.

A profile with no effective `AssetRef` remains legal for backends whose
provider or scene owns the asset (for example the MuJoCo-family scene MJCF).
There is no asset format to select in that case, so the run layer uses the
backend's first declared format as the binding-key format; a backend robot
realizer that needs an asset (IsaacLab) still fails explicitly.
`base_height` is the neutral free-base spawn height: G1
declares `0.78`; other robots declare `None`. `ArticulationConfig.spawn`
is the run-level spawn authority; when it is absent, an explicit
`env.params.spawn_height` wins over the profile `base_height`, whose final
fallback is `0.0`.

Contact groups are declared with explicit typed body references
(Scheme A; `docs/contracts/contacts_contract.md`):

```yaml
contacts:
  - name: crate_left_hand
    sensor_refs:
      - {owner: object, name: crate}
    filter_refs:
      - {owner: robot, articulation: left_hand, body: ".*"}
    frame: world
    format: contact
    threshold: 0.5
    aggregation: sum_magnitudes
```

- The only body address is `ContactBodyRef`:
  `{owner: robot|object|support|fixture|environment, articulation?, name?,
  body?, body_set?, path?, match?}`. Unknown keys and invalid combinations
  fail fast.
- `robot` refs take exactly one of `body` / `body_set`; `articulation` is
  required in a multi-articulation run. `body: "*"` means every body in that
  articulation's scope; `match: exact` makes the body literal.
- `object` / `support` / `fixture` refs require `name` (the declared prop or
  scene-support scope) and may name a `body` (default: the scope root).
- `environment` refs take exactly one of `body` / `path` (native world body or
  explicit backend path).
- `mode` is derived (non-empty `filter_refs` -> pairwise) and `owner` is
  derived metadata from the refs (one owner, otherwise `mixed`). There are no
  group-level `owner`, `mode`, `articulation`, `sensor_bodies` or
  `filter_bodies` keys; the legacy reference forms are rejected with teaching
  errors.
- B/F axes follow ref declaration order, then backend-native body order inside
  each ref. There is no global regex union. Duplicate resolved bodies,
  unknown scopes and ambiguous robot refs fail at bind with the candidate
  canonical keys.
- Object/fixture props used as sensors must enable their contact reporter on
  the IsaacLab family: the run calls `PropManager.require_contact_sensors(...)`
  for the referenced object props, and the prop spawners pass
  `activate_contact_sensors=True`. Static support/ground filters are refused
  at build on the IsaacLab family (run those groups on the MuJoCo family).
- Per-articulation `contacts:` declarations still feed the named robot body
  sets (`body_set` refs) and the `all` inventory mode; see below. They are
  declarations, not a runtime resolver.

```yaml
articulations:
  - name: g1
    contacts: all          # every rigid-body link under the robot asset
    # contacts:
    #   - {name: feet, bodies: [left_ankle_roll, right_ankle_roll]}
```

- A robot ref with `body: "*"` resolves against the articulation's measured
  runtime body set at bind (the compiled MuJoCo model bodies, or the live
  PhysX articulation bodies on IsaacLab2). On IsaacLab2 and IsaacLab3 the live
  runtime source is exactly `robot.data.body_names`; `articulation.body_names`
  is only a convenience over the same PhysX view and `asset.body_names` is not
  a live source. An absent or empty `data.body_names` fails fast.
- The authored USD inventory
  (`unigym/backends/isaaclab2/body_inventory.py`) is used only for the pre-clone
  per-parent sensor prim scopes on IsaacLab2 (`Robot/(.*)`,
  `Robot/left_hand/(.*)`, `Robot/right_hand/(.*)`); it is asset inspection, not
  runtime truth, and is never used to remove fixed-joint authored links such as
  the G1 palms at bind. The contact sensor union is asserted set-equal to the
  live `data.body_names` set. Declared `contacts:` groups and the profile
  `body_sets` are available as `body_set` names.
- `contacts: none` declares no body sets; explicit refs remain legal.
- Adapter contact-observation requests never synthesize contact groups; they
  only pre-register requests on a manager built from the run config.

`RobotProfile` carries no backend object and no backend
switch. There is no `with_isaaclab`, no `articulation_cfg`, no `body_parts`
and no `RobotAsset` field.

A backend that needs an engine object declares `BackendBindings.robot_realizer`:

```text
realizer(profile, *, spec, params, asset_plan) -> backend realization
```

`spec` is the run-level `ArticulationConfig`; its `spawn` mapping is the only
robot-root spawn authority.

- isaaclab2/isaaclab3_* build the `ArticulationCfg` from the neutral profile in
  `unigym/backends/isaaclab2/robots/`;
- mujoco/mjwarp consume the neutral profile directly and build no engine robot
  object;
- the run layer validates the realizer callable and passes the same
  profile/params/asset plan; no engine import happens in `unigym.robots`.

G1's isaaclab realization is built through the generic builder: the neutral
profile supplies q0/body facts, the effective `AssetRef` (`spec.model` when
set, otherwise the profile's `assets`) is the spawn asset (the 43-DoF
with-hand `g1.usd` from an installed robot/asset pack), and the run-level
`ArticulationConfig.actuation` groups are the only actuator source. The realizer
selects the first backend-preferred format present on that effective asset:
IsaacLab prefers USD and also accepts URDF (`UrdfFileCfg`), with no MJCF
conversion or template. There is no `G1_29DOF_CFG` template and no hardcoded
G1 actuator table and no `profile.name` dispatch: any effective profile with a
USD or URDF asset and run-level actuation builds through the same generic path.
The realizer resolves each
group's `joint_set` through the profile vocabulary (`resolve_group_joints`)
without a coverage check; the run layer owns driven-joint coverage.
Realizer-only robot-section params (`prim_path`, `spawn_options`,
`collision_group`, `debug_vis`, `soft_joint_pos_limit_factor`) are split off
before the neutral profile factory.  `soft_joint_pos_limit_factor` defaults to
the generic `1.0`; a profile that wants the old G1 parity declares `0.9`
explicitly.  When `spec.spawn` is absent, `default_pos` is
`(0, 0, profile.base_height)` only when `base_height` is not `None`; otherwise
the builder fails because there is no spawn default.  Neutral actuation is
declared on the articulation (`ArticulationConfig.actuation`) and translated by
the backend; `env.params.actuators`, the articulation `actuation` gains and the top-level
`actuator:` override are removed.  A profile that declares no neutral
USD/URDF asset is rejected by the backend realizer because its effective
asset has no compatible format, not because of its name.  A pack-owned MJCF
remains a scene resource, not a neutral robot asset.

The drive/law matrix is explicit and closed:

```text
position_pd    -> standard_pd or computed_torque_pd
position_servo -> native_servo
torque         -> direct_torque
velocity       -> direct_velocity
effort/current -> unsupported by built-in laws (no built-in direct-drive law)
```

The matrix above is the built-in baseline. Registered actuator-law descriptors
extend it: a pack law declares the existing drive(s) it serves in
`ActuatorLawDescriptor.drives`, and `drive_for_target_laws` derives the runtime
drive from the intersection of every resolved law's `drives` filtered by the
action target. A registered law with `drives={"position_pd"}` therefore serves a
`position` action like `standard_pd`. `CONTROL_DRIVES`/`DRIVE_TARGET` remain the
closed drive vocabulary; a descriptor that names a drive outside it can never be
selected.

`direct_torque` writes the target torque to compiled `motor` actuators;
`direct_velocity` writes the target velocity to compiled velocity servos.
These are ctrl-space writes: MuJoCo's `ctrl` is the actuator-space value and
the compiled force is `gear * (gainprm[0] * ctrl + bias)`.  For
`direct_torque` (a fixed-gain, bias-free motor) the seam therefore requires
`gear * gainprm[0] == 1`, not just `gear == 1`: a general actuator with
`biastype="none"` and `gainprm="2 0 0"` still looks like a motor but would
double every commanded torque.  `direct_velocity` keeps the `gear == 1` rule
and additionally requires an affine `kv * (ctrl - qvel)` servo
(`gain == -bias[2]`, no constant bias).  A model that cannot honor the named
joint-space unit fails at build with a teaching error rather than silently
commanding a different plant.  Both laws require an empty `gains`/`parts`
payload (the compiled actuator owns the plant) and are supported by the
MuJoCo family only.  The IsaacLab backends have no native direct-drive
actuator mapping and reject these laws with a teaching error; direct drive is
never approximated with a position PD.  `BACKEND_LAW_CAPABILITIES` is the
machine-readable backend capability matrix.

Dynamic `register_robot` / manifest `kind: robot` registration is the explicit
external-robot path: a pack registers a backend-neutral factory or resource
and `build_robot_profile(name)` resolves it without a core factory table.
G1's neutral profile is pack data, not a core built-in.

Migration note: `unigym.robots.g1`, `unigym.robots.g1_constants` and the
`make_g1_profile` factory are removed. Install and activate a robot pack
before calling `build_robot_profile` for that name. Robot-specific reset
stages live with the pack initializer that owns them, never in core.

### Robot data documents

An external robot may be declared as data, with no pack Python:

```yaml
schema: unigym.robot/1
name: acme.arm
joint_sets:
  body: [shoulder, elbow]
default_joint_pos:
  shoulder: 0.0
  elbow: 0.0
base_body: base
body_bindings:
  base:
    mjcf: base
    usd: /World/base
sites:
  tcp:
    body: base
    pos: [0.0, 0.0, 0.1]
    quat_wxyz: [0.70710678, 0.0, 0.70710678, 0.0]
assets:
  usd: pack:acme/robots/acme_arm.usd
asset_backends:
  usd: [isaaclab2]
asset_options:
  usd:
    scale: 1.0
```

`unigym.robots.load_robot_profile(path)` builds the neutral `RobotProfile`:

- required: `schema` (exactly `unigym.robot/1`), `name`, `joint_sets`,
  `default_joint_pos`;
- optional: `base_body`, `base_height`, `foot_bodies`, `body_sets`,
  `body_bindings`, `assets`, `asset_backends`, `asset_options`,
  `extra_action_sets`, `full_joint_order`, `actuation` (the same
  `ActuationGroup` mapping shape a run accepts), `sites`
  (`{name: {body, pos, quat_wxyz}}`; site bodies must be declared in
  `body_bindings`);
- only top-level unknown keys fail; `body_bindings.<id>.<format>` is data, not
  a top-level field;
- `body_bindings` builds `BodyBinding(canonical=<key>, names=<value>)`;
- `assets` uses the same `{mjcf|urdf|usd: <ref>}` mapping as `AssetRef`; a
  `pack:` reference stays an unresolved string; `assets: null` and an omitted
  key both become `None`; a `release:<id>` reference stays declarative in the
  document and resolves to an existing absolute path only at the run/build
  boundary (through the `unigym.asset_release` entry point, or the optional
  `unigym_robots.asset_path` helper); the asset must already be downloaded and
  resolution never builds a world;
- `asset_backends` is optional (`{format: [backend, ...]}`): every key must be
  a declared format with a non-empty `assets` resource, and every backend list
  must be non-empty, unique and made of non-empty names. An absent format
  means the backend's declared format support is the only gate; an empty
  mapping keeps that historical behavior.
  `unigym.robots.select_robot_asset(profile, backend=..., backend_formats=...)`
  combines the declaration, the backend preference order and the allow-list,
  skips formats the backend may not use and never falls back to an
  incompatible format. `select_asset_format` remains the raw
  `AssetRef`/scene rule. The public `select_backend_asset` helper validates the
  same allow-list shape itself (string values would otherwise substring-match
  a backend name);
- `asset_options` is optional (`{format: mapping}`); every key must name a
  declared asset and the value must be a mapping whose values are
  JSON-compatible (mappings, lists or scalars). Nested mappings are stored as
  read-only copies; JSON lists are copied but stay lists, so treat sequences
  as read-only too (that keeps a profile dumpable). It is validated metadata
  only in this slice and is exposed through
  `unigym.robots.asset_options_for(profile, format)`; no backend behavior is
  implied. `AssetRef` carries one resource per format, so multiple variants of
  the same format are not representable and are deferred;
- every other invariant stays with `RobotProfile`; errors name the file, the
  field and the expected/actual form. The legacy `action_faces` key is
  rejected with a teaching error naming `extra_action_sets` (no alias).

The loader imports `yaml` but never an engine, a backend or pack Python. It
does not know the provider item id; the pack resource provider enforces
`profile.name == item.id`.

### Robot registration

Dynamic registration and manifest providers share the external robot registry:

```python
from unigym.pack_api import register_robot

def register(context):
    register_robot("acme.arm", make_arm_profile)
```

```yaml
provides:
  providers:
    - id: acme.arm
      kind: robot
      resource: robots/acme_arm.yaml
```

```yaml
provides:
  providers:
    - id: acme.arm
      kind: robot
      entrypoint: acme_robot:make_profile
```

For a manifest `kind: robot` item:

- `loader.robot_profile(pack, id)` loads the profile without activating: a resource is read
  directly and an entrypoint factory is called and must return a
  `RobotProfile`; no registry mutation happens on this path;
- activation still registers the same items for run configs:
  - `resource: robots/<name>.yaml` loads one `unigym.robot/1` document at
    activation and registers a constant, parameterless factory under the item
    id; a run config that passes non-empty `params` to it is a teaching
    `PackError`;
  - `entrypoint: module:make_profile` imports and registers a callable factory
    (the R1 form);
- a resource profile's `name` must equal the item id; a mismatch is a teaching
  `PackError` naming the pack, the item id and both names;
- a resource-only robot provider list requires no `python/` directory and never
  mutates `sys.path`; when resource and entrypoint items are mixed, the import
  boundary comes from the first item that declares an entrypoint;
- all robot items are loaded and validated before any registration, so a later
  invalid item leaves no earlier registration behind;
- an entrypoint target must be a callable factory (a function or class); a
  profile instance or other non-callable is a teaching `PackError`;
- the item `id` is the robot name used verbatim by
  `unigym.robots.build_robot_profile`;
- factory callability and free-name validation happen before any registration;
  entrypoint return-type and profile-name legality are proved when the factory
  is called by `build_robot_profile`;
- activation failures are wrapped with the pack, item id and locator, and
  restore the prior robot registry exactly.

The external registry is authoritative: names use the adapter-style grammar
`[a-z][a-z0-9_]*(?:\.[a-z][a-z0-9_]*)*`, are never trimmed, and must be free of
duplicate names. One factory owns exactly one name. A factory must be callable.
`ROBOT_REGISTRY`, `register_robot`, `snapshot_robots` and `restore_robots` live
in `unigym.robots`; `unigym.pack_api.register_robot` is the pack-facing wrapper.
The registry lives for the process lifetime, like `ADAPTER_REGISTRY`.

Registry provenance is process/diagnostic data and is never serialized into a
run config, ledger or shard output.  `ROBOT_REGISTRY` stays the
authoritative name -> factory mapping; origins live in a private side table:

- `register_robot(name, factory, *, origin=None)` keeps the legacy call shape.
  Pack code never passes `origin`; a registration without one reports
  `ProviderOrigin.unknown()`.
- a manifest `kind: robot` item writes the exact
  `ProviderOrigin(kind="manifest", pack, pack_version, root, discovered_by,
  face="providers", item_id, resource | entrypoint,
  activation_entrypoint)`;
- a robot registered by pack code during an activation window is
  `kind="pack-code"` with `item_id=None` and that manifest entrypoint; outside
  a window it is `unknown()`.  Attribution is window-level; there is no
  contextvar, stack inspection or import hook;
- `robot_origin(name)` returns the recorded origin (unknown names keep the
  existing unknown-robot `AttributeError`); `robot_providers(kind=None)`
  returns live `ProviderRef(name=..., kind="robot", origin=..., live=True)`
  records;
- `snapshot_robot_registry()` / `restore_robot_registry()` capture and restore
  factories **and** origins; activation rollback uses this pair.  The legacy
  `snapshot_robots()` / `restore_robots()` stay factory-only and are documented
  as such; callers that care about provenance must migrate to the origin-aware
  pair.


Manifest robot providers are processed after the pack-level entrypoint and
after adapter providers (or without a pack-level entrypoint). The activated
`Pack` records the manifest `kind: robot` items with `status=REGISTERED` in
declaration order; robots registered by the manifest-level entrypoint itself
are pack-code names and have no `PackItem`. A failed activation restores the
robot registry exactly on both failure branches, including entrypoint-registered
robots.

### Asset CLI and selection (Phase 7b-3)

`unigym asset` builds `discover(entry_points=True)` at the command boundary when
runtime discovery is needed. There is no module-level runtime or cache.

- `unigym asset file <id>` checks the id namespace against
  `loader.root_by_pack` and resolves the asset directory through
  `loader.resource`, so the inside-root, missing-resource and symlink checks
  stay with the runtime owner. It never calls the removed `pack_roots()` /
  `repo_pack()` helpers. An unknown namespace is a teaching error naming the
  discovered packs. A generator id activates every catalog pack through
  `loader.activate_all()` before reading the template registry; the registry
  and its error behavior are unchanged, and an activation failure is a teaching
  CLI error rather than a traceback.
- `unigym asset selection check` without `--dir` enumerates
  `loader.pack_set.items(face=Face.SELECTION)` and resolves each item through
  `loader.resource_for(item)`. A directory resource is the
  selection directory; a file resource uses its parent directory. Resolved
  directories are canonical-deduped and only directories are checked. There is
  no `<pack-root>/selection/` subdirectory scan.
- An explicit `--dir` keeps its existing behavior and needs no pack loader.
- `unigym asset catalog build` and `catalog search` still run the external
  collector `tools/build_asset_catalog.py`. The public core does not
  reimplement the collector; an absent collector fails with the existing
  teaching error.

### Scene presets

A run config's `scene_preset:` value is an exact `scene_presets` catalog id:

```yaml
scene_preset: acme.tabletop
```

The inline provider form has no catalog preset:

```yaml
scene_preset:
  provider: acme.table_top
  params: {style: 2}
  world: {mjcf: scene.xml}
```

A mapping value requires exactly one of `id` / `provider`; `params`, `world`,
`objects` and `backend_params` merge key-wise over the preset. The run's
top-level `world_base`, `objects` and `env.params.initializer` / `base` merge
last and win. The consumed `scene_preset:` key is removed after resolution;
there is no `RunConfig.scene` field and no `scene:` alias. The resolved routing
lives on the effective config (`RunConfig.cfg`) as the internal
`env.params.scene_provider*` keys, which are never authoring keys. The
authoring document is the run yaml that was loaded: a catalog declaration
needs its pack runtime on reload, exactly like the original document.

A preset document is a closed `unigym.scene_preset/1` mapping:

```yaml
schema: unigym.scene_preset/1
name: tabletop
provider: acme.table_top          # optional (same-pack provider)
params: {style: 1}                # only with provider
world:                            # format-neutral AssetRef
  mjcf: pack:acme/worlds/table.xml
objects:                          # static types + optional fill spec
  types: [{name: table_plate}]
backend_params:                   # selected by the run backend
  mujoco:
    base: {joint: fixed}
    initializer: {type: tabletop_initializer, params: {seed: 1}}
  mjwarp:
    base: {joint: fixed}
    initializer: {type: tabletop_initializer, params: {seed: 1}}
```

The core never hard-codes `backend_params.mujoco`: the selected run backend's
block is merged into `env.params`, and each backend validates its own keys.
`<backend>` is a canonical backend name; `isaaclab` and `isaaclab3` are not
aliases and are rejected. Content-only presets (no provider) may declare static
`objects.types` but not a
content-fill spec; a fill needs a composed scene. `backend_params.<backend>.initializer`
must use the runtime shape (`type:` or `module:`, with an optional `params:`
mapping), and `base` currently accepts only `joint: fixed`.

A catalog preset's `provider:` must name a `kind: scene` item declared by the
**same pack**. A provider owned by another pack is a teaching error naming both
packs; a provider only registered dynamically by pack code has no declarable
owner and is not referenceable from a catalog preset. When the manifest item
declares a `params` schema, `load_scene_preset` validates the preset's declared
values (unknown keys, types and choices) at load. A required parameter may be
omitted from the preset and supplied by a run-level `scene_preset` override;
dispatch still requires the complete mapping.

Resolution goes through `loader.resolve("scene_presets", <id>)` and
`unigym.scene_presets` (`load_scene_preset`, `resolve_scene_plan`,
`apply_scene_preset`). The legacy `scenes` face, `scene:` / `scene_pack:` /
`scenes:` run keys, `env.params.mj_scene` / `mj_scene_params`, preset
`backend.mujoco`, and top-level preset `backend:` / `initializer:` fail with
teaching errors naming the replacement.

The runtime is required at the boundary:

- `apply_scene_preset(cfg)` returns a config without `scene_preset` unchanged
  and needs no runtime;
- a catalog id without a runtime raises a teaching `ConfigError` naming the id;
  an inline `provider:` mapping resolves against the process-wide provider
  registry, so it needs no runtime (an unregistered provider makes the run
  boundary build `discover(entry_points=True)` instead);
- an unknown id raises the catalog `PackError` with the face and known ids;
- a resource that is not valid YAML or not a mapping fails at resolution.

`build_spec(cfg, args, *, runtime=None)`, `World.from_preset(ref, *,
runtime=...)` and `World.from_config(source, *, runtime=...)` follow the same
boundary. `Run`, `collect_cli` and `describe_cli` build
`discover(entry_points=True)` at their composition boundary when the config
declares a catalog `scene_preset`, an unregistered inline provider, or a
`pack:`/asset reference string; there is no
module-level default runtime or cache.

#### Initializer reset probes

An initializer may ask the backend to evaluate candidate free-root poses
without touching the live reset state.  The neutral request types are exported
from `unigym.initializers`:

```python
from unigym.initializers import (
    CollisionPairConfig,
    ProbeCapabilityError,
    ProbePose,
    ProbeConfig,
    ProbeResult,
)

result = primitives.probe(
    ProbeConfig(
        overrides=(
            ProbePose(
                owner="robot_a",
                body=None,
                pos_w=(1.0, 0.0, 0.8),
                quat_wxyz=(1.0, 0.0, 0.0, 0.0),
            ),
        ),
        pairs=None,
        min_clearance_m=0.02,
        support_body="table",
    )
)
```

The backend copies the live reset `MjData` with `mj_copyData`, applies every
override to the private scratch copy, runs `mj_forward` and evaluates
`mj_geomDistance`.  Live data, qpos/qvel and the model are never mutated.
With `pairs=None`, every overridden owner contributes its **full body
subtree** (root plus descendants) as candidate geoms; same-owner internal
pairs are excluded, different overridden owners are cross-paired so
overlapping overrides are rejected, and every candidate is paired against
the collision geoms outside all overridden subtrees.  The world set is never
silently reduced by `support_body`: its geoms stay in the query, and only
pairs against that exact support body are allowed a near-zero contact.  On
the explicit `pairs` path the request-level `support_body` does not alter the
declared pairs; use `CollisionPairConfig.allow_support_contact` per pair
instead.  `min_clearance_m` is surface clearance in metres, not an
owner-origin distance.  Distances are signed and capped by MuJoCo's query
horizon: `max(1.0, min_clearance_m + penetration_tolerance_m)`.

V1 supports freejoint/free-root overrides only (`ProbePose.body=None`): a
robot free root, a free rigid prop, or a free articulation prop.  An anchored
articulation prop, a fixed robot root, an articulated internal body pose, a
model without collision geoms, or an unknown owner/geom/support reference
raises the neutral, pack-catchable `ProbeCapabilityError` exported by
`unigym.initializers`; packs never need the backend-private probe module.
Malformed shapes or types remain value errors.  The legacy
`probe_candidate(rule, position, yaw, clearance)` region entry is deprecated:
it emits a `DeprecationWarning` and delegates to `probe` with the same
behavior.  New code must build a `ProbeConfig`.  The legacy entry is removed
only after zero-caller proof; today its remaining references are its
definition/wiring, the backend regression test and documentation (this document
and the query contract's out-of-scope note).

### Run resources

A run config reference has exactly two accepted forms:

```text
/absolute/path/to/run.yaml     -> used verbatim (must be a file)
acme.demo                      -> exact PackLoader "runs" catalog id
```

`unigym.run.config_ref.resolve_run_config(spec, runtime=None)` is the one
shared resolver for the CLI and the daemon. Its rules:

- an absolute path or a `~` path is expanded, resolved and must be a file;
- an exact `runs` catalog id resolves through
  `loader.resolve("runs", <id>)` and must be a file;
- a catalog id requires a runtime; without one the error names the spec and
  the accepted forms;
- relative filesystem paths and globs are teaching errors naming only the two
  accepted forms;
- there is no implicit `config/` directory, no CWD-relative resolution, no glob
  expansion and no repository fallback;
- an unknown id raises the catalog `PackError` naming the id and the known ids.

All failures are `RunConfigRefError` (a `ValueError`) or `PackError`, surfaced
as CLI teaching errors rather than tracebacks.

`client.cmd_run` builds `discover(entry_points=True)` once, only when at least
one spec is non-absolute. `cmd_debug` and `probe_cli.cmd_probe` build it only
for a non-absolute spec. Absolute paths work without constructing a loader.

The daemon owns one explicit `pack_runtime` built at `DaemonService`
construction. `GET /api/configs` enumerates `loader.pack_set.items(face=Face.RUNS)`:
resource-backed items carry `{id, path, relative: <id>, ...summary}`;
entrypoint-only run items are reported in `unsupported` instead of being
listed or silently dropped. `POST /api/start` calls the same
shared `resolve_run_config` with the daemon runtime, so it accepts an absolute
path or an exact `runs` catalog id and rejects relative paths and globs.

### Command sampler authoring

A run config's `command:` section selects exactly one sampler source:

```yaml
command:
  name: uniform            # built-in registry (fixed / uniform / lhs)
  dim: 3
  ranges: [[-1, 1], [-1, 1], [-1, 1]]
```

```yaml
command:
  module: "acme_commands:make_sampler"   # external factory
  dim: 4
  params:
    seats: 6
```

- `name` and `module` are mutually exclusive; declaring both or neither is a
  configuration error naming the field;
- a built-in `name` section keeps arbitrary parameter pass-through to the
  registry class;
- a `module` section accepts only `module` / `dim` / optional `params`, with
  `dim` a positive int and `params` a mapping;
- `module` is a `pkg.mod:factory` reference resolved in the run process, not a
  pack manifest resource;
- the factory signature is
  `make_sampler(*, dim: int, device: str, num_envs: int, **params)` and it must
  return a `unigym.commands.base.CommandSampler`;
- a bad reference, a non-callable target or a wrong return type fails at build
  with a teaching error.

The custom sampler receives the live env once through `bind_env` and
completed-episode results through `on_episode_end`; both hooks and the rewind
contract are documented in `contracts/command_sampler_contract.md`.

### Custom sink authoring

A run config selects its sinks explicitly.  One custom sink may use the
`sink:` shorthand; an ordered `sinks:` list can mix the built-in collect sink
with custom factories:

```yaml
run_name: acme_pick
sinks:
  - kind: collect
  - name: acme
    factory: "acme_pack.sinks:make_acme_sink"
    options:
      target_episodes: 10
```

- `sinks:` is the explicit ordered selection; `sink:` is the one-custom-sink
  shorthand (the two keys are mutually exclusive).
- the removed `mode:` and top-level `benchmark:` keys are rejected with
  teaching `ConfigError`s; there is no compatibility alias.
- `factory` is a `pkg.mod:callable` path in config (a callable is API-only); it
  is resolved once before env construction and called with exactly one
  `SinkContext`.
- the factory signature is `make_sink(ctx: SinkContext) -> Sink`:

```python
from unigym.runner.sinks import SinkContext
from unigym.sink import Sink

def make_acme_sink(ctx: SinkContext) -> Sink: ...
```

- `SinkContext` carries `spec`, `out_dir`, `num_envs`, `policy_dt`, `seed`,
  `action_groups`, `run_identity`, `options` and `values`.  It carries
  no live env, writer, logger or bridge.  `values` is the run's write-only
  `unigym.values.ValuePublisher`; it is never a read view, and `None` means no
  publisher was provided, so a sink that needs closed loop must fail fast.
- a sink observes each tick through the read-only boundary view in
  `bundle["view"]`; the bundle carries no live env.  The view is valid during
  `on_step` / `on_episode_end` and is `None` at `on_step_end`:

```python
class AcmeSink:
    def on_step(self, t: int, bundle) -> None:
        view = bundle["view"]          # read-only EnvView
        record = view.record()
        self.values.publish("acme/probe", value)  # written to the run store

    def on_episode_end(self, env_ids, bundle) -> None: ...
    def on_step_end(self, t, bundle) -> None: ...
    def on_run_end(self) -> dict: return {}
```
- `bundle["step"]` and `bundle["final_step"]` carry `unigym.evaluation.EnvStepContext` value snapshots; see `contracts/runner_contract.md` for their exact timing.
- a custom sink may also implement `unigym.sink.TerminalSink` to request
  per-env episode ends.  Each fact must use `TerminationSource.CUSTOM` and a
  `custom.<name>` code; a missing `step_index` / `time_s` is stamped with the
  env's episode-local value, never the global run tick:

```python
from unigym.core.episode_termination import EpisodeOutcome, Termination, TerminationSource


class AcmeSink:
    # four callbacks omitted

    def drain_terminations(self) -> dict[int, Termination]:
        due, self._pending = self._pending, {}
        return {
            env_id: Termination(
                EpisodeOutcome.DEADLINE, "custom.budget", TerminationSource.CUSTOM
            )
            for env_id in due
        }
```
- publication latency depends on how the consumer reads the value.  The
  polling path (`ValueView` reads) stays two policy ticks: `on_step(t)` publishes
  after `env.step(t)`, the sampler's next read is `update(t+1)`, and the command
  that read produces is first used by `env.step(t+2)`.  A sampler bound to the
  concrete `ValueStore` may instead subscribe at `bind_values`: a callback fired
  during `on_step(t)` that mutates the live command buffer in place is acted on
  by `env.step(t+1)` (one policy tick).  That path requires updating the same
  buffer the runner holds (the tensor returned by the current `update`, normally
  `self.cmd`); reassigning a fresh tensor in the callback or returning a
  detached copy from `update` does not propagate, so the change waits for the
  next `update` return and the two-tick polling latency.  Samplers bound through
  `command.module` read the run's live store through `ValueView`; names must be
  namespaced (`<monitor>/<value>`, `scenario/*`) because the transport has no
  registry and the last publish by one owner wins.  Watchers are debug-only and
  publish no values.
- sink composition is explicit: an absent selection keeps one `CollectSink`,
  the `sink:` shorthand selects that custom sink as the sole sink, and
  `sinks:` builds the declared ordered list (mixing collect and custom).
- a custom scoring sink owns its own task validation and reporting; core
  builds no tasks and selects no built-in scoring sink.
- a stateful sink that must survive a checkpoint exposes a rewind provider
  (`name` + `rewind_state` / `apply_rewind_state`, or `rewind_provider`) with a
  namespaced name; see `contracts/runner_contract.md`.  Published values are
  already covered by the core `"values"` provider, so the sink must not expose
  the store again as a second provider.
- core writes no report artifacts and publishes no `bundle["episode_results"]`;
  the sink owns its scoring and report artifacts.  A sink terminal is an
  episode-end fact, not an `EpisodeResultView`.
- the removed `mode:` / `benchmark:` / `env.episode_length_s` keys (including
  the old timeout fields) are rejected at config parse; core owns no episode
  clock, so an episode ends only through a sink terminal, an explicit
  `terminate`, or a backend-owned due mask.

### Live evaluation migration (external terminations)

The live-first evaluation contract is a deliberate pack-API break.  There is no
compatibility shim and no dual-signature period.

- An external termination class registered through `register_termination` must
  implement `check(self, ctx)`, where `ctx` is the read-only
  [`unigym.evaluation.EvalContext`](contracts/evaluation_contract.md).  The
  prior recorded-state concept and its state type are gone.
  `build_terminations` inspects each instantiated term and rejects a legacy
  `check(self, state)` at build time, so a stale pack cannot fail lazily on the
  first tick.
- The episode filter subsystem is removed.  A run config that declares an
  episode-filter section fails at spec construction with a migration hint;
  there is no filter chain and no reconstruction of terminated episodes from
  history.

### Pack context

A pack entrypoint receives exactly one explicit `PackContext`:

```python
@dataclass(frozen=True)
class PackContext:
    pack: str
    root: Path
    _loader: PackLoader  # private, repr/compare excluded

    def resource(self, rel: str) -> Path: ...
```

`resource(rel)` delegates to `_loader.resource(pack, rel)`, so it applies the
same pack-relative rules and names the owning pack in errors. The context is
the pack's explicit handle to its own resources; it is not a global registry
and it does not inspect the caller's frame.

### Activation

`loader.activate(pack)` is explicit and cached per loader. It returns a new
immutable `Pack` snapshot whose `PackItem.status` values carry the outcome:

- data faces (`runs`, `assets`, `scene_presets`, `props`, `terminations`,
  `selection`) remain `DECLARED`;
- `kind: adapter`, `kind: robot`, `kind: scene` and `kind: actuator_law`
  providers become `REGISTERED`;
- a `kind: scene` provider that adopts an identical pack-code registration
  becomes `ADOPTED`;
- `kind: actuator_implementation`, asset generators and unknown provider kinds
  become `INERT`; they are not executed by activation;
- a content pack, or a code pack with no manifest entrypoint and no providers,
  returns an activated snapshot with all items still `DECLARED`;
- a code pack's `entrypoint` is split into `module:attribute`, imported with
  normal `importlib`, and called with one `PackContext` argument;
- after the manifest entrypoint (or without it), manifest `kind: actuator_law`
  items are loaded and registered, then `kind: adapter` items, then
  `kind: robot` items, then `kind: scene` items. A robot item is
  entrypoint-backed or resource-backed; a resource-only robot list needs no
  `python/` directory and never mutates `sys.path`, while a mixed list adds the
  first entrypoint item's `python/` boundary. All robot items are loaded and
  validated before registration. Scene provider items are entrypoint-only; all
  of them are validated before any registration and a manifest/code schema
  drift is an activation error;
- there is no zero-argument fallback: a legacy `register()` entrypoint fails
  to activate and is not supported;
- the pack root's `python/` directory is the explicit import boundary. It is
  added to `sys.path` once before the import and kept there because the pack
  may import its own submodules later;
- there is no AST restriction, custom module loader or sandbox. `trust: code`
  means trusted Python that may import `unigym.pack_api`;
- repeated activation returns the same cached `Pack` object and does not
  re-execute the entrypoint; `loader.is_activated(name)` answers whether
  activation completed, including for a data-only pack;
- an activation failure raises `PackError` naming the pack and entrypoint,
  with the original exception as its cause, restores every registry value and
  origin, and caches nothing (`FAILED` is never a stored item status), so a
  retry sees a clean registry.

`loader.activate_all()` activates every pack in pack-set order and
returns a `tuple[Pack, ...]`. It uses the same per-runtime cache, so a repeated
call returns the same activated objects without re-running an entrypoint.

### Scene provider activation and provenance

Manifest `kind: scene` items are the declarable scene-provider face. Activation
imports each item entrypoint through the pack `python/` boundary and registers
the target under the item id (the activated `Pack` records those items with
`status=REGISTERED`, or `status=ADOPTED` for a pack-code mirror, in declaration
order). Validation happens before any registration:
the entrypoint resolves, the target is a documented callable and not a `Scene`
instance, the id is a free adapter-grammar name, and the inline parameter
schema is valid. A later invalid item leaves no earlier scene provider
registered.

Provenance is process/diagnostic data and is never serialized into a run
config, ledger or shard output.  `ProviderOrigin` is the shared
record owned by `unigym.provenance`; the scene, robot and adapter registries
reuse it rather than defining their own.  It also carries the declared
`resource` locator and the `location_imported` entry-point seam flag (an
entry-point root may import its target module before any manifest is read;
explicit and configured content sources do not).

- a manifest item yields the exact
  `ProviderOrigin(kind="manifest", pack, pack_version, root, discovered_by,
  face="providers", item_id, entrypoint, activation_entrypoint)`;
- a provider registered by the pack's own entrypoint without a manifest item is
  `kind="pack-code"` with `item_id=None`;
- a registration outside any activation window reports
  `ProviderOrigin.unknown()` and is never relabeled;
- an inline `World.inline` provider is `kind="inline"` and is excluded from the
  public provider queries.

A manifest item may adopt a provider the pack entrypoint already registered
under the same name: the two schemas must normalize equal (the manifest schema
is authoritative), the registered factory must be the item entrypoint target,
and the origin becomes the exact manifest origin. A differing schema, or a
one-sided declaration (only the manifest or only the code registration declares
`params`), is a teaching `PackError` naming the provider, both schemas and the
differing keys.

`scene_provider_providers(kind="scene")` returns live `ProviderRef(name, kind,
origin, live=True)` records; the normalized parameter schema is carried by the
installed `PackItem` / `SceneProviderRef`, not by the live reference.
`scene_provider_origin(name)`
returns one provider's origin. `PackLoader.origins` carries the discovery label per pack
(`explicit-root`, `env:UNIGYM_PACKS`, `local-yaml`, `entry-point`, `deps-root`);
a hand-built loader reports `unknown`. A failed activation restores the
adapter, robot and scene-provider registries to their prior contents, including
names the pack-level entrypoint registered itself.

`unigym.scenes.providers.attribute_scene_provider(name, origin, *, params=None)`
is the runtime-owned attribution boundary behind those origins. It is not
re-exported from `unigym.pack_api`: pack code registers through
`register_scene_provider` and never passes an origin.

### Adapter registration

Adapters are registered in the existing process-global adapter registry; there
is no separate adapter face. Two explicit forms produce the same entry:

```python
# dynamic: pack entrypoint code
from unigym.pack_api import register_adapter

def register(context):
    register_adapter("acme.policy", AcmeAdapter)
```

```yaml
# static: manifest-declared provider
provides:
  providers:
    - id: acme.policy
      kind: adapter
      entrypoint: acme_adapter:AcmeAdapter
```

For a manifest `kind: adapter` item:

- an `entrypoint` is required; a resource-only adapter item fails activation
  with a teaching `PackError` naming the pack and item id;
- activation imports the target through the same `module:attribute` resolver
  used by the manifest-level entrypoint;
- the target must be a class that subclasses
  `unigym.adapters.base.Adapter`; an instance, factory or unrelated class is a
  teaching `PackError`;
- the item `id` is the adapter name a run config selects in `adapter.name`;
- activation failures are wrapped with the pack, item id and entrypoint.

Manifest adapter providers are processed after the pack-level entrypoint (or
without one). Manifest robot providers are processed after that. Other provider
kinds stay inert: they are catalog metadata and are not imported or registered
by activation.

Registration is process-global because the adapter registry is global.
`register_adapter(name, cls)` rejects a malformed name, a non-class, a
non-`Adapter` class and a duplicate name; a duplicate error names the class
already registered under that name. One class owns exactly one adapter name:
registering the same class under a second name is rejected as an alias.
Activation is idempotent per loader. The activated `Pack` records manifest
`kind: adapter` items with `status=REGISTERED`, in declaration order. A dynamic
registration and a manifest registration for the same name still fail loudly on
the second registration.

Adapter registry provenance uses the same side-table model as robots:

- the built-in `manual` adapter is seeded with `ProviderOrigin(kind="core")`;
- a manifest `kind: adapter` item writes the exact `kind="manifest"` origin
  (`face="providers"`, item id, entrypoint, `activation_entrypoint`);
- a pack-code registration during an activation window gets
  `kind="pack-code"` with `item_id=None`; outside a window it is
  `unknown()`;
- `adapter_origin(name)` returns the recorded origin and
  `adapter_providers(kind=None)` returns live
  `ProviderRef(name=..., kind="adapter", origin=..., live=True)` records;
- `snapshot_adapter_registry()` / `restore_adapter_registry()` restore classes
  **and** origins together; activation rollback uses this pair.


The content-filler (`unigym.scenes.pipeline`), prop-template
(`unigym.props.templates`) and termination (`unigym.terminations`) registries
use the same side-table model:

- core seeds no content fillers or prop templates; the built-in terminations
  `fall`, `base_contact` and `joint_limits` are `ProviderOrigin(kind="core")`;
- `scene_content_filler_origin(name)`, `prop_template_origin(name)` and
  `termination_origin(name)` never return `None`; an unknown name raises the
  registry's teaching error, and an unattributed entry reports `unknown()`;
- `scene_content_filler_providers(kind=None)`, `prop_template_providers(kind=None)`
  and `termination_providers(kind=None)` return live `ProviderRef` records;
  `initializer_providers(kind=None)` and `actuator_law_providers(kind=None)` use
  the same uniform live query;
- a registration made by pack code during an activation window gets
  `kind="pack-code"` with `item_id=None`; outside any window it is `unknown()`;
- `snapshot_scene_content_fillers()` / `restore_scene_content_fillers()`,
  `snapshot_prop_templates()` / `restore_prop_templates()` (templates, metadata
  and origins) and `snapshot_termination_registry()` /
  `restore_termination_registry()` are origin-aware; activation rollback uses
  them;
- `unigym.pack_api.register_scene_content_filler` / `register_prop_template` /
  `register_termination` keep the pack-author signature and never expose
  `origin`; only the owner functions accept that internal keyword.


Manifest adapter activation is transactional within one pack: every
`kind: adapter` item is validated (entrypoint present, target importable, a
class that subclasses `Adapter`, and a free registry name) before any of them is
registered. Adapter names registered by the pack-level entrypoint are rolled
back if a later provider item fails. A later invalid item therefore leaves no
earlier adapter from that manifest registered, and retrying the same failing
pack reports the original defect rather than a leaked duplicate.

`unigym.pack_api.register_adapter` imports the adapter package lazily, so
importing `unigym.pack_api` never imports torch or the adapter registry.
`adapter_params_registry`, `build_adapter` and the spawn-params validation see a
registered adapter immediately.

Activation does not scan for adapters or import adapter modules on its own; the
only automatic step is the manifest-declared `kind: adapter` provider above.
A dynamic-only adapter has no manifest item and is legal.

### Code activation at composition boundaries

Activation is explicit at each process boundary, never a module-level flag or
cache:

- `DaemonService.__init__` discovers the configured runtime and calls
  `activate_all()` before the control plane starts;
- `collect_cli` and `describe_cli` always build `discover(entry_points=True)`,
  call `activate_all()` and pass that runtime to `build_spec`;
- `Run` builds `discover(entry_points=True)` and calls `activate_all()` before
  `build_spec` whenever the config needs a pack runtime, including any adapter
  name other than the built-in `manual`;
- the launcher does not load code packs globally; command modules own their
  activation at their composition boundary.

## Pack objects

`unigym.packs.installed()` enumerates the configured manifest-only discovery
scope; `unigym.packs.require(*names)` returns the filtered view over exactly
the named packs and fails before a handle exists when a name is missing or is
not a non-empty string. `unigym.packs.discover_set(roots)` is the lower-level
explicit-root constructor over the same data. All return a read-only `PackSet`.
`require(*names, entry_points=True)` resolves installed `unigym.packs` entry
points by default (the `pip install` UX); pass `entry_points=False` for the
manifest-only scope `installed()` exposes. `installed()` never resolves entry
points, and none of these calls activates a pack or mutates a registry.

```python
import unigym.packs
from unigym.pack_api import Face
from unigym.packs.loader import PackLoader

packs = unigym.packs.require("acme")          # filtered explicit dependency
all_packs = unigym.packs.installed()           # whole configured scope
pack = packs.pack("acme")                      # Pack (canonical declaration)
loader = PackLoader.from_pack_set(packs)       # object loading + resources
robot = loader.robot_profile("acme", "acme.arm")  # RobotProfile
asset = packs.asset("acme.cup")                # AssetResourceRef
preset = packs.scene_preset("acme.tabletop")   # ScenePresetRef
provider = packs.scene_provider("acme.table_top")  # SceneProviderRef
asset_item = packs.item(Face.ASSETS, "acme.cup")   # PackItem
```

There is no attribute sugar: `packs.acme` never resolves a pack, and
`packs.pack(name)` is the only guaranteed acquisition form for a pack
declaration.

`Pack` is a frozen declaration: equality is by identity fields, `items` and
`origin`. It exposes `api`, `trust`, `requires` (reported, not evaluated),
`items`, `items_for(face=..., kind=..., status=...)`, `item(face, name)`,
`provider(kind, name)`, `face_counts` and `origin`. It never activates,
imports pack Python or resolves a resource path.

`PackSet` is equal by its ordered `Pack` tuple. Its cross-pack views are
`packs()`, `items(face=..., kind=..., status=...)`, `item(face, name)`,
`provider(kind, name)`, `providers(kind=None)`, `resources(face=None)`,
`assets()`, `scene_presets()`, `scene_providers()` and
`origins(*, pack=None)` (one pack-level origin per pack). `asset(id)` /
`.scene_preset(id)` / `.scene_provider(id)` are typed edge projections; a
missing id lists the known ids. Robot object loading is not a pack-set
operation: it lives on `PackLoader`. `resources(face="scenes")`
fails with the `scene_presets` replacement hint.

`AssetResourceRef`, `ScenePresetRef` and `SceneProviderRef` are frozen
dataclasses, equal by value, holding `pack`, `pack_version`, `id` and a
`ProviderOrigin` (kind `manifest`, pack/version/root, face, item id, resource
or entrypoint). Each is an explicit projection of one stored `PackItem`:
`AssetResourceRef.from_item(item)`, `ScenePresetRef.from_item(item)` and
`SceneProviderRef.from_item(item)` are the single minting paths, and the
`PackSet` lookup helpers call them. `ScenePresetRef.resource` names the
declared resource; `SceneProviderRef.entrypoint` names the declared entrypoint
and `SceneProviderRef.params_schema` is the normalized manifest parameter
schema (or `None` when the provider declares no parameters). Handles are not
stored in `Pack`/`PackSet`; minting, comparing and reading them never activates,
imports or reads the filesystem.

A stored item is one `PackItem` (`pack`, `face`, `kind`, `name`, `locator`,
`params`, `origin`, `status`). Resource-backed and entrypoint-backed items both
carry exactly one locator; there is no separate resource/provenance record. `PackLoader.resource_for(item)` resolves one stored item's resource and
`PackLoader.resolve(face, id)` is the face/name convenience. An entrypoint-only
item has no path and raises the "activate the pack" teaching error. An item
owned by a pack outside the loader's pack set fails with the unknown-pack
error. `PackLoader.robot_profile(pack, id)` loads a robot profile without
activating: a resource-backed `unigym.robot/1` document is read directly and an
entrypoint factory is called; no registry mutation happens on this path.

`PackLoader.from_pack_set(pack_set, *, origins=None)` binds a stateful loader
over an existing pure `PackSet` without rediscovering roots or re-reading
manifests. `origins` overrides the pack-level discovery origin per pack name: a
string is a discovery label, and a `ProviderOrigin` must be pack-level
(`kind="pack"`) or the explicit `unknown()` record. Packs omitted from `origins`
keep their own label; a pack whose origin carries no label reports
`discovered_by="unknown"` rather than a fabricated source. Construction never
imports pack Python, resolves entry points or activates a pack. The pure pack
set has no runtime bridge; `PackLoader.from_pack_set` is the one binding.

`World.from_preset(ref, runtime=...)` and `World.from_provider(ref, params=...)`
accept either the string form or the corresponding handle:

```python
loader = PackLoader.from_pack_set(packs)
world = World.from_preset(packs.scene_preset("acme.tabletop"), runtime=loader)
world = World.from_provider(packs.scene_provider("acme.table_top"), params={"style": 2})
```

`load_scene_preset(ref, runtime)` likewise accepts a catalog id string or a
`ScenePresetRef`. A handle's `pack` must match the pack that declares the
catalog id; a mismatch is a teaching error. A preset still names its provider
as a same-pack string; handles never carry a cross-pack provider reference.
Requirement (`requires`) resolution and attribute sugar are not implemented.

## Pack CLI

`unigym pack` is backed by the runtime and `discover(entry_points=True)`:

- `pack list [--json]` prints each runtime manifest's name, version, api,
  trust, declared provided-item counts per face and root. `--json` adds the
  pack-level provenance (`origin`: kind, pack, `pack_version`, root,
  `discovered_by`, face, `item_id`, resource, entrypoint,
  `activation_entrypoint`, `location_imported`). The rows are a projection of
  `discover(entry_points=True).pack_set`; the CLI owns no second
  discovery or provenance path;
- `pack show <name> [--json]` prints one pack's complete declaration
  inventory: name, version, api, trust, root, entrypoint, `requires`, per-face
  counts, and every declared item in `MANIFEST_FACES` order with its id, kind,
  resource or entrypoint, params, status and manifest origin. The default does
  not activate pack code: it reads manifests only through discovery, and
  entry-point discovery may still load or import its declared target before the
  manifest is read. `--json` emits the `unigym.pack_inventory/1` document with
  `runtime: null`;
- `pack show <name> --runtime [--json]` activates the pack once through the
  loader and adds a `runtime` section grouped by registry
  (`adapters`, `robots`, `scene_providers`, `scene_content_fillers`,
  `prop_templates`, `terminations`, `initializers`, `actuator_laws`). Each live
  record carries its `ProviderRef` origin, so provenance distinguishes
  `manifest` from `pack-code`; a `pack-code` record has `item_id=None`
  because the registration call carries no item id. `--runtime` explicitly
  executes pack code. No `PackItem` is synthesized for a dynamic registration;
- `pack path <name> [face]` prints the pack root, or for one declared face
  prints each item's absolute resource path or its entrypoint;
- `pack doctor [--name NAME] [--strict] [--json]` revalidates the manifest
  schema, checks `BUILD_MANIFEST.txt` against the live tree and activates the
  pack through the loader. It performs no legacy mount, api/requires or
  mount-face checks. `--strict` is opt-in and additionally audits the live
  registrations activation left behind: it fails on any `pack-code`
  registration owned by the pack, naming the registry, live name and
  `item_id=None`, and treats `manifest` origins as declared (not failures).
  Like `--runtime`, `--strict` activates and may execute pack code.

There is no `repo` pack and no mount table. The CLI fails with the known packs
or known faces, never with an implicit checkout fallback.

## Breaking removals

- `unigym.packs.mount`, `unigym.packs.manifest`, `unigym.packs.resolve` and
  `unigym.packs.load` are deleted; there are no shims.
- `unigym.pack_api.find`, `resolve`, `code_pack_root`, `load_table` and
  `asset_path` are removed.
- `load_mounted_code`, `pack_roots`, `repo_pack`, the `unigym_packs_<name>`
  custom module loader and the `faces:` manifest schema are gone.
- Old `faces:` packs no longer load; a pack must declare the
  `unigym.pack/1` document, and code packs must use a manifest entrypoint that
  accepts one `PackContext`.
- Out-of-tree importers of the removed helpers must migrate to the loader and
  `PackContext`.
- C2 loader cutover (historical migration note): `PackRuntime` is now
  `PackLoader`; `PackSet.to_runtime()` / `from_runtime()` are replaced by
  `PackLoader.from_pack_set()`; `PackSet.robot()` moves to
  `PackLoader.robot_profile()`; `PackSet.resource_path()` and the old 2-arg
  `resource_for(face, id)` move to `PackLoader.resource_for(item)` /
  `PackLoader.resolve(face, id)`.
- C6 consumer migration (historical migration note): core consumers read the
  loader directly -- run robot selectors resolve through
  `PackLoader.provider("robot", id)` + `PackLoader.robot_profile()`, scene
  presets and the asset CLI enumerate `loader.pack_set`, and `AssetResolver`
  receives the `PackLoader`. `SimulationBuilder(pack_set=...)` binds it with
  `PackLoader.from_pack_set`; its documented `pack_runtime` accessor returns
  that loader and never rediscovers roots.
- Pack model v2 cutover: `unigym.packs.catalog` is deleted; `PackCatalog`,
  `CatalogEntry`, `PackManifestV1`, `ProvidedItem`, `PackInfo`, `ResourceInfo`,
  `ActivationHandle`, `ProviderInfo`, `AssetContext` and `PackRuntime` are
  removed. The duplicate pack-name and duplicate `(face, name)` rule is owned by
  `PackSet` construction. Installed items are `PackItem` values, live registry
  entries are `ProviderRef` projections, and `AssetResolver` takes the `PackLoader`
  directly. `unigym.pack_api` exports no aliases for these names.
- `Pack.provides` is removed; read the stored `Pack.items` tuple or call
  `Pack.items_for(face=..., kind=..., status=...)` / `Pack.item(face, name)`.

### Removed scene vocabulary

The ScenePreset/SceneProvider cutover has no compatibility window: there is no
alias, dual-read, deprecation shim or silent fallback for any name below. A
removed module raises `ModuleNotFoundError`; a removed attribute raises
`AttributeError`; a removed manifest face raises `PackError`; a removed run key
raises `ConfigError`; a removed preset key raises `ScenePresetError`. Every
message names the replacement.

| Removed | Replacement |
| --- | --- |
| `unigym.scene_packs` module | `unigym.scene_presets` |
| `unigym.scenes.registry` module | `unigym.scenes.providers` |
| manifest face `provides.scenes` | `provides.scene_presets` (data) or `providers` with `kind: scene` (code) |
| run key `scene:` | `scene_preset:` |
| run keys `scene_pack:`, `scene_bundle:`, `scenes:` | `scene_preset:` |
| `env.params.mj_scene`, `env.params.mj_scene_params` | `scene_preset:` with provider `params:` |
| `env.params.mj_model` | run `world_base: {mjcf: <path>}` or preset `world:` |
| preset `backend:`, top-level `initializer:`, top-level `scene:` | `backend_params.<backend>`, `provider:` + `params:` |
| preset `backend.<name>.mj_scene`, `.mj_scene_params`, `.mj_model` | preset `provider:`/`params:` and top-level `world:` |
| `objects.provider` | `objects.filler` |
| `SceneContext`, `register_scene`, `registered_scenes`, `build_scene_definition` | `SceneProviderContext`, `register_scene_provider`, `registered_scene_providers`, `build_scene_from_provider` |
| `ContentProvider`, `register_content_provider`, `content_provider`, `registered_content_providers`, `PROVIDER_WHENS` | `SceneContentFiller`, `register_scene_content_filler`, `scene_content_filler`, `registered_scene_content_fillers`, `FILLER_WHENS` |
| `World.from_pack`, `World.from_generator` | `World.from_preset`, `World.from_provider` |
| `BackendSpec.mj_scene_consumer` | `BackendSpec.scene_provider_consumer` |
| `RunConfig.scene` field | the `scene_preset:` declaration; routed keys remain internal |

`unigym_packs/robocasa` still uses the removed `faces:` schema and
`@register_scene`; it does not load against this release and is outside the
core release wheelhouse until its own repository migrates.

## Registration phases and actuator providers

Pack code registers providers while the pack runtime is activating; the
process-global registration gate refuses a registration outside its face
window (`docs/contracts/registration_phase_contract.md`).  A pack may add an
actuator law and its backend implementation on the existing `providers` face:

```yaml
providers:
  - id: acme.compliant_pd
    kind: actuator_law
    resource: actuators/compliant_pd.law.yaml

  - id: acme.compliant_pd.mujoco
    kind: actuator_implementation
    entrypoint: acme_actuators:make_mujoco
    params: {law: acme.compliant_pd, backend: mujoco, kind: mujoco_ctrl}
```

Law payloads may use `ActuationGroup.params` (frozen JSON keys validated by
the descriptor's `config_keys`); the merged payload and the `gains` shorthand
both reach the backend factory.

`actuator_law` items become pure descriptors at `ACTIVATE`; the
`actuator_implementation` entrypoint is imported only when the run layer
materializes the selected backend (`BACKEND_BUILD` for MuJoCo/mjWarp,
`ASSEMBLE` for IsaacLab).  `unigym.pack_api` exports `register_actuator_law`
and the registration phase primitives; implementation registration is
internal to the runtime.

## Non-goals

The current phases deliberately do not implement:

- migration of existing runs and packs: old run configs and old pack manifests
  are not migrated;
- implementing the asset catalog collector in the public core; the external
  `tools/build_asset_catalog.py` and the explicit collector contract of
  `catalog build` / `catalog search` remain unchanged;
- a compatibility shim between the runtime and the deleted legacy loader;
- requirement or `requires` resolution;
- provider registration orchestration beyond manifest-declared `kind: adapter`
  and `kind: robot` items; other provider kinds stay catalog metadata;
- changes to scene or asset domain parsers;
- a sandbox for trusted code packs.
