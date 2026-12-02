# Scene asset contract (file-backed)

Status: stable for the file-backed asset MVP.  The supported engine is the
single MuJoCo backend.  This contract does not cover generated
MJCF/`AssetDefinition` payloads, articulations, or production fixture parity.

## 1. `AssetInstance`

One neutral scene declares file-backed assets as `AssetInstance` entries on
`Scene.asset_instances` (`unigym/scenes/scene_ir.py`):

```python
ASSET_INSTANCE_KINDS = ("static_rigid", "dynamic_rigid")

@dataclass(frozen=True)
class AssetInstance:
    id: str
    asset: AssetRef                 # unigym.assets.asset_ref.AssetRef
    pose: Pose
    source: str                     # mandatory "file:line" provenance
    kind: str = "static_rigid"
    collision: bool = True
```

| Field | Type | Rule |
| --- | --- | --- |
| `id` | `str` | Neutral snake-case name; unique within the scene and disjoint from every `Instance.id`. |
| `asset` | `AssetRef` | At least one of `mjcf` / `urdf` / `usd` must be non-empty; MuJoCo selects `mjcf`. |
| `pose` | `Pose` | Initial placement only. `pose.frame` must be `"world"`; slot/region frames are refused. |
| `source` | `str` | Mandatory `file:line` (or `scene:<provider>#<id>`) provenance. |
| `kind` | `str` | Closed role: `"static_rigid"` or `"dynamic_rigid"`. |
| `collision` | `bool` | Exact `bool`; `0` / `1` / truthy objects are refused. |

Validation happens at construction and again at the consumer boundary
(`validate_asset_scene`, called by `validate_binding`). A malformed field is a
construction `ValueError`; the consumer re-raises it as `SceneBindingError`.

With asset instances present, `Scene.regions`, `Scene.slots` and
`engine_hints["regions"]` are `SceneBindingError`s: they are never silently
ignored.

## 2. One rigid root body

Each asset instance is **one rigid root body**:

- static rigid: exactly one root body with collision/visual geometry and no
  joint;
- dynamic rigid: exactly one root body with no actuation and no internal
  joints. Its only joint is one root freejoint.

The `pose` is initial placement only. Static assets do not move; dynamic
assets move under physics but are not re-placed on reset. There is no
prop-manager lifecycle, reset state, action group, contact group, sensor target
or `object/<name>` record key for a scene asset.

### Pose placement

The authored root body keeps its local pose verbatim. The instance pose lands
on a temporary attach frame (`Scene_<scene>_<id>_attach`); the frame dissolves
at compile, so the body compiles at the declared world pose. A dynamic root
freejoint follows that frame.

## 3. Per-environment clone semantics

MuJoCo uses one model/world. Each environment has its own `MjData`, and the
declared pose is the world pose. There is no per-env asset resampling,
placement initializer, or reset re-placement.

## 4. Backend matrix

| Asset kind | MuJoCo `.mjcf` |
| --- | --- |
| `static_rigid` | Supported: exactly one root body, no joints, no worldbody-level geometry, no nested bodies, no actuators/sensors/equalities/tendons. |
| `dynamic_rigid` | Supported: exactly one root body and exactly one joint, a root freejoint. |

The backend format preference is declared by the registry:

```python
backend_spec("mujoco").asset_formats   # ("mjcf",)
```

Explicit refusals: USD and URDF references on MuJoCo, dynamic URDF with any
`<joint>`, and articulation-in-scene.

`collision: false` disables collision on the realized asset
(`contype=0` / `conaffinity=0` on every geom of the MuJoCo root body). For a
dynamic asset this means the body may fall through the world; that is
documented, not compensated.

## 5. Artifacts and digest

`ASSET_SCENE_DIGEST_VERSION = "unigym.scene.asset/1"` is the neutral asset
slice tag (`unigym/scenes/artifacts.py`). The MuJoCo top-level tag is
`unigym.modelir/2` (plus `base` and `ext.mj`).

The neutral row shape, sorted by id, is:

```json
{
  "id": "cup",
  "kind": "static_rigid",
  "format": "mjcf",
  "asset": {"mjcf": "pack:acme/assets/cup.mjcf"},
  "pose": {
    "xyz": ["0x0.0p+0", "0x0.0p+0", "0x1.0p+0"],
    "quat_wxyz": ["0x1.0p+0", "0x0.0p+0", "0x0.0p+0", "0x0.0p+0"]
  },
  "collision": true,
  "source": "scene.yaml:12"
}
```

- Floats are `float.hex()` strings.
- `asset` carries the declared `AssetRef` fields verbatim; use `pack:`
  references for a portable digest.
- `describe` / `describe.json` carries **no resolved path**. `scene.json`
  carries the declared rows. MuJoCo writes `scene.json`, `resolution.json`,
  `payload_index.json`, `composed.xml`, `compile.json` (and `fill.json` only
  when content ran); `resolution.json` / `payload_index.json` are the rows
  allowed to carry `resolved`.
- `to_xml` is artifact/A-B text only; the digest path never consults it.

## 6. Scene-provider routing

A run's `scene_preset` (catalog id or inline provider) is resolved into the
internal `env.params.scene_provider*` keys. The MuJoCo backend composes the
neutral scene with `compose_scene(scene, asset_plan)`, attaching asset
instances after the primitive/prop loop and recording `{id: resolved path}`
for the artifacts.

An `AssetResolver` is required only when the scene declares asset instances.
Declaring both `static_shapes` and a scene provider is a teaching error
(`static_shapes` + composed scene cannot both be composed).

## 7. Unsupported list

The following remain unsupported and fail closed rather than being dropped:

- generated MJCF / `AssetDefinition` payloads;
- free or anchored articulations, articulation-in-scene, actuated joints;
- texture/material/MDL parity and per-asset material overrides;
- `Scene.regions` / `Scene.slots` / `engine_hints["regions"]` and placement
  initializers / content fill for asset scenes;
- contacts, filters or sensors targeting scene assets;
- prop-manager lifecycle and scene-asset reset/state/action surfaces;
- USD and URDF assets on MuJoCo;
- the full robocasa kitchen;
- large-scene N>1 performance parity.

## 8. Teaching failure matrix

Construction / consumer:

| Condition | Failure |
| --- | --- |
| `asset` is not an `AssetRef` | `ValueError`: `asset instance '<id>': asset must be an AssetRef` |
| `AssetRef` declares no format | `ValueError`: names the allowed `mjcf`/`urdf`/`usd` set |
| `pose` is not a `Pose` | `ValueError`: `pose must be a Pose` |
| non-`world` pose frame | `ValueError`: `pose frame '<frame>' is not 'world'` |
| missing/malformed `source` | `ValueError`: mandatory `file:line` provenance |
| unknown `kind` | `ValueError`: names `("static_rigid", "dynamic_rigid")` |
| non-bool `collision` | `ValueError`: `collision must be a bool` |
| duplicate asset id / collision with `Instance.id` | `ValueError`: duplicate or one-namespace message |
| asset instance contract or regions/slots/`engine_hints["regions"]` at the consumer | `SceneBindingError` |

Resolution and MuJoCo failures:

| Condition | Failure |
| --- | --- |
| no format declared or no compatible backend format | `AssetRefError` naming the declared and supported sets |
| empty/whitespace-only selected reference | `AssetRefError` |
| resolution yields a relative path | `AssetRefError`; no CWD fallback |
| resolved path is missing | `FileNotFoundError` naming the reference and path |
| bare relative path / illegal `pack:` reference | `PackError` from the pack runtime |
| USD/URDF-only `AssetRef` | `AssetRefError` from format selection |
| zero or more than one root body | `ValueError`: expected exactly one root body |
| worldbody-level geometry | `ValueError`: move geometry under the root body |
| nested bodies | `ValueError`: nested bodies are unsupported |
| actuators/sensors/equalities/tendons | `ValueError`: section unsupported |
| static asset declares any joint | `ValueError`: static rigid assets declare no joints |
| dynamic asset is not exactly one root freejoint | `ValueError`: names the joint count/type |
| a hinge/slide/ball joint | `ValueError`: articulation-in-scene unsupported |
