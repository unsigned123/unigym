"""Neutral prop declarations and placement (no runtime manager).

``PropConfig`` is the authoring declaration consumed by the MuJoCo scene
builder and by programmatic world primitive declarations.
``PropPlacement`` owns the per-prop ``(x, y, z, yaw)`` sampling rule.
There is no runtime prop manager in the N1 neutral surface: prop/object
content fill and runtime prop lifecycle fail fast at the run boundary.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from typing import TYPE_CHECKING, cast

if TYPE_CHECKING:
    import torch


from unigym.camera_contract import CameraConfig, validate_cameras


# --------------------------------------------------------------------------- #
# PropConfig
# --------------------------------------------------------------------------- #
@dataclass
class PropConfig:
    """Configuration for a single interactive prop."""

    name: str
    """Prop identifier, e.g. ``"door"`` / ``"ball"``."""
    type: str
    """``"articulation"`` / ``"rigid_object"`` / ``"sphere"`` / ``"usd"``
    / ``"free_articulation"``."""
    asset: str | None = None
    """Articulation asset path (``type: articulation``): a URDF or
    MJCF fragment whose joints are defined INSIDE the asset.  The root body
    is FIXED to the world at the sampled placement (anchored semantics --
    a fragment carrying a freejoint fails fast), so there is no freejoint
    and no ``spawn.joint_params`` any more: per-joint behaviour is declared
    in :attr:`joints`."""
    joints: dict = field(default_factory=dict)
    """Articulation joint declarations (``type: articulation``):
    ``{jname: {mode: passive|actuated, damping?, stiffness?, range?, init?}}``.
    fail-fast: ``actuated`` requires ``stiffness``; a ``passive`` damping
    is OPTIONAL (an asset-driven joint -- e.g. the
    composite chains' springdamper -- keeps the asset's own dynamics when
    the declaration is silent); every asset joint must be declared
    (checked at backend bind time, when the asset joint names are known).
    Actuated joints automatically join the action surface as the named
    entry ``{prop_name: NamedAction}``; passive joints get damping
    injection only (no action group).  ``range`` (optional, [lo, hi]) feeds
    the mujoco position-servo ctrlrange; the isaaclab side keeps the asset
    limits. both modes also accept optional ``effort_limit``
    (ImplicitActuatorCfg.effort_limit_sim) and a ``passive`` joint may keep
    a declared ``stiffness`` (USD-authored drive semantics without joining
    the action surface -- the HA door handle).  ``init`` (T-B1, optional,
    default 0.0) is the declared RESET joint position, fail-fast outside a
    declared range (the backend build re-checks against the asset range
    otherwise); both backends write it on every reset -- the official
    fixture semantics (robocasa ``set_door_state``) start fixtures at a
    declared open state while the passive joint stays freely movable."""
    latch: dict = field(default_factory=dict)
    """Runtime drive-switch declaration (``type: articulation`` /
    ``usd_articulation``)::
        latch:
          lock_joint: <declared joint>     # drive gets switched
          sense_joint: <declared joint>    # threshold-gating angle (deg)
          unlock_threshold_deg: -20.0      # negative: unlock when <= it
          locked: {stiffness: 1e5, damping: 5e4, friction: 1e4}
          unlocked: {...}                  # optional (defaults = declared)
    Normalized + validated by props.articulation.validate_latch (fail-fast
    on undeclared joints / an empty ``locked`` block / a non-finite
    threshold).  isaaclab-only : the mujoco articulation handler
    rejects a latch declaration at build time."""
    urdf_path: str | None = None
    """URDF path (required for rigid_object; unused for sphere; ``None`` for
    the single-box ``box`` kind, which spawns a native ``CuboidCfg`` on
    isaaclab; container/table keep a generated URDF)."""
    spawn: dict = field(default_factory=dict)
    """Spawn parameters.

    sphere: ``{radius, mass, color, friction, restitution}``.
    rigid_object: ``{fix_base}``.
    """
    placement: dict = field(default_factory=dict)
    """``{mode, x_range, y_range, z_range, yaw_range(deg), height_offset}``."""
    init_roll: float = 0.0
    """Root roll (rad) baked into the spawn init quaternion; 0 for z-up URDFs."""
    size: list | None = None
    """Box-family kinds (container/table/box): outer envelope ``[sx, sy, sz]``
    (m); the prop origin is the outer bottom-face center.  Required for those
    kinds; ignored otherwise.  For the dynamic primitive ``box`` kind the same
    envelope is used with a centre origin (see :mod:`unigym.props.primitive`)."""
    radius: float | None = None
    """Primitive kinds (``sphere`` / ``cylinder`` / ``capsule``): radius in
    metres.  ``sphere`` falls back to ``spawn.radius`` when omitted (the
    long-standing ball declaration keeps working unchanged)."""
    half_height: float | None = None
    """Primitive ``cylinder`` / ``capsule``: half-length of the axial
    section in metres (local z, matching the scene primitives).  A capsule's
    resting centre height is ``radius + half_height``."""
    material: str | None = None
    """Logical material name carried by a dynamic primitive declaration.

    Props have no scene-material table of their own: the name is retained on
    the specification for declaration identity / round-trip fidelity and is
    not translated into an engine material (use ``spawn.rgba`` /
    ``spawn.texture`` for cosmetic control)."""
    aabb: dict = field(default_factory=dict)
    """Box-family kinds: declared axis-aligned box ``{center: [x,y,z],
    half_extents: [hx,hy,hz]}`` relative to the prop origin (container: the
    INNER cavity); retained as declaration metadata for FormulaTask
    ``point_in_box_fraction`` parameters.  Required for container/table."""
    usd_path: str | None = None
    """USD path (``type: usd``): a native USD asset spawned
    directly via ``UsdFileCfg`` on the isaaclab backend -- materials/textures
    embedded in (or relatively referenced by) the USD render as authored
    (prep the asset sim-ready with ``scripts/usd_prep_prop.py``: SIMPLE
    USDs carry their rigid APIs on inner prims only).  The mujoco backend
    has no USD loader: the ``mujoco`` field declares how the prop is
    represented there.  Resolution follows the shared path rules (absolute
    as-is / relative to the declaring yaml's directory)."""
    mujoco: dict = field(default_factory=dict)
    """mujoco representation of a ``type: usd`` prop
    (backends/shared/mjfamily/props/props.py) -- three declared tiers.  A
    ``rigid_object`` prop may declare the same block on the mujoco
    backend (T2.4: URDF-less mesh props -- the fragment carries the mass
    /inertia; isaaclab keeps its URDF semantics and needs ``urdf_path``
    for that kind)::

        mujoco:
          representation: mjcf_file   # mjcf_file | box_texture | box
          mjcf_file: <path>           # required iff mjcf_file (converted
                                      # MJCF fragment; scripts/usd_to_mjcf.py)
          texture: <png>              # required iff box_texture (2d albedo)
          mass: 0.2                   # box tiers' total mass
          friction: 1.0               # optional (box tiers)

    ``mjcf_file`` = high-fidelity converted fragment (its worldbody must
    hold exactly ONE body named after the prop, carrying one freejoint);
    ``box_texture`` = declared ``size`` envelope box + MJCF texture/
    material; ``box`` = plain envelope box.  A usd prop WITHOUT a mujoco
    section fails fast on the mujoco backend listing the three tiers
    (the declaration is mandatory -- silent geometry substitution would
    hide the domain gap).  Ignored by the isaaclab backend."""
    cameras: tuple[CameraConfig, ...] = ()
    """The prop-owned body-camera tuple; ownership and body membership are
    checked by the declaring container/builder, not by ``PropConfig``."""

    def __post_init__(self) -> None:
        """Validate only the declared camera tuple."""
        self._contact_sensor = False
        self.cameras = validate_cameras(self.cameras, owner=f"prop {self.name!r}", world=False)


def _prop_shape(spec) -> str:
    """Coarse shape family for the curated scene tree (honest bucket).

    Declared-size box family -> box; usd asset -> usd; sphere -> sphere;
    urdf/mjcf asset -> mesh.  Pure ``PropConfig`` read: both
    backend scene faces import this one neutral definition.
    """
    if getattr(spec, "usd_path", None):
        return "usd"
    if getattr(spec, "size", None):
        return "box"
    if spec.type == "sphere":
        return "sphere"
    return "mesh"


#: The closed dynamic-prop type vocabulary (authoring validation only).
KNOWN_PROP_TYPES: tuple[str, ...] = (
    "sphere",
    "rigid_object",
    "usd",
    "articulation",
    "usd_articulation",
    "free_articulation",
    "container",
    "table",
    "box",
    "cylinder",
    "capsule",
)


def validate_prop_type(spec: PropConfig) -> None:
    """Fail fast when a dynamic prop declares an unknown ``type``.

    This is the neutral authoring vocabulary check (no backend construction
    face needed); the backend handler registry owns the actual construction.
    """
    if spec.type not in KNOWN_PROP_TYPES:
        known = ", ".join(KNOWN_PROP_TYPES)
        raise ValueError(
            f"prop {spec.name!r}: unknown type {spec.type!r} "
            f"(known: {known}); a plane is static scene geometry and "
            f"cannot be a dynamic prop body"
        )


# --------------------------------------------------------------------------- #
# quaternion helpers (wxyz, world-frame composition: q = q_yaw (x) q_roll)
# DELEGATED to unigym.core.quat (M1 convergence; bodies live there now)
# --------------------------------------------------------------------------- #
def _roll_quat(roll: float) -> torch.Tensor:
    import torch  # noqa: F401  (lazy: import unigym.props stays torch-free)
    from ..core import quat

    return quat.about_x(roll)


def _yaw_quat(yaw: torch.Tensor) -> torch.Tensor:
    import torch  # noqa: F401  (lazy: import unigym.props stays torch-free)
    from ..core import quat

    return cast(torch.Tensor, quat.about_z(yaw))


def _quat_mul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Hamilton product a (x) b (both (N,4) wxyz)."""
    import torch  # noqa: F401  (lazy: import unigym.props stays torch-free)
    from ..core import quat

    return cast(torch.Tensor, quat.mul(a, b))


def quat_rotate(q: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """R(q) . v for q=(w,x,y,z) (N,4), v=(N,3). Body -> world."""
    import torch  # noqa: F401  (lazy: import unigym.props stays torch-free)
    from ..core import quat

    return quat.rotate(q, v)


def quat_rotate_inverse(q: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """R(q)^T . v for q=(w,x,y,z) (N,4), v=(N,3). World -> body.

    Matches IsaacGym/Isaac Lab ``quat_rotate_inverse``.
    """
    import torch  # noqa: F401  (lazy: import unigym.props stays torch-free)
    from ..core import quat

    return quat.rotate_inv(q, v)


# --------------------------------------------------------------------------- #
# PropPlacement: per-prop (x, y, z, yaw) sampler
# --------------------------------------------------------------------------- #
class PropPlacement:
    """Sample prop placements ``(x, y, z, yaw_rad)`` per environment.

    This supports an explicit ``z_range`` (e.g. a ball spawned at its radius
    height) and
    optional ``yaw_range`` (a round ball has no yaw, so it may be omitted).
    ``yaw_range`` is configured in degrees for human-friendly yaml.
    """

    def __init__(self, config: dict | None = None):
        config = dict(config or {})
        self.mode = str(config.get("mode", "random"))
        if self.mode not in ("random", "fixed"):
            raise ValueError(f"placement mode must be 'random' or 'fixed', got '{self.mode}'")
        self.x_range = tuple(config.get("x_range", [0.0, 0.0]))
        self.y_range = tuple(config.get("y_range", [0.0, 0.0]))
        self.z_range = tuple(config.get("z_range", [0.0, 0.0]))
        yaw_deg = config.get("yaw_range")
        if yaw_deg is None:
            self.yaw_range = (0.0, 0.0)
        else:
            yaw_deg = tuple(yaw_deg)
            self.yaw_range = (math.radians(yaw_deg[0]), math.radians(yaw_deg[1]))
        # height_offset is an additive z shift (e.g. spawn above ground);
        # applied on top of the sampled z_range midpoint/sample.
        self.height_offset = float(config.get("height_offset", 0.0))
        # touch ranges so bad shapes raise early
        _ = (self.x_range, self.y_range, self.z_range)

    def sample(self, num_positions: int, device: str = "cpu") -> torch.Tensor:
        """Return a ``(num_positions, 4)`` float tensor ``(x, y, z, yaw_rad)``."""
        import torch  # lazy: import unigym.props stays torch-free

        if num_positions <= 0:
            return torch.zeros((0, 4), device=device)

        def _draw(rng):
            # uniform_(a, a) raises on some torch versions for equal bounds;
            # degenerate (single-value) ranges return a constant via full().
            lo, hi = rng
            if lo == hi:
                return torch.full((num_positions,), lo, device=device)
            return torch.empty(num_positions, device=device).uniform_(lo, hi)

        if self.mode == "random":
            x = _draw(self.x_range)
            y = _draw(self.y_range)
            z = _draw(self.z_range)
            yaw = _draw(self.yaw_range)
        else:  # fixed: midpoints
            x = torch.full(
                (num_positions,), 0.5 * (self.x_range[0] + self.x_range[1]), device=device
            )
            y = torch.full(
                (num_positions,), 0.5 * (self.y_range[0] + self.y_range[1]), device=device
            )
            z = torch.full(
                (num_positions,), 0.5 * (self.z_range[0] + self.z_range[1]), device=device
            )
            yaw = torch.full(
                (num_positions,), 0.5 * (self.yaw_range[0] + self.yaw_range[1]), device=device
            )
        z = z + self.height_offset
        return torch.stack([x, y, z, yaw], dim=-1)
