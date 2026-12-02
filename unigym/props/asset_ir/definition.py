"""The AssetDefinition aggregate: one payload = body tree + declarations.

``AssetDefinition`` is the stage-2 result every provider returns (the
renderer's input contract).  Construction validates the envelope
(anchored root / forest), the declaration tables and the region rows;
:func:`validate_asset_definition` adds the cheap cross-element
duplicate-name walk re-runnable at every consumer boundary.  The tree
walkers here are the shared iteration faces over the root(s).
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from ._declarations import MaterialDef, MeshDef, TextureDef
from ._elements import Body, SolverHints, iter_bodies
from ._guards import _require_unique

if TYPE_CHECKING:
    from unigym.sites import SiteConfig


def _fvec2(values) -> tuple[float, float]:
    """A numeric sequence as a fixed 2-vector (``range``/``texrepeat``)."""
    return (float(values[0]), float(values[1]))


def _fvec3(values) -> tuple[float, float, float]:
    """A numeric sequence as a fixed 3-vector (``pos``/``axis``/``size``)."""
    return (float(values[0]), float(values[1]), float(values[2]))


def _fvec4(values) -> tuple[float, float, float, float]:
    """A numeric sequence as a fixed 4-vector (``quat``/``rgba``)."""
    return (float(values[0]), float(values[1]), float(values[2]), float(values[3]))


def joint_names(asset: AssetDefinition) -> list[str]:
    """All generated joint names in tree order (resolve-time coverage face)."""
    return [joint.name for body in iter_asset_bodies(asset) for joint in body.joints]


def asset_roots(asset: AssetDefinition) -> tuple:
    """The payload's root bodies: the anchored root or the forest.

    The FOREST form (the verbatim tabletop kitchen bake)
    carries several WORLDBODY-LEVEL roots -- the attach machinery lands
    each under the attach frame, so a composed scene reproduces the
    source scene's sibling layout with no synthetic wrapper body.
    """
    if asset.forest:
        return asset.forest
    return (asset.root,)


def iter_asset_bodies(asset: AssetDefinition) -> Iterator[Body]:
    """Yield every payload body across the root(s), depth-first."""
    for root in asset_roots(asset):
        yield from iter_bodies(root)


def validate_asset_definition(asset: AssetDefinition) -> None:
    """Tree-level validation (duplicate element names across the payload).

    Construction-time guards run in every ``__post_init__`` and can never
    be bypassed (frozen dataclasses); this walk adds the cross-element
    checks and is cheap enough to re-run at every consumer boundary.
    """
    seen: dict[str, set] = {"body": set(), "geom": set(), "joint": set(), "site": set()}
    for body in iter_asset_bodies(asset):
        _require_unique(seen, "body", body.name)
        for geom in body.geoms:
            if geom.name is not None:
                _require_unique(seen, "geom", geom.name)
        for joint in body.joints:
            _require_unique(seen, "joint", joint.name)
        for site in body.sites:
            _require_unique(seen, "site", site.name)


@dataclass(frozen=True)
class AssetDefinition:
    """One generated prop asset: a body tree + declarations + solver hints.

    ``name`` is the prop identity the payload belongs to (the renderer
    fail-fasts on a mismatch with the resolved PropConfig name).
    ``meshes`` / ``textures`` / ``materials`` are the declaration tables
    (meshes S2.2, appearance S2.1): the renderer adds them to the child
    spec before the body tree, so the attach pass namespaces them (and
    every logical reference to them) together with the tree.

    The payload is an ANCHORED single root (``root``) or a FOREST of
    worldbody-level roots (``forest``, the verbatim tabletop
    kitchen bake) -- exactly one of the two.  The prop-runtime attach
    faces consume the anchored form only; the forest rides the scene
    composer's verbatim face (:mod:`unigym.backends.shared.mjfamily.scene.scene_render`).
    """

    name: str
    root: Body | None = None
    forest: tuple = ()
    meshes: tuple = ()
    textures: tuple = ()
    materials: tuple = ()
    regions: tuple = ()
    solver_hints: SolverHints = field(default_factory=SolverHints)

    def __post_init__(self):
        """Validate the envelope, the declaration tables and the tree."""
        if not isinstance(self.name, str) or not self.name:
            raise ValueError("asset definition name must be a non-empty string")
        if (self.root is None) == (not self.forest):
            raise ValueError("asset definition: exactly one of root / forest must be " "declared")
        if self.root is not None and not isinstance(self.root, Body):
            raise ValueError("asset definition root must be a Body")
        if self.forest:
            if not isinstance(self.forest, tuple):
                raise ValueError("asset definition forest must be a tuple of Body")
            for entry in self.forest:
                if not isinstance(entry, Body):
                    raise ValueError(
                        "asset definition forest entries must be Body, "
                        f"got {type(entry).__name__}"
                    )
        for f, etype in (("meshes", MeshDef), ("textures", TextureDef), ("materials", MaterialDef)):
            entries = getattr(self, f)
            if not isinstance(entries, tuple):
                raise ValueError(f"asset definition {f} must be a tuple of " f"{etype.__name__}")
            for entry in entries:
                if not isinstance(entry, etype):
                    raise ValueError(
                        f"asset definition {f} entries must be "
                        f"{etype.__name__}, got {type(entry).__name__}"
                    )
        from unigym.core.region import RegionDefinition

        if not isinstance(self.regions, tuple) or any(
            not isinstance(region, RegionDefinition) for region in self.regions
        ):
            raise ValueError("asset definition regions must be a tuple of RegionDefinition")
        if not isinstance(self.solver_hints, SolverHints):
            raise ValueError("asset definition solver_hints must be a SolverHints")
        seen_mesh = set()
        seen_mat = set()
        seen_tex = set()
        for mesh in self.meshes:
            if mesh.name in seen_mesh:
                raise ValueError(f"duplicate mesh name {mesh.name!r} in the asset " f"definition")
            seen_mesh.add(mesh.name)
        for tex in self.textures:
            if tex.name in seen_tex:
                raise ValueError(f"duplicate texture name {tex.name!r} in the asset " f"definition")
            seen_tex.add(tex.name)
        for mat in self.materials:
            if mat.name in seen_mat:
                raise ValueError(
                    f"duplicate material name {mat.name!r} in the asset " f"definition"
                )
            seen_mat.add(mat.name)
            if mat.texture is not None and mat.texture.name not in seen_tex:
                raise ValueError(
                    f"material {mat.name!r}: texture reference "
                    f"{mat.texture.name!r} is not declared in the payload "
                    f"textures table"
                )
        for body in iter_asset_bodies(self):
            for geom in body.geoms:
                if geom.mesh is not None and geom.mesh not in seen_mesh:
                    raise ValueError(
                        f"geom {geom.name!r}: mesh name "
                        f"{geom.mesh!r} is not declared in the payload "
                        f"meshes table"
                    )
        validate_asset_definition(self)

    def site_specs(self) -> dict[str, SiteConfig]:
        """Return the asset's site poses as neutral ``{name: SiteConfig}``.

        Body names are the payload tree names before the renderer's attach
        prefix; the MuJoCo inventory keeps them as owner-local facts.
        """
        from unigym.sites import SiteConfig

        specs: dict[str, SiteConfig] = {}
        for body in iter_asset_bodies(self):
            for site in body.sites:
                if site.name in specs:
                    raise ValueError(
                        f"asset definition {self.name!r} declares duplicate site "
                        f"name {site.name!r}"
                    )
                specs[site.name] = SiteConfig(
                    name=site.name,
                    body=body.name,
                    pos=_fvec3(site.pos),
                    quat_wxyz=_fvec4(site.quat),
                )
        return specs
