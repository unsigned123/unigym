"""Neutral contact snapshots and the build-time contact request.

The records are engine-free, immutable and array-owning: validation does not
copy an input array, so the caller must not mutate an array after construction.
Missing optional data is ``None``; an empty selection uses zero-length arrays,
never a sentinel payload.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from unigym.contact_contract.validation import (
    ContactContractError,
    _require_float64_cube,
    require_body_match,
    require_bool,
    require_bool_mask,
    require_counts,
    require_env_ids,
    require_float64_matrix,
    require_name_rows,
    require_names,
    require_non_negative_int,
    require_optional_float64_matrix,
    require_optional_float64_vector,
    require_optional_name_rows,
    require_optional_positive_int,
    require_point_ids,
    require_positive_float,
)

__all__ = ["BackendContactConfig", "ContactBodyInfo", "ContactPointInfo"]


@dataclass(frozen=True, slots=True)
class ContactBodyInfo:
    """L0 per-body contact summary for one backend snapshot.

    ``env_ids[i]`` owns row ``i`` and ``bodies[b]`` owns column ``b``.  ``force``
    is the net contact force on each body in world axes and newtons; the other
    side of a contact receives the negation.  ``net_moment`` is ``None`` in C2:
    no pivot/frame semantics are exposed, so a moment is never synthesized about
    the body origin.

    L0 columns are scene bodies excluding the MuJoCo world body.  Static
    fixtures are scene bodies and therefore appear as columns; the world body
    never does.  A reported body's net force always aggregates every contact
    that touches it, independent of ``BackendContactConfig.body_match``.
    """

    snapshot_id: int
    env_ids: NDArray[np.int64]
    bodies: tuple[str, ...]
    active: NDArray[np.bool_]
    force: NDArray[np.float64]
    net_moment: NDArray[np.float64] | None = None

    def __post_init__(self) -> None:
        require_non_negative_int(self.snapshot_id, field="snapshot_id")
        env_ids = require_env_ids(self.env_ids, field="env_ids")
        bodies = require_names(self.bodies, field="bodies", allow_empty=True)
        rows = len(env_ids)
        columns = len(bodies)
        require_bool_mask(
            self.active,
            field="active",
            rows=rows,
            columns=columns,
        )
        _require_float64_cube(
            self.force,
            field="force",
            rows=rows,
            columns=columns,
            depth=3,
        )
        if self.net_moment is not None:
            _require_float64_cube(
                self.net_moment,
                field="net_moment",
                rows=rows,
                columns=columns,
                depth=3,
            )


@dataclass(frozen=True, slots=True)
class ContactPointInfo:
    """L1 env-major raw contact point snapshot.

    Block ``i`` is ``counts[:i].sum() : counts[:i+1].sum()`` and belongs to
    ``env_ids[i]``.  ``body_a`` is the first/left body and ``body_b`` the
    second/right body; ``normal_a_to_b`` points from A to B and ``force_on_b``
    is the world force on ``body_b``.  ``impulse_on_b`` is derived as
    ``force_on_b * physics_dt``; MuJoCo has no independent per-contact impulse
    buffer.  ``physics_dt`` is one finite positive scalar for the whole record,
    not a policy control period.

    ``truncated`` is true when at least one env block hit ``max_points``; a
    truncated read is a sample and is not exhaustive.  ``separation``,
    ``friction`` and the collider names are optional and are ``None`` when the
    view cannot provide them.  ``efc_address`` is deliberately not exposed.
    """

    snapshot_id: int
    env_ids: NDArray[np.int64]
    counts: NDArray[np.int64]
    point_id: NDArray[np.int64]
    body_a: tuple[str, ...]
    body_b: tuple[str, ...]
    position: NDArray[np.float64]
    normal_a_to_b: NDArray[np.float64]
    force_on_b: NDArray[np.float64]
    impulse_on_b: NDArray[np.float64]
    physics_dt: float
    truncated: bool = False
    separation: NDArray[np.float64] | None = None
    friction: NDArray[np.float64] | None = None
    collider_a: tuple[str | None, ...] | None = None
    collider_b: tuple[str | None, ...] | None = None

    def __post_init__(self) -> None:
        require_non_negative_int(self.snapshot_id, field="snapshot_id")
        env_ids = require_env_ids(self.env_ids, field="env_ids")
        counts = require_counts(self.counts, field="counts", env_count=len(env_ids))
        total = int(counts.sum())
        require_point_ids(self.point_id, field="point_id", counts=counts)
        require_name_rows(self.body_a, field="body_a", rows=total)
        require_name_rows(self.body_b, field="body_b", rows=total)
        require_float64_matrix(self.position, field="position", rows=total, columns=3)
        require_float64_matrix(
            self.normal_a_to_b,
            field="normal_a_to_b",
            rows=total,
            columns=3,
        )
        require_float64_matrix(self.force_on_b, field="force_on_b", rows=total, columns=3)
        require_float64_matrix(
            self.impulse_on_b,
            field="impulse_on_b",
            rows=total,
            columns=3,
        )
        require_positive_float(self.physics_dt, field="physics_dt")
        require_bool(self.truncated, field="truncated")
        require_optional_float64_vector(self.separation, field="separation", rows=total)
        require_optional_float64_matrix(
            self.friction,
            field="friction",
            rows=total,
            columns=3,
        )
        require_optional_name_rows(self.collider_a, field="collider_a", rows=total)
        require_optional_name_rows(self.collider_b, field="collider_b", rows=total)


@dataclass(frozen=True, slots=True)
class BackendContactConfig:
    """Build-time request for raw contact capture; it declares no support.

    ``bodies`` is an exact scene-body filter in request order and never a group,
    regex, geom name or world body.  ``body_match`` filters L1 point rows only:
    ``"any"`` (default) keeps a point when either side is selected, ``"both"``
    keeps it only when both sides are selected.  L0 always aggregates every
    contact touching a reported body, so ``body_match`` never changes L0
    columns or values.  ``max_points`` is a per-env cap and requires
    ``point_info``; ``point_detail`` requires ``point_info``.  The all-default
    config captures nothing.
    """

    body_info: bool = False
    point_info: bool = False
    point_detail: bool = False
    bodies: tuple[str, ...] = ()
    body_match: Literal["any", "both"] = "any"
    max_points: int | None = None

    def __post_init__(self) -> None:
        body_info = require_bool(self.body_info, field="body_info")
        point_info = require_bool(self.point_info, field="point_info")
        point_detail = require_bool(self.point_detail, field="point_detail")
        bodies = require_names(self.bodies, field="bodies", allow_empty=True)
        body_match = require_body_match(self.body_match, field="body_match")
        max_points = require_optional_positive_int(self.max_points, field="max_points")
        if point_detail and not point_info:
            raise ContactContractError(
                field="point_detail",
                expected="False when point_info is False",
                actual="point_detail=True and point_info=False",
            )
        if max_points is not None and not point_info:
            raise ContactContractError(
                field="max_points",
                expected="point_info=True when max_points is set",
                actual="max_points is set and point_info=False",
            )
        if bodies and not (body_info or point_info):
            raise ContactContractError(
                field="bodies",
                expected="body_info or point_info=True when bodies is non-empty",
                actual="bodies is non-empty and both capture flags are False",
            )
        if body_match == "both" and not point_info:
            raise ContactContractError(
                field="body_match",
                expected='point_info=True when body_match is "both"',
                actual="body_match is 'both' and point_info=False",
            )
        if body_match == "both" and not bodies:
            raise ContactContractError(
                field="body_match",
                expected='a non-empty bodies filter when body_match is "both"',
                actual="body_match is 'both' and bodies is empty",
            )
