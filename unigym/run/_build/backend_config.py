"""Run the selected component build callbacks and aggregate their requests.

This module is the composition-side owner of the build-time
:class:`~unigym.components.backend_config.BackendConfigurator` face.  It resolves
each selected external ``ComponentSpec``, invokes its ``configure_backend``
callback exactly once at ``ASSEMBLE`` (before the backend is constructed) and
merges the per-component contact requests into one validated
:class:`~unigym.contact_contract.BackendContactConfig`.

The collector is a local value: a callback failure discards it, and no
process-global configuration state is mutated.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING

import torch

from unigym._typing import JsonValue
from unigym.components.registry import COMPONENT_FACTORY_REGISTRY
from unigym.components.spec import CORE_COMPONENT_NAMES, ComponentSpec
from unigym.contact_contract import BackendContactConfig, ContactContractError
from unigym.errors import ConfigError

if TYPE_CHECKING:
    from unigym.run.spec import ComponentSelection

__all__ = ["configure_component_backends"]


class _BackendConfigCollector:
    """Accumulate the monotone union of every component contact request."""

    def __init__(self) -> None:
        self._body_info = False
        self._point_info = False
        self._point_detail = False
        self._bodies: list[str] = []
        self._all_bodies = False
        self._max_points: int | None = None
        self._point_requested = False
        self._contributors: list[str] = []

    def add(self, config: BackendContactConfig, *, component: str) -> None:
        """Fold one already-validated standalone request into the aggregate."""
        self._contributors.append(component)
        self._body_info = self._body_info or config.body_info
        self._point_info = self._point_info or config.point_info
        self._point_detail = self._point_detail or config.point_detail
        if config.body_info or config.point_info:
            if not config.bodies:
                self._all_bodies = True
            elif not self._all_bodies:
                for body in config.bodies:
                    if body not in self._bodies:
                        self._bodies.append(body)
        if config.point_info:
            if not self._point_requested:
                self._point_requested = True
                self._max_points = config.max_points
            elif config.max_points is None:
                self._max_points = None
            elif self._max_points is not None:
                self._max_points = max(self._max_points, config.max_points)

    def finish(self, *, config_path: str) -> BackendContactConfig | None:
        """Validate and return the aggregate, or ``None`` when nothing was asked."""
        if not (self._body_info or self._point_info):
            return None
        bodies = () if self._all_bodies else tuple(self._bodies)
        try:
            return BackendContactConfig(
                body_info=self._body_info,
                point_info=self._point_info,
                point_detail=self._point_detail,
                bodies=bodies,
                body_match="any",
                max_points=self._max_points,
            )
        except ContactContractError as err:
            contributors = ", ".join(self._contributors)
            raise ConfigError(
                f"{config_path}: aggregated component contact request from "
                f"[{contributors}] is invalid: {err}"
            ) from err


class _ComponentBackendConfigurator:
    """One selected component's sealed build-time backend face."""

    __slots__ = (
        "_collector",
        "_pack",
        "_name",
        "_num_envs",
        "_device",
        "_policy_dt",
        "_options",
        "_sealed",
    )

    def __init__(
        self,
        collector: _BackendConfigCollector,
        spec: ComponentSpec,
        options: Mapping[str, JsonValue],
        *,
        num_envs: int,
        device: torch.device,
        policy_dt: float,
    ) -> None:
        self._collector = collector
        self._pack = spec.pack
        self._name = spec.name
        self._num_envs = num_envs
        self._device = device
        self._policy_dt = policy_dt
        self._options = options
        self._sealed = False

    @property
    def pack(self) -> str:
        """The declaring pack name."""
        return self._pack

    @property
    def name(self) -> str:
        """The selected external component name."""
        return self._name

    @property
    def num_envs(self) -> int:
        """The resolved environment count."""
        return self._num_envs

    @property
    def device(self) -> torch.device:
        """The resolved compute device."""
        return self._device

    @property
    def policy_dt(self) -> float:
        """The resolved policy control period."""
        return self._policy_dt

    @property
    def options(self) -> Mapping[str, JsonValue]:
        """The deep-frozen selection options for this component."""
        return self._options

    def request_contact_capture(
        self,
        *,
        body_info: bool = False,
        point_info: bool = False,
        point_detail: bool = False,
        bodies: Sequence[str] = (),
        max_points: int | None = None,
    ) -> None:
        """Validate one standalone request and fold it into the aggregate."""
        if self._sealed:
            raise RuntimeError(
                f"component {self._name!r} BackendConfigurator is sealed; contact "
                "capture must be requested inside configure_backend"
            )
        if isinstance(bodies, (str, bytes)) or not isinstance(bodies, Sequence):
            raise ContactContractError(
                field="bodies",
                expected="a sequence of scene body names",
                actual=type(bodies).__name__,
            )
        config = BackendContactConfig(
            body_info=body_info,
            point_info=point_info,
            point_detail=point_detail,
            bodies=tuple(bodies),
            body_match="any",
            max_points=max_points,
        )
        self._collector.add(config, component=self._name)

    def _seal(self) -> None:
        """Reject any later request once the owning callback has returned."""
        self._sealed = True


def configure_component_backends(
    *,
    selections: Sequence[ComponentSelection],
    num_envs: int,
    device: torch.device,
    policy_dt: float,
    config_path: str,
) -> BackendContactConfig | None:
    """Run every selected ``configure_backend`` callback once and aggregate.

    Returns the validated contact request, or ``None`` when no selected
    component declared a contact request.  Failures raise :class:`ConfigError`
    naming the config path and component; later callbacks do not run.
    """
    collector = _BackendConfigCollector()
    for selection in selections:
        if selection.name in CORE_COMPONENT_NAMES:
            continue
        spec = COMPONENT_FACTORY_REGISTRY.get(selection.name)
        if spec is None:
            raise ConfigError(
                f"{config_path}: component {selection.name!r} is no longer "
                f"registered; known components are {sorted(COMPONENT_FACTORY_REGISTRY)}"
            )
        callback = spec.configure_backend
        if callback is None:
            continue
        face = _ComponentBackendConfigurator(
            collector,
            spec,
            selection.options,
            num_envs=num_envs,
            device=device,
            policy_dt=policy_dt,
        )
        try:
            result = callback(face)
        except Exception as err:
            raise ConfigError(
                f"{config_path}: component {spec.name!r} configure_backend failed: {err}"
            ) from err
        if result is not None:
            raise ConfigError(
                f"{config_path}: component {spec.name!r} configure_backend must "
                f"return None, got {type(result).__name__}"
            )
        face._seal()
    return collector.finish(config_path=config_path)
