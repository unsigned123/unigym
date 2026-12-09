"""The narrow build-time backend face carried by one component callback.

A :class:`~unigym.components.spec.ComponentSpec` may declare one
:data:`ConfigureBackend` callable.  The core invokes it once per selected
component at ``ASSEMBLE``, before the neutral backend is constructed, with a
:class:`BackendConfigurator` face.  The face exposes only build identity facts
and explicit request methods; it carries no backend, scene, value store, runner,
writer, logger, action writer, control channel, env ids or metadata bag.

The callback returns ``None``.  Its requests are aggregated into one build
request; the face is sealed after the callback returns, so a retained reference
cannot mutate the aggregate later.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Protocol, TypeAlias, runtime_checkable

import torch

from unigym._typing import JsonValue

__all__ = ["BackendConfigurator", "ConfigureBackend"]


@runtime_checkable
class BackendConfigurator(Protocol):
    """The complete build-time backend face exposed to one component callback."""

    @property
    def pack(self) -> str:
        """The declaring pack name."""
        ...

    @property
    def name(self) -> str:
        """The selected external component name."""
        ...

    @property
    def num_envs(self) -> int:
        """The resolved environment count."""
        ...

    @property
    def device(self) -> torch.device:
        """The resolved compute device."""
        ...

    @property
    def policy_dt(self) -> float:
        """The resolved policy control period."""
        ...

    @property
    def options(self) -> Mapping[str, JsonValue]:
        """The deep-frozen selection options for this component."""
        ...

    def request_contact_capture(
        self,
        *,
        body_info: bool = False,
        point_info: bool = False,
        point_detail: bool = False,
        bodies: Sequence[str] = (),
        max_points: int | None = None,
    ) -> None:
        """Request raw contact capture for this run; additive and idempotent."""
        ...


ConfigureBackend: TypeAlias = Callable[[BackendConfigurator], None]
"""One build-time backend configuration callback returning ``None``."""
