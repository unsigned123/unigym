"""Fixture external component pack for the integration lane.

The manifest declares the ``counter`` component; the pack entrypoint registers
the dynamic ``observer`` component and one profile over both.  The globals let
the integration test observe hook counts across the in-process build.
"""

from __future__ import annotations

from unigym.components import ComponentProfile, ComponentSpec, ComponentValueScope
from unigym.pack_api import register_component, register_component_profile

TICK_COUNT = 0
CLOSE_COUNT = 0
BUILD_ORDER: list[str] = []
CONFIGURE_CALLS: list[str] = []
FACTORY_CALLS: list[str] = []


class _Counter:
    name = "acme_component.counter"
    phase = "after_step"
    priority = 0
    requires: tuple[str, ...] = ()

    def __init__(self, scope: ComponentValueScope) -> None:
        self._scope = scope

    def on_tick(self, ctx) -> None:
        global TICK_COUNT
        TICK_COUNT += 1
        self._scope.publish("ticks", {"tick": ctx.tick})

    def after_reset(self, ctx) -> None:
        del ctx

    def on_close(self, ctx) -> None:
        del ctx
        global CLOSE_COUNT
        CLOSE_COUNT += 1


class _Observer:
    name = "acme_component.observer"
    phase = "after_step"
    priority = 10
    requires: tuple[str, ...] = ("acme_component.counter",)

    def __init__(self, scope: ComponentValueScope) -> None:
        self._scope = scope

    def on_tick(self, ctx) -> None:
        seen = ctx.value_store.get("component/acme_component.counter/ticks")
        self._scope.publish("seen", {"seen": seen is not None})

    def after_reset(self, ctx) -> None:
        del ctx

    def on_close(self, ctx) -> None:
        del ctx
        global CLOSE_COUNT
        CLOSE_COUNT += 1


def _counter_factory(context) -> _Counter:
    FACTORY_CALLS.append(context.name)
    BUILD_ORDER.append("factory")
    if bool(context.options.get("raise_factory")):
        raise RuntimeError("factory boom")
    return _Counter(context.values)


def _observer_factory(context) -> _Observer:
    return _Observer(context.values)


def _configure_counter(build) -> None:
    CONFIGURE_CALLS.append(build.name)
    BUILD_ORDER.append("configure")
    if bool(build.options.get("raise_configure")):
        raise RuntimeError("configure boom")
    if bool(build.options.get("contact")):
        build.request_contact_capture(body_info=True)


counter_spec = ComponentSpec(
    pack="acme_component",
    name="acme_component.counter",
    phase="after_step",
    priority=0,
    factory=_counter_factory,
    configure_backend=_configure_counter,
)

observer_spec = ComponentSpec(
    pack="acme_component",
    name="acme_component.observer",
    phase="after_step",
    priority=10,
    factory=_observer_factory,
    requires=("acme_component.counter",),
)


def register(context) -> None:
    del context
    register_component(observer_spec)
    register_component_profile(
        ComponentProfile(
            pack="acme_component",
            name="acme_component.stack",
            components=("acme_component.counter", "acme_component.observer"),
        )
    )
