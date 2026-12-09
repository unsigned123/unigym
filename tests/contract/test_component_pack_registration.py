"""Contract for external component registration surfaces.

The spec/build/scope records are public, the factory registry is the one
process-global name table, and ``unigym.pack_api`` exposes the lazy wrapper
without importing torch or pack Python at import time.
"""

from __future__ import annotations

import pytest

import unigym.pack_api as pack_api
from unigym.components import (
    COMPONENT_API,
    CORE_COMPONENT_NAMES,
    BackendConfigurator,
    ComponentBuildContext,
    ComponentFactory,
    ComponentProfile,
    ComponentSpec,
    ComponentValueScope,
    ConfigureBackend,
)
from unigym.components.registry import (
    COMPONENT_FACTORY_REGISTRY,
    component_origin,
    component_providers,
    register_component,
    restore_component_registry,
    snapshot_component_registry,
)
from unigym.registration import RegistrationPhase, enter_phase


@pytest.fixture(autouse=True)
def _isolate_component_registry():
    """Restore the process-global component registry after every test."""
    snapshot = snapshot_component_registry()
    yield
    restore_component_registry(snapshot)


def _factory(ctx: ComponentBuildContext):
    return None


def _spec(name: str = "acme.reward") -> ComponentSpec:
    return ComponentSpec(
        pack="acme",
        name=name,
        phase="after_step",
        priority=0,
        factory=_factory,
    )


def test_public_component_records_are_exported() -> None:
    """The spec, context, scope and factory alias are public names."""
    for public in (
        COMPONENT_API,
        CORE_COMPONENT_NAMES,
        BackendConfigurator,
        ComponentBuildContext,
        ComponentFactory,
        ComponentProfile,
        ComponentSpec,
        ComponentValueScope,
        ConfigureBackend,
    ):
        assert public is not None
    assert "action" in CORE_COMPONENT_NAMES


def test_pack_api_exposes_lazy_component_wrappers() -> None:
    """The pack API re-exports the component wrappers by name."""
    assert callable(pack_api.register_component)
    assert callable(pack_api.register_component_profile)
    assert "register_component" in pack_api.__all__
    assert "register_component_profile" in pack_api.__all__


def test_pack_api_wrapper_registers_the_same_spec() -> None:
    """The lazy wrapper delegates to the component registry owner."""
    enter_phase(RegistrationPhase.ACTIVATE)
    spec = _spec()

    assert pack_api.register_component(spec) is spec
    assert COMPONENT_FACTORY_REGISTRY["acme.reward"] is spec
    assert component_origin("acme.reward").kind == "unknown"
    assert [ref.name for ref in component_providers("component")] == ["acme.reward"]


def test_registry_module_owner_holds_the_single_table() -> None:
    """Registration through the owner module is observable through the table."""

    def first(ctx):
        return None

    def second(ctx):
        return None

    enter_phase(RegistrationPhase.ACTIVATE)
    register_component(
        ComponentSpec(pack="acme", name="acme.one", phase="after_step", priority=0, factory=first)
    )
    register_component(
        ComponentSpec(pack="acme", name="acme.two", phase="after_step", priority=0, factory=second)
    )

    assert sorted(COMPONENT_FACTORY_REGISTRY) == ["acme.one", "acme.two"]


import sys

import yaml

from unigym.components import ComponentRegistrationError, ComponentVersionError
from unigym.components.registry import component_profile
from unigym.pack_api import Face, ItemStatus, discover
from unigym.packs import PackError


def _write_pack(
    root,
    document: dict[str, object],
    modules: dict[str, str],
) -> None:
    root.mkdir(parents=True, exist_ok=True)
    (root / "unigym.pack.yaml").write_text(
        yaml.safe_dump(document, sort_keys=False), encoding="utf-8"
    )
    for module_name, source in modules.items():
        package = root / "python" / module_name
        package.mkdir(parents=True, exist_ok=True)
        (package / "__init__.py").write_text(source, encoding="utf-8")
        sys.modules.pop(module_name, None)


def _component_manifest(
    name: str,
    *,
    providers: list[dict[str, object]] | None = None,
    entrypoint: str | None = None,
    requires: dict[str, str] | None = None,
    api: int = 1,
) -> dict[str, object]:
    document: dict[str, object] = {
        "schema": "unigym.pack/1",
        "name": name,
        "version": "1.0.0",
        "api": api,
        "trust": "code",
        "provides": {"providers": providers or []},
    }
    if entrypoint is not None:
        document["entrypoint"] = entrypoint
    if requires is not None:
        document["requires"] = requires
    return document


_SUCCESS_MODULE = """
from __future__ import annotations

from unigym.components import ComponentProfile, ComponentSpec
from unigym.pack_api import register_component, register_component_profile


def _reward(ctx):
    return None


def _dynamic(ctx):
    return None


reward_spec = ComponentSpec(
    pack="{pack}",
    name="{pack}.reward",
    phase="after_step",
    priority=0,
    factory=_reward,
)


def register(context):
    register_component(
        ComponentSpec(
            pack="{pack}",
            name="{pack}.dynamic",
            phase="after_step",
            priority=10,
            factory=_dynamic,
        )
    )
    register_component_profile(
        ComponentProfile(
            pack="{pack}",
            name="{pack}.stack",
            components=("{pack}.dynamic", "{pack}.reward"),
        )
    )
"""


def test_manifest_component_provider_registers_with_provenance(tmp_path) -> None:
    """A manifest item and a pack-code registration both report REGISTERED."""
    name = "acme_comp_success"
    module = "acme_comp_success_module"
    _write_pack(
        tmp_path / name,
        _component_manifest(
            name,
            providers=[
                {"id": f"{name}.reward", "kind": "component", "entrypoint": f"{module}:reward_spec"}
            ],
            entrypoint=f"{module}:register",
        ),
        {module: _SUCCESS_MODULE.format(pack=name)},
    )

    runtime = discover([tmp_path / name])
    activated = runtime.activate(name)

    item = activated.item(Face.PROVIDERS, f"{name}.reward")
    assert item.status is ItemStatus.REGISTERED
    assert component_origin(f"{name}.reward").kind == "manifest"
    assert component_origin(f"{name}.dynamic").kind == "pack-code"
    assert component_profile(f"{name}.stack").components == (
        f"{name}.dynamic",
        f"{name}.reward",
    )
    assert set(COMPONENT_FACTORY_REGISTRY) >= {f"{name}.reward", f"{name}.dynamic"}


def test_spec_may_carry_a_configure_backend_callback_without_invoking_it(tmp_path) -> None:
    """A manifest spec may declare a build-time callback; activation stays inert."""
    name = "acme_comp_configure"
    module = "acme_comp_configure_module"
    source = """
from unigym.components import ComponentSpec

CONFIGURE_CALLS = []


def _configure(build):
    CONFIGURE_CALLS.append(build)


def _reward(ctx):
    return None


reward_spec = ComponentSpec(
    pack="{pack}",
    name="{pack}.reward",
    phase="after_step",
    priority=0,
    factory=_reward,
    configure_backend=_configure,
)
""".format(pack=name)
    _write_pack(
        tmp_path / name,
        _component_manifest(
            name,
            providers=[
                {"id": f"{name}.reward", "kind": "component", "entrypoint": f"{module}:reward_spec"}
            ],
        ),
        {module: source},
    )

    discover([tmp_path / name]).activate(name)

    registered = sys.modules[module]
    assert callable(registered.reward_spec.configure_backend)
    assert registered.CONFIGURE_CALLS == []


def test_resource_backed_component_item_is_rejected(tmp_path) -> None:
    """A kind: component item is entrypoint-only."""
    root = tmp_path / "acme_comp_resource"
    (root).mkdir()
    (root / "spec.yaml").write_text("kind: fixture\n", encoding="utf-8")
    _write_pack(
        tmp_path / "acme_comp_resource",
        _component_manifest(
            "acme_comp_resource",
            providers=[
                {
                    "id": "acme_comp_resource.reward",
                    "kind": "component",
                    "resource": "spec.yaml",
                }
            ],
        ),
        {},
    )

    with pytest.raises(PackError, match="entrypoint-backed only"):
        discover([tmp_path / "acme_comp_resource"]).activate("acme_comp_resource")


def test_component_item_rejects_params(tmp_path) -> None:
    """Component options belong to the run config/profile, not the manifest."""
    name = "acme_comp_params"
    module = "acme_comp_params_module"
    _write_pack(
        tmp_path / name,
        _component_manifest(
            name,
            providers=[
                {
                    "id": f"{name}.reward",
                    "kind": "component",
                    "entrypoint": f"{module}:reward_spec",
                    "params": {"weight": 1},
                }
            ],
        ),
        {module: _SUCCESS_MODULE.format(pack=name)},
    )

    with pytest.raises(PackError, match="cannot declare 'params:'"):
        discover([tmp_path / name])


def test_component_provider_requires_pack_api_one(tmp_path) -> None:
    """A pack declaring a component provider must declare api == 1."""
    name = "acme_comp_api"
    module = "acme_comp_api_module"
    _write_pack(
        tmp_path / name,
        _component_manifest(
            name,
            api=2,
            providers=[
                {"id": f"{name}.reward", "kind": "component", "entrypoint": f"{module}:reward_spec"}
            ],
        ),
        {module: _SUCCESS_MODULE.format(pack=name)},
    )

    with pytest.raises(PackError, match="api == 1"):
        discover([tmp_path / name])


def test_manifest_item_id_must_equal_spec_name(tmp_path) -> None:
    """The provider id and the returned spec name must agree."""
    name = "acme_comp_mismatch"
    module = "acme_comp_mismatch_module"
    source = """
from unigym.components import ComponentSpec


def _reward(ctx):
    return None


reward_spec = ComponentSpec(
    pack="{pack}",
    name="{pack}.other",
    phase="after_step",
    priority=0,
    factory=_reward,
)
""".format(pack=name)
    _write_pack(
        tmp_path / name,
        _component_manifest(
            name,
            providers=[
                {"id": f"{name}.reward", "kind": "component", "entrypoint": f"{module}:reward_spec"}
            ],
        ),
        {module: source},
    )

    with pytest.raises(PackError, match="must equal the provider id"):
        discover([tmp_path / name]).activate(name)


def test_component_item_target_must_be_a_spec(tmp_path) -> None:
    """An entrypoint resolving to a bare factory is not a component spec."""
    name = "acme_comp_target"
    module = "acme_comp_target_module"
    source = '"""Bare factory, not a spec."""\n\ndef reward_spec(ctx):\n    return None\n'
    _write_pack(
        tmp_path / name,
        _component_manifest(
            name,
            providers=[
                {"id": f"{name}.reward", "kind": "component", "entrypoint": f"{module}:reward_spec"}
            ],
        ),
        {module: source},
    )

    with pytest.raises(PackError, match="must be a ComponentSpec"):
        discover([tmp_path / name]).activate(name)


def test_component_requires_unigym_is_checked_before_activation(tmp_path) -> None:
    """An incompatible manifest range fails before pack Python is imported."""
    name = "acme_comp_requires"
    module = "acme_comp_requires_module"
    _write_pack(
        tmp_path / name,
        _component_manifest(
            name,
            requires={"unigym": ">=99.0"},
            entrypoint=f"{module}:register",
        ),
        {module: "def register(context):\n    return None\n"},
    )

    with pytest.raises(ComponentVersionError, match="requires unigym"):
        discover([tmp_path / name]).activate(name)
    assert module not in sys.modules


def test_failed_activation_rolls_back_components_profiles_and_origins(tmp_path) -> None:
    """A later bad manifest item removes dynamic registrations and profiles."""
    name = "acme_comp_rollback"
    module = "acme_comp_rollback_module"
    source = _SUCCESS_MODULE.format(pack=name).replace(
        f'name="{name}.reward"', f'name="{name}.wrong"'
    )
    _write_pack(
        tmp_path / name,
        _component_manifest(
            name,
            providers=[
                {"id": f"{name}.reward", "kind": "component", "entrypoint": f"{module}:reward_spec"}
            ],
            entrypoint=f"{module}:register",
        ),
        {module: source},
    )

    runtime = discover([tmp_path / name])
    with pytest.raises(PackError, match="must equal the provider id"):
        runtime.activate(name)

    assert f"{name}.dynamic" not in COMPONENT_FACTORY_REGISTRY
    assert f"{name}.reward" not in COMPONENT_FACTORY_REGISTRY
    with pytest.raises(ComponentRegistrationError, match="unknown component profile"):
        component_profile(f"{name}.stack")
