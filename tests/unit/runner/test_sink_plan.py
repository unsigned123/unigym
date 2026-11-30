"""Sink selection normalization and eager custom-factory resolution."""

from __future__ import annotations

import pytest

from unigym.errors import ConfigError
from unigym.runner.sinks.declarations import (
    CollectSinkConfig,
    SinkConfig,
    resolve_sink_plan,
)


def _plan(**overrides):
    kwargs = {
        "sinks": None,
        "custom_sink": None,
        "runner_kind": "sync",
        "config_path": "run.yaml",
    }
    kwargs.update(overrides)
    return resolve_sink_plan(**kwargs)


def test_absent_selection_keeps_the_single_collect_sink():
    """The historical default is one built-in collect sink."""
    plan = _plan()

    assert len(plan.selections) == 1
    assert isinstance(plan.selections[0], CollectSinkConfig)
    assert plan.factories == (None,)


def test_shorthand_custom_sink_is_the_sole_sink():
    """The singular ``sink:`` declaration becomes the whole chain."""
    custom = SinkConfig(factory=lambda ctx: ctx)
    plan = _plan(custom_sink=custom)

    assert plan.selections == (custom,)
    assert plan.factories == (custom.factory,)


def test_explicit_sinks_win_over_the_shorthand():
    """An explicit ``sinks:`` list is used as declared."""
    custom = SinkConfig(factory=lambda ctx: ctx)
    collect = CollectSinkConfig()
    plan = _plan(sinks=(collect, custom), custom_sink=custom)

    assert plan.selections == (collect, custom)
    assert plan.factories == (None, custom.factory)


def test_external_runner_has_an_empty_plan():
    """An external run owns no sink chain."""
    plan = _plan(custom_sink=SinkConfig(factory=lambda ctx: ctx), runner_kind="external")

    assert plan.selections == ()
    assert plan.factories == ()


def test_custom_factory_is_resolved_before_env_allocation():
    """A bad factory path fails at planning time."""
    with pytest.raises(ConfigError, match="could not be imported"):
        _plan(sinks=(SinkConfig(factory="no_such_module_xyz:make"),))
