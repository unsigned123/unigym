"""The neutral evaluation view advertises no runtime query."""

from __future__ import annotations

import pytest

from unigym.evaluation import EnvView, EvalQueryUnavailableError


def test_env_view_reports_no_query_and_fails_fast() -> None:
    """A view never claims a query it cannot serve."""
    view = EnvView(record={}, obs=None, env_id=None, num_envs=1, backend="mujoco")
    try:
        assert view.has_query is False
        with pytest.raises(EvalQueryUnavailableError, match="no runtime query"):
            _ = view.query
    finally:
        view.close()
