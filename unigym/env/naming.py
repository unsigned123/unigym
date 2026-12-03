"""Robot-agnostic naming helpers (pure string logic, unit-testable).

Pure string / torch-free functions consumed by backend composition and
unit-testable locally without an engine environment.
"""

from __future__ import annotations

ENV_REGEX_NS = "{ENV_REGEX_NS}"
"""The per-env clone namespace prefix (``{ENV_REGEX_NS}``)."""
