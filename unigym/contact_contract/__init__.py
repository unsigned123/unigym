"""Neutral, engine-free contact contract (``CONTRACT_API_VERSION = 2``).

This package is a pure leaf: it imports only the standard library, numpy and
its own modules.  It describes raw contact snapshots and a build-time capture
request; it does not own groups, aggregation, projection, observations or a
backend verb.
"""

from __future__ import annotations

from unigym.contact_contract.data import (
    BackendContactConfig,
    ContactBodyInfo,
    ContactPointInfo,
)
from unigym.contact_contract.validation import ContactContractError

CONTRACT_API_VERSION = 2

__all__ = [
    "CONTRACT_API_VERSION",
    "BackendContactConfig",
    "ContactBodyInfo",
    "ContactContractError",
    "ContactPointInfo",
]
