"""Neutral, engine-free backend contract (``CONTRACT_API_VERSION = 1``).

The contract defines a backend as a pure steppable physics engine: it owns
``read``, ``write``, ``step``, ``on_reset`` and ``close``, and exposes immutable
capability/settings plus pure scene, articulation and prop descriptors.  It has
no observation, query, policy-timing or reset-selection concept.

Importing this package must load neither a physics engine nor torch.  The older
``unigym.env.backends`` contract stays live until the runner is cut over; new
code imports from here.
"""

from __future__ import annotations

from unigym.backend_contract.articulation import BackendArticulation
from unigym.backend_contract.backend import Backend
from unigym.backend_contract.capabilities import BackendCapabilities
from unigym.backend_contract.errors import (
    BackendClosedError,
    BackendContractError,
    BackendInvariantError,
    CapabilityNotSupported,
    InvalidBackendRequest,
    UnknownEntityError,
)
from unigym.backend_contract.props import (
    BackendProp,
    PropDescription,
    PropKind,
)
from unigym.backend_contract.read import (
    READ_REQUIRED_KEYS,
    ReadKind,
    ReadRequest,
    ReadResult,
    validate_read_result,
)
from unigym.backend_contract.scene import (
    BackendScene,
    SceneDescription,
    SceneEntity,
)
from unigym.backend_contract.settings import (
    BackendSettings,
    EnvIds,
    normalize_env_ids,
)
from unigym.backend_contract.write import (
    ActuatorTargetWrite,
    JointStateWrite,
    ModelParameterWrite,
    RootStateWrite,
    WriteKind,
    WriteReceipt,
    WriteRequest,
    validate_write_request,
)

CONTRACT_API_VERSION = 1

__all__ = [
    "CONTRACT_API_VERSION",
    "READ_REQUIRED_KEYS",
    "ActuatorTargetWrite",
    "Backend",
    "BackendArticulation",
    "BackendCapabilities",
    "BackendClosedError",
    "BackendContractError",
    "BackendInvariantError",
    "BackendProp",
    "BackendScene",
    "BackendSettings",
    "CapabilityNotSupported",
    "EnvIds",
    "InvalidBackendRequest",
    "JointStateWrite",
    "ModelParameterWrite",
    "PropDescription",
    "PropKind",
    "ReadKind",
    "ReadRequest",
    "ReadResult",
    "RootStateWrite",
    "SceneDescription",
    "SceneEntity",
    "UnknownEntityError",
    "WriteKind",
    "WriteReceipt",
    "WriteRequest",
    "normalize_env_ids",
    "validate_read_result",
    "validate_write_request",
]
