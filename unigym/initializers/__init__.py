"""Reset initializers (scene-preset face): registry + generic primitives.

The registry, the three-phase contract and the generic placement
primitives.
The robocasa builtin types now ship with the robocasa pack's code face
importing this package never needs a mounted pack.

Regular subpackage marker: import-linter's graph builder (grimp) skips
namespace subpackages, which would leave every module here out of the
contract graphs (same pattern as unigym/scripts/__init__.py).
"""

from unigym.initializers.base import (
    INITIALIZER_REGISTRY,
    CollisionPairConfig,
    InitializerBase,
    ProbeCapabilityError,
    ProbePose,
    ProbeConfig,
    ProbeResult,
    ResetOutcome,
    ResetPrimitives,
    build_initializer,
    normalize_initializer_spec,
    register,
    wrap_initializer_result,
)

__all__ = [
    "INITIALIZER_REGISTRY",
    "CollisionPairConfig",
    "InitializerBase",
    "ProbeCapabilityError",
    "ProbePose",
    "ProbeConfig",
    "ProbeResult",
    "ResetOutcome",
    "ResetPrimitives",
    "build_initializer",
    "normalize_initializer_spec",
    "register",
    "wrap_initializer_result",
]
