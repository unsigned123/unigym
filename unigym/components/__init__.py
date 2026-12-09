"""Phase-ordered components driven by the runner over a neutral backend.

The base import exports the structural protocol, runtime context, registry and
the bounded debug trace.  The external-component contract adds the frozen
spec, build context and namespaced value scope.  Concrete action, observation,
condition, reset and output components live in their own modules and are not
imported here.
"""

from __future__ import annotations

from .action_write import (
    ActionConflictError,
    ActionTrace,
    ActionWriteContextError,
    ActionWriteHook,
    ActionWriteMethod,
    ActionWritePhaseError,
    ActionWritePolicy,
    ActionWriteRecorder,
    ActionWriteResult,
    ActionWriteStamp,
    ActionWriter,
    BoundActionWriter,
)
from .control import (
    CONTROL_REQUEST_PREFIX,
    BoundControlRequestChannel,
    ControlAuthorizationError,
    ControlRequestChannel,
    ControlRequestDispatcher,
    ControlRequestError,
    ControlRequestKind,
    ResetRequest,
    TerminalRequest,
    control_request_name,
    request_capabilities,
    validate_request_output_order,
)
from .backend_config import BackendConfigurator, ConfigureBackend
from .base import (
    BeforeReset,
    Component,
    ComponentHook,
    ComponentPhase,
    ComponentRegistry,
    ComponentResult,
    ComponentStamp,
    ComponentTrace,
    RESET_DUE_VALUE,
    RunnerContext,
    SubstepControl,
)
from .errors import (
    ComponentDependencyError,
    ComponentOrderError,
    ComponentRegistrationError,
    ComponentVersionError,
)
from .spec import (
    COMPONENT_API,
    CORE_COMPONENT_NAMES,
    ComponentBuildContext,
    ComponentFactory,
    ComponentProfile,
    ComponentSpec,
    ComponentValueScope,
)

__all__ = [
    "CONTROL_REQUEST_PREFIX",
    "BoundControlRequestChannel",
    "ControlAuthorizationError",
    "ControlRequestChannel",
    "ControlRequestDispatcher",
    "ControlRequestError",
    "ControlRequestKind",
    "ResetRequest",
    "TerminalRequest",
    "control_request_name",
    "request_capabilities",
    "validate_request_output_order",
    "ActionConflictError",
    "ActionTrace",
    "ActionWriteContextError",
    "ActionWriteHook",
    "ActionWriteMethod",
    "ActionWritePhaseError",
    "ActionWritePolicy",
    "ActionWriteRecorder",
    "ActionWriteResult",
    "ActionWriteStamp",
    "ActionWriter",
    "BackendConfigurator",
    "BeforeReset",
    "BoundActionWriter",
    "COMPONENT_API",
    "CORE_COMPONENT_NAMES",
    "Component",
    "ComponentBuildContext",
    "ComponentDependencyError",
    "ComponentOrderError",
    "ComponentFactory",
    "ComponentHook",
    "ComponentPhase",
    "ComponentProfile",
    "ComponentRegistry",
    "ComponentRegistrationError",
    "ComponentResult",
    "ComponentSpec",
    "ComponentStamp",
    "ComponentTrace",
    "ComponentValueScope",
    "ComponentVersionError",
    "ConfigureBackend",
    "RESET_DUE_VALUE",
    "RunnerContext",
    "SubstepControl",
]
