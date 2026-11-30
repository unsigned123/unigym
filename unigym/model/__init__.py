"""Engine-neutral model IR and its collections.

Importing this package must stay light: no mujoco, no torch.  Backend
providers import their native engine only inside their methods.
"""

from __future__ import annotations

from .diff import ModelDiff
from .edit import (
    BodyEdit,
    BodyEditHandle,
    GeomEdit,
    GeomEditHandle,
    ModelEditResult,
    ModelEditor,
)
from .errors import (
    ModelEditCapabilityError,
    ModelEditError,
    ModelIRError,
    ModelSetError,
    StaleModelError,
    UnknownExtensionError,
)
from .ir import (
    Actuator,
    Body,
    Camera,
    EqSlot,
    Geom,
    GeomContact,
    GeomGroup,
    Joint,
    Material,
    MjExt,
    ModelExt,
    ModelIR,
    Site,
    Texture,
    UnparsedExt,
    UsdExt,
)
from .set import ModelSet
from .table import Table

from unigym.sites import SiteEntry, SiteConfig

__all__ = [
    "Actuator",
    "Body",
    "BodyEdit",
    "BodyEditHandle",
    "Camera",
    "EqSlot",
    "Geom",
    "GeomContact",
    "GeomEdit",
    "GeomEditHandle",
    "GeomGroup",
    "Joint",
    "Material",
    "MjExt",
    "ModelDiff",
    "ModelEditCapabilityError",
    "ModelEditError",
    "ModelEditResult",
    "ModelEditor",
    "ModelExt",
    "ModelIR",
    "ModelIRError",
    "ModelSet",
    "ModelSetError",
    "Site",
    "SiteEntry",
    "SiteConfig",
    "StaleModelError",
    "Table",
    "Texture",
    "UnknownExtensionError",
    "UnparsedExt",
    "UsdExt",
]
