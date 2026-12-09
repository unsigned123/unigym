"""Real MuJoCo backend fixtures over the shared tiny MJCF asset."""

from __future__ import annotations

import os

os.environ.setdefault("MUJOCO_GL", "egl")

ARTICULATION = "tiny"
CONTROL = "tiny"
JOINT_ORDER = ("elbow", "shoulder")
KP = 20.0
KD = 1.0
