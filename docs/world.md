# World and `World.flat()`

## Ownership

A `World` owns the **environment only**:

- the scene (`scene_preset` catalog reference, inline provider, or inline
  scene) and
- static scene primitives added through `World.add`.

A `World` never owns a robot, a spawn pose, an action layout or a policy
binding. Those tables belong to the `Run` / `RunConfig` layer:

- robot identity and asset (`Run(robot=<RobotProfile>, ...)`),
- root spawn (`Run(..., spawn={"pos": ...})`),
- the explicit action layout (`action_spec=`) and policy bindings
  (`policies=`).

`World.fragment()` emits only `scene_preset` (and `objects` for a declaration
that still carries one). Top-level `world_base` was removed in N1 and fails
fast; there is no compatibility shim. `Run(world=...)` merges the fragment
into the run config exactly once and marks the world built after the env
compiles.

## `World.flat()`

`World.flat()` is the robot-free flat-ground declaration used by examples and
tests. It is one static box instance named `ground` in a neutral inline scene;
it is not an engine asset. A run emits the inline `scene_preset` provider and
never a `world_base` key.

`World.add(..., dynamic=True)` is unsupported in N1: the neutral MuJoCo path
serves static scene primitives only, and the props runtime was removed. Adding
a dynamic object raises a teaching `NotImplementedError`; a run config that
still declares `objects:` or `content` fails at the run boundary.

## Scene composition

Scene composition is backend-owned. The MuJoCo backend composes the neutral
scene from its declared provider and MJCF documents; `<option>` inheritance
follows the include/attach rules in the backend. A pre-N1 `world_base` MJCF
composition is not part of this surface.
