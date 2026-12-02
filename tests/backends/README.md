# tests/backends

Backend-local tests. The only current backend subdirectory is `mujoco`; it runs
only in that backend's environment.

This directory is outside the default `testpaths`; run a backend lane
explicitly (`python tools/ci/run_lane.py --lane mujoco`).
