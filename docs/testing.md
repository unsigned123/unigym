# Testing in unigym-core

Status: normative test policy. The suite is being migrated to this structure;
some directories, markers and commands described here may not exist yet. Follow
this document for all new tests. Do not create a parallel ad-hoc test layout
while the migration is in progress.

Audience: contributors and coding agents.

Reading order:

1. `AGENTS.md` — type, optional-dependency and code-quality rules.
2. This document — test design, test operations and red-test policy.
3. `ci/compat.toml` — the lane registry: supported environments and test selectors.
4. The design/plan record for the change you are making.

If this document and an existing test disagree, stop and investigate. Do not
silently rewrite the test to match current behavior. Existing tests are
contracts unless the contract is intentionally changed.

## 0. TL;DR

- Tests protect behavior, not implementation details.
- Fast feedback is local; the full environment matrix belongs to CI/CD.
- `tests/unit/**` mirrors the product domain tree for basic correctness.
- `tests/contract`, `tests/conformance`, `tests/integration` and `tests/meta`
  are flat, behavior-oriented suites.
- `tests/backends/<backend>/**` runs only in that backend's environment and is
  outside the default `testpaths`.
- Directory structure supplies most markers automatically. Hand-write only
  resource or capability markers.
- Do not hand-maintain a complete test table. Generate a catalog from pytest
  collection.
- A red test is information. Never delete it, skip it, weaken it or hide it just
  to make CI green.
- When in doubt, stop and ask. "Make it green" is not a diagnosis.

## 1. Precedence and sources of truth

| Question | Authority |
| --- | --- |
| Type annotations, optional imports, code quality | `AGENTS.md` |
| Test layers, markers, commands, red-test handling | this document |
| Supported Python/dependency/backend combinations | `ci/compat.toml` |
| Why the architecture exists | design docs and plan records |
| What the code currently does | the tests, unless a test is proven wrong |
| What tests exist and where | generated test catalog |

Rules:

- Tests are the source of truth for behavior, not a catalog file.
- A hand-written test table is not authoritative and must not be added.
- If a test is red, the default presumption is that the product code is wrong.
- If the contract itself changed intentionally, update the design/contract and
  the test together, with explicit review.

## 2. Testing principles

1. **Behavior over implementation.**
   Test the public contract: inputs, outputs, errors, state transitions and
   observable side effects. Do not assert private helper calls or internal data
   layout.

2. **Lowest layer that can prove the behavior.**
   Prefer unit, then contract, then conformance, then integration. Do not use a
   running simulator to prove pure data logic.

3. **One reason to fail.**
   A test should fail for one clear behavioral reason. Use parametrization for
   table-like variations instead of copying the same test body.

4. **Fast by default, complete in CI.**
   The edit loop must stay small. Heavy processes, real backends and external
   environments run in explicit lanes, not in every local run.

5. **Deterministic and isolated.**
   No sleeps, no network, no reliance on test order, no shared mutable global
   state, no ambient GPU selection, no machine-specific paths.

6. **Loud failure.**
   If a required dependency or capability is absent, fail with a useful message.
   Local optional-environment skips are allowed only when explicitly not
   required; strict CI must fail.

7. **No hidden debt.**
   A permanent skip, a broad `xfail`, a growing baseline or a weakened tolerance
   is architectural debt. It needs an owner and a removal plan.

8. **Tests are code.**
   Test changes receive the same review scrutiny as product changes. A test is
   not a scratch file.

## 3. Layers

| Layer | Directory | Purpose | Default local suite |
| --- | --- | --- | --- |
| L0 smoke | `tests/smoke` | install, import, public names, tiny end-to-end | yes |
| L1 unit | `tests/unit` | pure logic and basic correctness; mirrors product domains | yes |
| L2 contract | `tests/contract` | public API, protocols, config contracts, fail-fast behavior | yes |
| L3 conformance | `tests/conformance` | cross-backend behavior using the fake backend | yes |
| L4 backend | `tests/backends/<backend>` | one real backend's implementation behavior | no |
| L5 integration | `tests/integration` | CLI, daemon, real subprocesses, heavy paths | no |
| L6 meta | `tests/meta` | markers, imports, stubs, env provider, repository standards | yes |
| L7 regression | future `tests/regression` | golden/numerical regression | no, later |

Layer rules:

- `tests/unit` must not start a real backend or subprocess.
- `tests/contract` may use real pure objects but not a real simulator.
- `tests/conformance` uses the fake backend by default. Real backends are
  selected by CI lanes.
- `tests/backends` contains backend-local tests only. Cross-backend contract
  cases belong in `tests/conformance`, not duplicated here.
- `tests/integration` is always explicit/heavy and is not part of
  `make test-fast`.
- `tests/meta` tests the test system and repository rules, not product physics.
- `tests/regression` does not exist until the golden policy is activated.

### 3.1 Layer contract for agents

This is the decision rule, not a suggestion:

| Layer | What belongs there | What does not belong there |
| --- | --- | --- |
| unit | basic correctness of one module/domain, pure logic, validation, state transitions, boundary and failure cases | real engines, subprocesses, cross-backend agreement, process wiring |
| contract | public API shape, protocols, typed config contracts, fail-fast boundary behavior | a second copy of unit behavior, backend-specific behavior |
| conformance | behavior that must agree across backends, capability semantics, known deviations | one backend's private implementation details |
| backend | one real backend's implementation, lifecycle and engine-specific behavior | cross-backend cases, pure data logic |
| integration | composition, CLI, daemon, subprocesses, real run wiring | correctness that can be proven with a pure object |
| meta | markers, catalog, stubs, env provider, repository/test-system rules | product physics or backend behavior |

Rules for placement:

- Write **basic correctness tests in `tests/unit`**. If a behavior can be proven
  with pure objects, it belongs there.
- The other layers contain **specialized tests only**. Do not duplicate a unit
  invariant in contract, conformance or integration.
- If a test needs a real simulator, process, GPU or external environment, it is
  not a unit test.
- Choose the layer by the behavior being proven, not by the module name.
- When two layers could prove the same behavior, choose the lower one and make
  the higher test prove only the additional boundary.

### 3.2 Test placement decision

Ask in order:

1. Is this pure logic or validation with no real engine/process? -> `unit`.
2. Is this the public boundary or a cross-module contract? -> `contract`.
3. Must multiple backends agree? -> `conformance`.
4. Is this one backend's engine-specific behavior? -> `backends/<name>`.
5. Does it require real composition, CLI, daemon or subprocess? -> `integration`.
6. Is it a rule about the test system or repository? -> `meta`.

If none of these fits, stop and ask; do not create a new ad-hoc layer.

## 4. Directory layout

Target layout:

```text
tests/
├── conftest.py                  # single auto-tagging entry point
├── _support/                    # not collected
│   ├── data/tiny_arm.xml
│   ├── markers.py               # directory-to-marker policy
│   ├── envs.py                  # backend environment resolution
│   ├── factories.py
│   ├── assertions.py
│   ├── fakes/
│   │   ├── backend.py
│   │   ├── runner.py            # shared fake Runner seam
│   │   └── transport.py         # only when a real boundary needs it
│   ├── packs/
│   │   └── facade_mjcf/         # simulation-facade MJCF fixture pack
│   └── sim_facade_script.py     # shared facade acceptance script
├── smoke/
├── unit/
│   ├── core/
│   ├── model/
│   ├── scenes/
│   ├── runtime/
│   ├── run/
│   ├── runner/
│   ├── contacts/
│   ├── terminations/
│   ├── robots/
│   ├── packs/
│   ├── assets/
│   ├── adapters/
│   ├── backends/                # framework-level registry tests only
│   ├── evaluation/              # read-only live evaluation context
│   └── sim/                     # experimental simulation facade
├── backends/
│   ├── mujoco/
│   ├── mjwarp/
│   ├── isaaclab2/
│   ├── isaaclab3_physx/
│   └── isaaclab3_newton/
├── contract/
├── conformance/
├── integration/
└── meta/
```

Mapping rule for unit tests:

```text
unigym/runtime/actions.py        -> tests/unit/runtime/test_action_spec.py
unigym/runtime/controllers.py    -> tests/unit/runtime/test_controllers.py
unigym/terminations/articulation.py
                                  -> tests/unit/terminations/test_articulation.py
unigym/backends/mujoco/env.py    -> tests/backends/mujoco/test_env.py
unigym/model/edit.py             -> tests/unit/model/test_edit.py
unigym/backends/compose.py       -> tests/unit/backends/test_model_edit_traits.py
unigym/run/api.py (model-edit)   -> tests/unit/run/test_model_edit.py
```

Model-edit backend lanes stay in their existing backend directories:
`tests/backends/mujoco/test_model_edit.py`,
`tests/backends/mjwarp/test_model_edit.py` and
`tests/backends/isaaclab2/test_model_edit.py`.  The IsaacLab2 lane runs on the
IsaacLab container; report it BLOCKED when that stack is unavailable.

Mirror the product domain tree to a useful depth. Do not create a test file for
a module that has no independently testable behavior.

Unit tests must live under a domain directory. Files placed directly in
`tests/unit/` are rejected by the harness; add a documented domain instead of
creating a cross-domain dumping ground.

## 5. Markers

### 5.1 Automatic markers

Applied once by `tests/_support/markers.py`, called from the root
`tests/conftest.py` hook, from one central directory-to-marker mapping:

| Marker | Source |
| --- | --- |
| `layer_smoke` | `tests/smoke/**` |
| `layer_unit` | `tests/unit/**` |
| `layer_contract` | `tests/contract/**` |
| `layer_conformance` | `tests/conformance/**` |
| `layer_backend` | `tests/backends/**` |
| `layer_integration` | `tests/integration/**` |
| `layer_meta` | `tests/meta/**` |
| `domain_core` | `tests/unit/core/**` |
| `domain_commands` | `tests/unit/commands/**` |
| `domain_model` | `tests/unit/model/**` |
| `domain_scene` | `tests/unit/scenes/**` |
| `domain_runtime` | `tests/unit/runtime/**` |
| `domain_analysis` | `tests/unit/analysis/**` |
| `domain_run` | `tests/unit/run/**` |
| `domain_cameras` | `tests/unit/cameras/**` |
| `domain_recorder` | `tests/unit/recorder/**` |
| `domain_director` | `tests/unit/director/**` |
| `domain_runner` | `tests/unit/runner/**` |
| `domain_contacts` | `tests/unit/contacts/**` (refs, inventory, mixed owners, first-party config smoke) |
| `domain_terminations` | `tests/unit/terminations/**` |
| `domain_robots` | `tests/unit/robots/**` |
| `domain_adapters` | `tests/unit/adapters/**` |
| `domain_assets` | `tests/unit/assets/**` |
| `domain_backends` | `tests/unit/backends/**` |
| `domain_evaluation` | `tests/unit/evaluation/**` |
| `domain_packs` | `tests/unit/packs/**` (stored pack model and pack-set index) |
| `domain_sim` | `tests/unit/sim/**` |
| `domain_initializers` | `tests/unit/initializers/**` |
| `backend_agnostic` | no specific backend |
| `backend_mujoco` | `tests/backends/mujoco/**` or conformance fixture |
| `backend_mjwarp` | `tests/backends/mjwarp/**` or conformance fixture |
| `backend_isaaclab2` | `tests/backends/isaaclab2/**` or conformance fixture |
| `backend_isaaclab3` | legacy IsaacLab 3 family marker only, kept for historical runs; it has no test directory, is never emitted by new tests, and is not a config backend or alias |
| `backend_isaaclab3_physx` | `tests/backends/isaaclab3_physx/**` |
| `backend_isaaclab3_newton` | `tests/backends/isaaclab3_newton/**` |
| `fast` | smoke/unit/contract/meta without resource markers |
| `slow` | integration automatically; manual on heavy unit/backend tests |

Rules:

- `fast` is derived. Never hand-write it.
- A unit test that becomes heavy must add `slow`; the hook then removes `fast`.
- `slow` on a unit test does not make it an integration test.
- Do not create one marker per dependency or per version.

### 5.2 Manual markers

Only resource or capability requirements are hand-written:

| Marker | Meaning |
| --- | --- |
| `gpu` | requires explicit `CUDA_VISIBLE_DEVICES`; skip when absent |
| `sim` | requires a real heavy simulator/runtime |
| `subprocess` | starts real subprocesses |
| `network` | uses network |
| `serial` | cannot run concurrently |
| `requires_capabilities("...")` | conformance capability requirement |
| `known_deviation("...", ..., report="...")` | documented backend deviation |
| `requires_test_packs("...")` | requires installed test pack distribution(s) |
| future `golden` | golden regression |

Rules:

- Unknown markers are collection errors (`--strict-markers`).
- `tests/meta/test_marker_registry.py` checks marker coverage and directory
  mapping.
- Do not use a marker to hide a red test or remove it from a required lane.

## 6. Environment lanes

Do not assume every backend exists in the self-contained `.venv`.

| Lane | Environment | Purpose |
| --- | --- | --- |
| D0 | primary `.venv`, Python 3.11 + MuJoCo 4.x | daily base iteration |
| D2 | external `UNIGYM_ISAACLAB2_ENV` | daily IsaacLab 2 iteration |
| C1 | Python 3.11 + MuJoCo 4.0.0 / NumPy 1.26.4 | nightly supported NumPy-floor lane |
| C2 | Python 3.11 + latest MuJoCo/NumPy | current base / primary CI |
| C3 | Python 3.12 + latest MuJoCo | nightly version dimension |
| W1 | MuJoCo Warp pinned pair | warp lane |
| I2 | external IsaacLab 2 environment | IsaacLab 2 CI |
| I3 | external IsaacLab 3 environment | `isaaclab3_physx` / `isaaclab3_newton` lanes (PhysX: contacts, director, cameras/recorder, DR events and terrain lane-tested and in nightly; rigid props/free-root writes lane-tested but the props trait deferred; depth aliases deferred. Newton: P3 capability parity pending and not yet in nightly) |

The supported set is the union of these validated lanes. It is not a promise
that every Python × MuJoCo × NumPy × backend combination works. This table is
the long-term/CI compatibility direction; `ci/compat.toml` is authoritative for
the lanes currently registered and runnable.

Python 3.12 is a nightly-only dimension for the base/MuJoCo version lanes; it is
not part of the PR gate (pinned backend lanes may use 3.12). C1 is
an active nightly lane with exact pins (Python 3.11 / MuJoCo 4.0.0 / NumPy
1.26.4); it is not a PR gate. It tests the supported NumPy floor against the
current MuJoCo release.

### 6.1 Nightly version matrix

The nightly workflow adds the Python 3.12 version dimension on top of PR CI:

| Lane | Python | Environment | Purpose |
| --- | --- | --- | --- |
| C2 | 3.11 | `base` | current base, primary CI |
| C3 | 3.12 | `base-py312` | nightly Python dimension |
| C1 | 3.11 | `base-c1` | nightly MuJoCo 4.0.0 / NumPy 1.26.4 floor |
| W1 | 3.11 | `mjwarp` | MuJoCo Warp lane |
| I2 | 3.11 | external IsaacLab 2 (`isaaclab2`) | external IsaacLab 2 |
| I3 | 3.12 | external IsaacLab 3 (`isaaclab3_physx`) | PhysX IsaacLab 3 nightly |

C1 is verified at exactly Python 3.11 / MuJoCo 4.0.0 / NumPy
1.26.4. It is the supported NumPy-floor lane. It runs nightly only and is not
a PR gate.

The nightly workflow uses the same lane registry and runner as PR CI. It runs
the registry lanes named in `[nightly]`; it does not copy pytest paths. The
`isaaclab2` job is default-skipped through the same repository-variable
condition as PR CI.

### 6.2 Lane registry

`ci/compat.toml` is the single machine-readable source for supported test
lanes. A lane names one environment and the test selectors that belong to it.
A test belongs to a lane through a selector, not through a new `lane_*` marker;
markers remain resource and capability markers.

| Lane | Environment | Provisioner | Selectors |
| --- | --- | --- | --- |
| `d0` | `base` | uv (`dev`) | `tests/smoke`, `tests/unit`, `tests/contract`, `tests/conformance`, `tests/meta` |
| `d0-py312` | `base-py312` | uv (`dev`), Python 3.12, `variant_of = "d0"` | same as `d0` |
| `d0-c1` | `base-c1` | uv (`--no-sync`), Python 3.11, C1 pins, `variant_of = "d0"` | same as `d0` |
| `integration` | `base` | uv (`dev`) | `tests/integration/test_cli_smoke.py`, `tests/integration/test_daemon_cli.py` |
| `daemon` | `daemon` | uv (`dev`, `daemon`) | `tests/integration/test_daemon_lifecycle.py` |
| `mujoco` | `base` | uv (`dev`) | `tests/backends/mujoco` |
| `mujoco-py312` | `base-py312` | uv (`dev`), Python 3.12, `variant_of = "mujoco"` | `tests/backends/mujoco` |
| `mujoco-c1` | `base-c1` | uv (`--no-sync`), Python 3.11, C1 pins, `variant_of = "mujoco"` | `tests/backends/mujoco` |
| `mjwarp` | `mjwarp` | uv (`dev`, `warp`) | `tests/backends/mjwarp` |
| `isaaclab2` | `isaaclab2` | conda (`UNIGYM_ISAACLAB2_ENV`) | `tests/backends/isaaclab2` |
| `isaaclab3_physx` | `isaaclab3_physx` | conda (`UNIGYM_ISAACLAB3_PHYSX_ENV`) | `tests/backends/isaaclab3_physx` |
| `isaaclab3_newton` | `isaaclab3_newton` | conda (`UNIGYM_ISAACLAB3_NEWTON_ENV`) | `tests/backends/isaaclab3_newton` |

The `isaaclab2` and `isaaclab3_physx` lanes also declare
`pytest_args = ["--strict-test-packs"]`; the runner appends pytest args before
the selectors. The `[nightly]` table names the lanes the nightly workflow runs
(`d0-py312`, `mujoco-py312`, `d0-c1`, `mujoco-c1`, `mjwarp`, `isaaclab2`,
`isaaclab3_physx`).

The two `isaaclab3_*` lanes are the two IsaacLab 3 backend identities
(`docs/designs/isaaclab3-backend.md`). The canonical names are exactly
`isaaclab3_physx` and `isaaclab3_newton`; `isaaclab3` is not a lane, a config
alias or a test directory. P2 declares capabilities one lane test at a time:
`isaaclab3_physx` owns the real Cartpole contact test, the rigid-box /
free-root state-write tests, the neutral-`Director` write tests and the
world/body camera rig tests, and therefore declares `--strict-test-packs`; the
props trait/bit itself is deferred until the shared capability model can
express partial prop support. The camera lane proves RGB, metric depth,
per-env camera state and a non-empty MP4 recorder write. `DEPTH_OBS_ALIASES`
stays undeclared because the lane has no depth-alias coverage; until that bit
lands, an observation request selecting a depth stream is gate-rejected on
PhysX. The lane environment installs `imageio[ffmpeg]` for the recorder test.
`isaaclab3_physx` joins `[nightly]` through its default-skipped self-hosted
job. `isaaclab3_newton` still owns environment and stack probes only and stays
out of `[nightly]` until its P3 capability coverage lands.

Selector ownership rules:

- A uv environment declares the `extras` its lane installs. The runner uses
  `uv run --frozen --extra ...` in the project environment. It does not create
  an independent uv environment for now; that is an explicit trade-off, not
  lane isolation. A uv environment may also declare `python`; the runner then
  emits `uv run --python <version> --frozen --extra ...`. Without `python` the
  command is unchanged.
- A pre-provisioned uv environment instead declares `no_sync = true` and may
  name a repo-relative pinned `manifest` under `ci/envs/`. The runner then
  emits `uv run --no-sync --python <version> python -m pytest ...` and never
  `--frozen`, so it cannot resync the clean C1 venv to the primary lock.
  `extras` must not be combined with `no_sync`; the runner installs nothing.
- A `variant_of` lane reuses another lane's test ownership but executes it in a
  different environment. It is not a second owner: overlap and
  exactly-one-lane checks count only primary lanes (lanes without
  `variant_of`), and a variant must name an existing primary lane with exactly
  the same selectors.
- A conda environment declares `env_var`, a tracked version `manifest` under
  `ci/envs/`, and `strict`. The variable and the manifest anchor the
  environment; no machine path is stored. A strict lane fails when the variable
  is missing. The lane runner exports `UNIGYM_TEST_ENV_STRICT=1` for strict
  conda lanes so a missing environment fails instead of skipping.
- A lane may declare `pytest_args`, a non-empty list of extra pytest arguments.
  The runner passes them verbatim before the selectors. The `isaaclab2` lane
  uses `--strict-test-packs`; its provisioned environment owns the plugin and
  pack wheels, not a test-read asset path.
- Every `tests/**/test_*.py` file must match exactly one **primary** lane
  selector; `variant_of` lanes reuse that ownership in another environment.
  `tests/meta/test_lane_registry.py` enforces this and also requires the
  default `pyproject.toml` `testpaths` to equal the `d0` selectors.
- Moving or adding a test changes lane ownership: update `ci/compat.toml` in
  the same change. A test outside every selector fails the meta test.

Run a lane through the registry:

```bash
python tools/ci/run_lane.py --list
python tools/ci/run_lane.py --lane d0
python tools/ci/run_lane.py --lane isaaclab2 --dry-run
```

`--dry-run` prints the exact command without executing it. When
`UNIGYM_CONDA_EXE` is set it selects the conda executable; otherwise the runner
uses `conda` from `PATH`.

### 6.3 Environment resolution

`tests/_support/envs.py` is tracked test infrastructure. It contains no machine
paths, credentials or version defaults. It resolves:

```text
UNIGYM_TEST_PYTHON           explicit interpreter override
UNIGYM_MUJOCO_ENV            conda env for the MuJoCo lane
UNIGYM_MJWARP_ENV            conda env for the warp lane
UNIGYM_ISAACLAB2_ENV         conda env for IsaacLab 2
UNIGYM_ISAACLAB3_PHYSX_ENV   conda env for the IsaacLab 3 PhysX lane
UNIGYM_ISAACLAB3_NEWTON_ENV  conda env for the IsaacLab 3 Newton lane
UNIGYM_CONDA_EXE             optional conda executable override
UNIGYM_TEST_ENV_STRICT       "1" = missing environment fails
```

Resolution order:

1. explicit interpreter override;
2. named conda environment through `conda run`;
3. current interpreter, only when that lane is safe in it.

No tracked file may contain `/home/...`, `/data...`, a conda prefix, or a
machine-specific interpreter path.

### 6.4 Local and CI semantics

- Local missing optional environment: explicit skip with a teaching message.
- Required CI lane missing: fail, never skip.
- `CUDA_VISIBLE_DEVICES` is empty by default; GPU tests require explicit
  assignment.
- The `isaaclab3_*` lane `conftest.py` sets `OMNI_KIT_ACCEPT_EULA=YES` for the
  rc1 launcher; the lane runner does not inject it.

Example backend command:

```bash
conda run --no-capture-output -n "$UNIGYM_ISAACLAB2_ENV" \
  python -m pytest tests/backends/isaaclab2 -q
```

## 7. Running tests

### 7.1 Running a lane

`ci/compat.toml` owns each lane's environment and selectors. Run a lane through
the registry instead of copying pytest paths:

```bash
.venv/bin/python tools/ci/run_lane.py --list
.venv/bin/python tools/ci/run_lane.py --lane d0           # default base suite
.venv/bin/python tools/ci/run_lane.py --lane integration  # CLI and daemon-extra paths
.venv/bin/python tools/ci/run_lane.py --lane isaaclab2 --dry-run
```

`--dry-run` prints the exact command the lane would execute without running it.

For a single file or test while iterating, call pytest directly:

```bash
.venv/bin/python -m pytest tests/contract/test_control_contract.py -vv
.venv/bin/python -m pytest tests/contract/test_control_contract.py::test_name -vv
```

Do not run the full backend matrix locally unless you are working on that
backend or preparing a release.

### 7.2 CI lanes

GitHub PR CI runs the lane registry, not hand-copied pytest paths:

- the `tests` job runs `tools/ci/run_lane.py --lane d0`;
- the `integration` job installs headless GL and runs
  `tools/ci/run_lane.py --lane integration` in a clean base environment with no
  daemon extra;
- the `backend-mujoco` job installs headless GL and runs
  `tools/ci/run_lane.py --lane mujoco` on a hosted Ubuntu runner;
- the `backend-mjwarp` job installs the `dev` and `warp` extras and runs
  `tools/ci/run_lane.py --lane mjwarp` on a hosted Ubuntu runner;
- the `isaaclab2` job runs `tools/ci/run_lane.py --lane isaaclab2` on a
  self-hosted runner and is skipped unless explicitly enabled;
- the `isaaclab3_physx` job runs `tools/ci/run_lane.py --lane isaaclab3_physx`
  on a self-hosted runner, checks the lane environment's `imageio_ffmpeg`,
  installs the declared test packs, and is skipped unless explicitly enabled;
- the `package` job builds the wheel, installs it into a clean temporary
  environment, copies `tests/smoke` outside the checkout, and runs it there.

Every backend job still selects tests through the `ci/compat.toml` lane
registry; no job copies a backend pytest path directly. The `mujoco` job needs
a headless GL install on the hosted runner. The `mjwarp` job runs on CPU: it
sets an empty `CUDA_VISIBLE_DEVICES` and installs the `dev` and `warp` extras;
it also installs headless GL because importing `mujoco` loads the EGL path even
when no renderer is created. The `isaaclab2` job is default-skipped through a
job-level `if:` condition on the repository variable
`UNIGYM_RUN_ISAACLAB2 == 'true'`; enabling it requires a self-hosted runner
with the `isaaclab2` label, the `UNIGYM_ISAACLAB2_ENV` repository variable
naming the clean conda environment, the `UNIGYM_TEST_PACKS_WHEELHOUSE`
repository variable naming a provisioned wheelhouse, and a `conda` executable
visible on the runner PATH (or `UNIGYM_CONDA_EXE` set by the runner). The job
installs the plugin, Cartpole and G1 pack wheels from that wheelhouse into the
conda environment before running the lane; the tests never read the wheelhouse
path. A missing Cartpole or G1 pack fails the strict lane rather than skipping.
A skipped `isaaclab2` or `isaaclab3_physx` job is a visible skip, not a green
pass: the job uses neither `continue-on-error` nor an echo/`exit 0` stub, and it
installs no Isaac dependency itself — the external conda environments own them.
The PhysX job also checks that its environment provides `imageio_ffmpeg`; the
recorder test fails rather than silently degrading. Enabling `isaaclab3_physx`
requires a self-hosted runner with the `isaaclab3_physx` label, the
`UNIGYM_ISAACLAB3_PHYSX_ENV` repository variable naming the pinned 3.12 conda
environment, the same `UNIGYM_TEST_PACKS_WHEELHOUSE`, and the repository
variable `UNIGYM_RUN_ISAACLAB3_PHYSX == 'true'`.

The `package` job proves the installed wheel, not the source tree. It runs
`tests/smoke` with the test working directory outside the checkout, supplies no
`PYTHONPATH` or source-tree import path, and installs only the built wheel plus
pytest into the temporary environment. It installs headless GL because the
smoke manual-driver test imports `mujoco`, whose EGL path loads even without a
renderer. The smoke tests are copied rather than
imported from the source tree, so a missing package or install-time dependency
surfaces as a failure. This job still excludes the backend, daemon and heavy
integration lanes; it is an install/import/tiny end-to-end check, not a second
full suite. No project dependency, extra or lock change is added for it: pytest
lives only in the throwaway wheel environment.

Because the `integration` job installs only the base `dev` extra, it exercises
the daemon CLI missing-`zmq` teaching error in
`tests/integration/test_daemon_cli.py`, not the daemon lifecycle lane. The
`daemon` lane starts real daemon processes and stays out of GitHub PR CI. The
hosted backend jobs cover `mujoco` and CPU `mjwarp`; the `isaaclab2` lane stays
default-skipped until a provisioned self-hosted runner and repository variables
exist. No backend job substitutes a fake pass for a missing environment.

The scheduled `nightly` workflow runs the lanes named in the registry's
`[nightly]` table through the same runner: `d0-py312` and `mujoco-py312` on
Python 3.12, `d0-c1` and `mujoco-c1` on the pinned C1 environment, `mjwarp` on
CPU Python 3.11, and the default-skipped `isaaclab2` lane on its self-hosted
runner, plus the default-skipped `isaaclab3_physx` lane on its self-hosted
runner. Nightly is a discovery lane for the Python 3.12 and C1 dimensions and
the external backends, not a PR gate; it does not install Isaac dependencies
itself and does not fake a pass for a skipped job.

The `c1` job provisions a clean venv instead of running the project
`uv sync`: it creates `.venv` with Python 3.11, installs the project editable
with `--no-deps`, installs CPU `torch==2.15.0+cpu` from the PyTorch CPU index,
and then installs `PyYAML`, `pytest`, `mujoco==4.0.0` and `numpy==1.26.4`.
No other MuJoCo wheel may enter that venv. A post-hoc change of an existing
environment is unsafe because a stale `libmujoco.so` version can break
import; that is why C1 is provisioned clean and why its lanes run through the
runner's `--no-sync` mode rather than `--frozen`, which would resync the
environment back to the primary lock.

### 7.3 Dog real IsaacLab lane

The real IsaacLab backend tests also run on the `dog` host in the pinned
`unigym-isaaclab232` conda environment. Sync the working tree to a fresh
`/tmp/unigym-m2` checkout (do not reuse an older checkout), install the plugin,
Cartpole and G1 pack wheels into the conda environment, then run the lane:

```bash
conda run --no-capture-output -n unigym-isaaclab232 \
  python -m pip install --no-deps \
  /path/to/unigym_test_packs-*.whl \
  /path/to/unigym_test_pack_isaaclab_cartpole-*.whl \
  /path/to/unigym_test_pack_g1-*.whl

OMNI_KIT_ACCEPT_EULA=YES \
UNIGYM_TEST_ENV_STRICT=1 \
conda run -n unigym-isaaclab232 python -m pytest \
  --strict-test-packs tests/backends/isaaclab2 -q
```

The Cartpole USD and its `Props/instanceable_meshes.usd` companion are resolved
through `pack_runtime("isaaclab_cartpole")`; the G1 root and its complete
`configuration/**` tree are resolved through `pack_runtime("g1")`. No asset
environment variable is read. The G1 contact-all test is part of this lane: a
`{owner: robot, articulation: g1, body: "*"}` ref uses the authored USD
inventory (`unigym/backends/isaaclab2/body_inventory.py`) only to discover the
pre-clone per-parent sensor prim scopes; it resolves and asserts against the
measured live PhysX body set, which is 46 bodies and includes both palm links.
`robot.data.body_names` is the single live body source; the authored inventory
is asset inspection only and the sensor union is asserted set-equal to the live
set. The kit-free `tests/unit/backends/test_isaaclab_bodies.py` covers the
shared env-site resolver's fail-fast on empty `data.body_names` for both
IsaacLab2 and IsaacLab3 labels.
The lane also builds a two-articulation Cartpole + G1 env with one
`body: "*"` robot ref per articulation: each group must read its own runtime
body universe in its own prim scope (`Robot` vs `Robot_g1`) and never a union,
and an explicit G1-scoped ref proves the non-first articulation body scope. A missing Cartpole or G1 pack fails the strict lane rather than
skipping. The G1 builder tests exercise the generic realizer
(any effective profile with a USD or URDF asset plus run-level actuation), not
a `profile.name` branch. The lane also builds a real `UrdfFileCfg`
`ArticulationCfg` from the shared primitives-only URDF fixture, so the URDF
`AssetRef` path is proved in the actual IsaacLab environment.

The same Cartpole pack ships the file-backed asset-scene fixtures:

- `assets/static_cup.usda` - collision-only static USD, no rigid-body or
  articulation schema;
- `assets/dynamic_cube.usda` - passive `PhysicsRigidBodyAPI` plus collision
  and mass;
- `assets/jointless_cube.urdf` - one link, no `<joint>`;
- `assets/jointed_cube.urdf` - the articulation-in-scene refusal fixture.

The tests resolve them through
`pack_runtime("isaaclab_cartpole").resolve("assets", <id>)` and pass
`AssetResolver(runtime)` to `IsaaclabEnv`; they never read an asset
environment variable and never download assets. The lane is strict
(`ci/compat.toml` `[lanes.isaaclab2]`, selector `tests/backends/isaaclab2`,
`pytest_args = ["--strict-test-packs"]`): a missing Cartpole pack or fixture
fails the lane rather than skipping.

`test_asset_scene_kit.py` covers N=1/N=2 static USD field construction, the
cloned `{ENV_REGEX_NS}/Scene_<scene>_<id>` prim paths, env-relative declared
poses (world pose = env origin + declared xyz), static immobility after step,
the collision-off construction, N=1/N=2 dynamic USD rigid-object construction
and gravity fall, the static-URDF and jointed-URDF teaching refusals, the
jointless-URDF best effort (either a `RigidObject` or an honest conversion
failure naming the URDF/rigid/articulation boundary), the five build artifacts
(`scene.json`, `resolution.json`, `payload_index.json`, `compose.txt`,
`describe.json`), and the idempotent clean close.

The dog harness supplies its own local ground fixture instead of a pack asset:
`tests/backends/isaaclab2/conftest.py::_build_env` builds a 10 m x 10 m x
0.1 m `CuboidCfg` at `z = -0.05` as the static terrain for every Cartpole env,
including the asset-scene tests.

The lane command is unchanged:

```bash
OMNI_KIT_ACCEPT_EULA=YES \
UNIGYM_TEST_ENV_STRICT=1 \
conda run --no-capture-output -n unigym-isaaclab232 \
  python -m pytest --strict-test-packs tests/backends/isaaclab2 -q
```

The same lane can be selected through the registry with
`tools/ci/run_lane.py --lane isaaclab2`.

### 7.4 Target commands

Once the test Makefile exists:

```bash
make test-fast          # smoke + unit + contract + meta, target < 60 s
make test               # default testpaths, including fake conformance
make test-integration   # real CLI/daemon paths
make test-full          # all tests in the current environment
```

CI selects by markers, not by source path:

```bash
pytest -m fast
pytest -m "layer_conformance and not sim"
pytest -m "backend_mujoco and not slow"
```

### 7.5 Before commit

At minimum:

```bash
pytest -m fast -x -q
```

If the change touches a backend, public API, or dependency boundary, run the
relevant targeted lane/tests as well.

### 7.6 Before merge/release

The full required matrix is a CI responsibility. Do not claim a lane passed
unless you actually ran it. Report unrun lanes explicitly.

## 8. Test authoring conventions

### 8.1 Naming and documentation

- Test file: `test_<feature>.py`.
- Test name: `test_<subject>_<condition>_<expected>`.
- First docstring line: the protected behavior, not an implementation summary.
- Use comment only for non-obvious setup or a version/environment constraint.

Example:

```python
def test_termination_requires_explicit_articulation():
    """A per-articulation termination rejects a missing articulation."""
```

### 8.2 Structure

- Arrange, act, assert.
- One behavior per test; use `pytest.mark.parametrize` for variants.
- Assert observable results with precise, readable failure messages.
- When testing errors, match the field and the expected/actual value.
- Use `tmp_path` for filesystem work.
- Use `_support/factories.py` for repeated object construction; do not build
  production models with `SimpleNamespace`.

### 8.3 Dependencies and imports

- Do not import heavy backends at test-module import time.
- Import optional/heavy modules inside the test or fixture that needs them.
- Default tests must not import IsaacLab, Omni, MuJoCo Warp or a GL context.
- Do not add a new test dependency or pytest plugin without review.
- No network, sleep or wall-clock dependence in fast tests.
- Do not use absolute paths or machine-specific assets.

### 8.4 Assertions

- Test the contract, not private attributes.
- Do not assert log text unless log text is the contract.
- Do not use `assert result` when a specific value or error is expected.
- Do not weaken a tolerance to hide a regression. A tolerance change is a
  contract change and needs justification.
- Do not compare full large objects when a focused invariant is enough.

### 8.5 Boundary-first test design

Boundary testing is not "write as many tests as possible". Cover the failure
modes that are most likely to break the contract:

- empty, missing, `None`;
- duplicate, overlapping or unknown keys;
- wrong type, wrong range, negative values, zero;
- NaN, infinity, very large values;
- exactly at a boundary and just past it;
- one articulation versus many articulations;
- N=1 versus N>1;
- reset, rewind, close and reopen;
- malformed JSON, missing fields, version mismatch;
- missing optional dependency;
- unsupported backend capability;
- units, frames, quaternion order and sign;
- error type, field name and expected/actual values;
- order independence and no leaked global state.

Use `pytest.mark.parametrize` for table-like cases. Do not copy the same test
body for each variant.

The goal is a failure-mode inventory, not an input-space explosion. Test the
cases that can plausibly produce a bug; do not test every permutation.

### 8.6 Test value filter

Before writing a test, answer:

1. Can a realistic bug make this test fail?
2. Is this behavior already proven in another layer?
3. Does this assert a contract or an implementation detail?

If the answers are "no", "yes" or "implementation detail", do not write the
test. A test that cannot fail for a real bug is maintenance cost without
protection.

### 8.7 Sizing and old-test migration

Use these as guides, not hard gates:

- first rebuild milestone: 100-150 meaningful tests;
- mature public-core suite: 250-400 tests;
- backend/GPU/Isaac lanes grow separately.

Distribution guide:

```text
unit          45%
contract      20%
conformance   10%
backends      15%
integration    5%
meta           5%
```

Do not target a test count. Do not add tests to hit a coverage number.

Old unigym tests are a **behavior checklist**, not a migration target:

- do not copy the old suite wholesale;
- do not port tests for removed features;
- do not port private-helper or call-order tests;
- do not port duplicate meta checks already covered by tools;
- do not port low-signal parametrization;
- reuse only the behavior, boundary and failure mode, rewritten for this suite.

## 9. Where to add a test

| Change | Test location |
| --- | --- |
| Pure data/IR/quaternion/config logic | `tests/unit/<domain>/` |
| Public API shape, protocol or config contract | `tests/contract/` |
| Cross-backend behavior | `tests/conformance/` |
| One backend's implementation detail | `tests/backends/<backend>/` |
| CLI, daemon, subprocess, real run | `tests/integration/` |
| Marker/import/stub/env policy | `tests/meta/` |
| Bug fix | lowest layer that reproduces the bug |
| Install/import/tiny end-to-end | `tests/smoke/` |

Do not duplicate the same behavior across layers. Unit tests prove local
correctness; contract tests prove the boundary; conformance tests prove
agreement between backends.

## 10. Stubs and fakes

The goal is a small number of high-value test doubles, not a fake ecosystem.

### 10.1 Terms

Use the words consistently:

- **static stub**: a `.pyi` file for an external package;
- **fake / test double**: a Python object implementing a boundary protocol for
  tests;
- **real object**: the production implementation or a small real fixture;
- **fixture**: pytest setup, not necessarily a stub.

Static stubs are limited to external packages. Do not hand-write `.pyi` files
for internal `unigym` modules. Use the real source and pyright.

### 10.2 Runtime fake rules

1. Prefer real core objects and a real tiny MJCF over faking them.
2. One fake per external protocol.
3. Fakes live in `tests/_support/fakes/`; no ad-hoc fakes in test files or
   individual test directories.
4. Only fake a real boundary: simulator, subprocess, network, transport, clock
   or an unavailable optional dependency. Do not fake pure data logic.
5. Use dependency injection, factories and Protocol implementations. Do not
   replace internal functions with `monkeypatch`.
6. No `MagicMock` for core data. Use typed factories or an explicit spy.
7. `monkeypatch` is for environment variables, missing optional dependencies or
   fault injection, not for replacing the function under test.
8. Fakes are deterministic, sleep-free, asset-free and network-free.
9. Fakes are typed against the boundary Protocol and expose explicit reset
   semantics if they hold state.
10. Unsupported capabilities raise explicitly; never return `None` and never
    silently pass.
11. No fake hierarchy and no "universal fake". One small fake is easier to
    audit than a configurable framework.
12. No test-only hooks in production code. If a fake needs a production hook,
    the design is wrong.
13. An editable install in an external environment is optional; use
    `pip install -e . --no-deps` only when entry points or packaging behavior
    are under test.

### 10.3 Stub budget and manifest

Initial budget:

```text
tests/_support/fakes/backend.py     # one fake backend for conformance
tests/_support/fakes/clock.py       # only if time is a boundary
tests/_support/fakes/transport.py   # only if a transport boundary appears
```

A new fake requires:

- a named external boundary that cannot be exercised with a real object;
- a Protocol/type it implements;
- a documented limitation;
- a reason a real object or `tmp_path` is not enough.

Every fake is listed in `_support/fakes/README.md` with protocol, boundary,
limitations and reset semantics. Remove a fake when its boundary or test is
gone; do not keep unused doubles.

`tests/meta/test_stub_policy.py` enforces:

- fakes live only under `_support/fakes/`;
- every fake has a manifest entry;
- no `MagicMock` outside an allowlist;
- no `monkeypatch` of internal product functions;
- no new fake without a manifest update.

### 10.4 Absolute prohibitions

The following are absolute prohibitions, not style preferences. If a test
needs one of these, stop and ask; do not add an exception:

- fake MuJoCo, IsaacLab, MuJoCo Warp or the core data model;
- create a fake per test, per branch or per parametrized case;
- create a fake hierarchy or a configurable "universal fake";
- use `SimpleNamespace` as a production object;
- mock the function under test;
- mock an internal product function just to assert it was called;
- patch `sys.modules` to simulate an optional dependency;
- use a fake filesystem when `tmp_path` works;
- use a sleep/retry loop instead of a fake clock;
- let a fake return a generic success for every capability;
- use `MagicMock` for core data, model objects or control objects;
- add a production seam only for a test;
- add a fake without a manifest entry;
- keep an unused fake "for later";
- make a test pass by replacing the boundary under test with a fake.

A fake that makes the test easier but hides the real boundary is a maintenance
trap. The old suite's stub sprawl is exactly what this section prevents.

## 11. Red-test protocol

This is the most important section.

> Existing tests are contracts. Unless the contract is intentionally changed,
> the default presumption is that the product code is wrong, not the test.

### 11.1 Immediate rules

When an existing test turns red:

1. Stop.
2. Do not rerun until it passes.
3. Do not delete the test.
4. Do not add `skip` or `xfail`.
5. Do not weaken or broaden the assertion.
6. Do not change a marker to remove it from a required lane.
7. Do not hide it with `pytest -k`, a path change or a workflow selector.
8. Do not update a baseline or golden file without explicit approval.
9. Reproduce the exact test with verbose output.

```bash
pytest tests/path/test_file.py::test_name -vv
```

If the test is in the fast lane, it blocks new work until classified.

### 11.2 Classification before editing

| Classification | Required action |
| --- | --- |
| Product regression | Fix product code. Add a lower-layer regression test if coverage was missing. |
| Test bug | Fix the test while preserving its original intent. Never weaken it just to pass. |
| Intended contract change | Update the design/contract and the test in the same change. Get explicit review. |
| Environment/lane drift | Restore the declared environment or version. Do not add a skip. |
| Dependency/version incompatibility | Fix the code/test, or narrow the supported lane in `ci/compat.toml`. Do not hide it. |
| Flaky/non-deterministic | Prove it with repeated runs and logs. Fix determinism. Quarantine only with an issue, owner and expiry. |

### 11.3 Prohibited actions

Never make a red test green by:

- deleting it;
- adding a global or permanent skip;
- adding a broad `xfail`;
- changing the expected value to the current buggy output;
- widening a tolerance without a contract justification;
- mocking the internal function under test;
- hardcoding the current version;
- changing a required CI selector;
- updating golden/baseline data;
- making the test pass by test order or shared state.

### 11.4 Intentional behavior changes

If the behavior change is intentional:

- update the relevant design/contract first;
- update or replace the tests in the same change;
- explain why the old contract no longer holds;
- request explicit review;
- do not leave an obsolete test silently red.

Deleting a test is allowed only when the behavior or feature itself is removed
with an explicit design decision, not when the test is inconvenient.

### 11.5 Flaky tests

- Reproduce with repeated runs and record the seed/environment.
- Find the source: time, randomness, order, shared state, filesystem, GPU,
  subprocess, network or an actually unstable contract.
- Fix the source. Do not add global retries as the first response.
- If quarantine is unavoidable, require an issue, owner, reason, expiry and an
  allowlist entry. Quarantine is not a pass; CI must report it.
- A new quarantine requires approval. A permanent quarantine is forbidden.

### 11.6 Main is red

- If a recent commit caused the failure, revert or fix forward immediately.
- Do not stack unrelated changes on a red main.
- Do not merge a PR by excluding the failing test.
- Report the exact failing lane and command.

### 11.7 Report template

When you fix a red test, report:

```text
Command:
Expected:
Actual:
Classification:
Root cause:
Fix:
Tests rerun:
Lanes still unverified:
```

If the root cause is not understood, stop and ask. A green suite obtained by
weakening the test is a lie.

## 12. Generated test catalog

The catalog is generated, never hand-maintained.

```text
tests = source of truth
markers + docstrings = metadata
catalog = generated view
```

Generate it with:

```bash
.venv/bin/python tools/ci/test_catalog.py --out /tmp/test-catalog.json
.venv/bin/python tools/ci/test_catalog.py --out /tmp/catalog.json tests/contract
```

`--out PATH` is required. Trailing arguments are pytest selectors; when omitted,
the default `testpaths` are collected. The tool runs `pytest --collect-only`
through a small collection plugin: it imports test modules as pytest collection
requires, but it does not execute test functions, fixtures or backend setup. It
imports no `torch`, `mujoco`, `isaaclab` or `omni` module directly. Collection
errors and an empty collection fail the tool with a non-zero exit.

The JSON document contains:

- `schema_version` (`1`) and `test_count` (`test_count == len(tests)`);
- one sorted `tests` row per collected test, ordered by `nodeid`;
- row fields: repo-relative `path`, 1-based `line`, `layer`, `domain`,
  `backend`, sorted declared `markers`, sorted `fixtures` and the first
  non-empty `docstring` line.

`layer`, `domain`, `backend` and `markers` are derived from collected pytest
markers, not by parsing paths in the tool. `domain` is `null` for non-unit
tests, and `docstring` is `null` when the test has no docstring. The document
contains no timestamps, run ids or machine paths, so repeated collection of the
same tree produces identical JSON.

CI runs the tool in the `tests` job after the D0 lane and uploads
`test-catalog.json` as the `test-catalog` artifact. The catalog is never
committed to the repository; collection is separate from test execution and
adds no second test run.

Backend lane catalogs (MuJoCo, MuJoCo Warp, IsaacLab) are future, separate
artifacts generated in their own environments; this artifact covers only the
default D0 scope.

## 13. Golden policy

Golden/regression tests are deliberately deferred.

- Do not create `tests/regression/` or `tests/golden/` yet.
- Do not add golden dependencies to the base dev extra.
- Do not add golden to `testpaths`.
- Future golden tests require a separate lane, small fixtures, explicit
  recording and human approval to update.
- Golden is not a replacement for unit, contract or conformance tests.

## 14. Agent quick checklist

### Before touching tests

- Read this document.
- Identify the layer, marker and lane.
- Run the relevant test in the current environment.
- Check whether the change is a bug fix, a contract change, or a new behavior.

### While writing tests

- Put basic correctness in `unit`; put only specialized behavior in the other
  layers.
- Put the test in the lowest layer that can prove the behavior.
- Record the boundary/failure modes considered; do not test only the happy path.
- Add the narrowest markers.
- Keep module import lightweight.
- Use factories, `tmp_path` and explicit assertions.
- Do not duplicate behavior across layers.
- Do not add a new fake unless a real external boundary requires it.
- Register every fake in `_support/fakes/README.md` and keep it typed and
  deterministic.

### Before reporting completion

- Run the targeted test.
- Run `pytest -m fast -x -q`, or the closest available fast suite.
- Run the relevant backend lane if backend code changed.
- Report commands, results and unverified lanes.
- Do not claim full CI passed unless it actually ran.

## 15. Review checklist

- [ ] Test is in the correct layer.
- [ ] Basic correctness lives in `unit`; higher layers contain only specialized
  behavior.
- [ ] A realistic bug could make this test fail.
- [ ] Relevant boundary/failure cases were considered, not just the happy path.
- [ ] The behavior is not duplicated in another layer.
- [ ] Test name and first docstring line state the protected behavior.
- [ ] Markers are minimal and correct.
- [ ] No heavy import at module import time.
- [ ] No absolute path, machine path or ambient GPU selection.
- [ ] No sleep, network or order dependence.
- [ ] No mock of internal product logic.
- [ ] Any fake is in `_support/fakes/`, typed, documented and registered.
- [ ] No absolute prohibition from section 10.4 is present.
- [ ] No `MagicMock` for core data and no per-test fake.
- [ ] No new test dependency without review.
- [ ] Failure message identifies the field/value under test.
- [ ] No hidden skip/xfail and no weakened tolerance.
- [ ] Targeted test and fast suite pass.
- [ ] Relevant backend lane was run or explicitly reported unverified.

## 16. Common mistakes

- Importing IsaacLab or MuJoCo Warp in the primary `.venv`.
- Importing optional dependencies at test-module import time.
- Hardcoding `/home/...`, `/data1/...` or a conda prefix.
- Using `SimpleNamespace` as a production object.
- Mocking the function under test.
- Testing private attributes instead of the contract.
- Using a real simulator to test pure data logic.
- Writing a unit test that needs a real backend or subprocess.
- Duplicating one behavior in unit, contract and conformance.
- Adding a version tag instead of a lane.
- Creating a fake per test instead of one boundary fake.
- Faking core data or a simulator instead of using a real tiny fixture.
- Letting a fake silently succeed for unsupported capabilities.
- Making a red test green by changing its expected value.
- Adding a permanent skip because an external environment is inconvenient.
- Porting old tests wholesale instead of using them as a behavior checklist.
- Treating a generated catalog as the source of truth.

## Registration phases

Every test starts in bootstrap phase through the autouse
`_reset_registration_gate` fixture in `tests/conftest.py`.  Tests that exercise
a specific phase call `enter_phase(...)`, `at_least_phase(...)` or
`seal_runtime()` explicitly and must not rely on another test's phase.

Phase tests live in:

- `tests/unit/core/test_registration_phase.py` (primitives);
- `tests/contract/test_registration_gate.py` (one wrong-phase check per face);
- `tests/contract/test_actuator_pack_registration.py` (manifest kinds,
  activation/ materialization, same-pack ownership);
- `tests/unit/run/test_registration_phases.py` (run lifecycle order);
- `tests/unit/actuators/test_actuator_descriptors.py` (descriptor/IR surface).

## 17. Definition of done for a test change

- The change has a test at the lowest layer that proves the behavior.
- Basic correctness is in `unit`; higher layers add only specialized behavior.
- The relevant boundary/failure modes are covered.
- The targeted test passes.
- The fast suite passes.
- The relevant backend/integration lane is run or explicitly reported as not
  run.
- Markers, docstring and layer are correct.
- Any fake is typed, documented, registered and in `_support/fakes/`.
- No hidden skip, weakened assertion or baseline update was introduced.
- The final report includes commands, results and unverified lanes.
