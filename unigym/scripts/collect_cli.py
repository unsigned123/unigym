"""unigym main entry: read the yaml, assemble the env backend + adapter +
sampler + runner; the component runner drives the rollout and the built-in
collect output component persists it.

Generic usage:
    python -m unigym.scripts.collect_cli --config path/to/run.yaml

This script is a thin CLI: yaml parsing + builder wiring (robot profile /
adapter / env backend / sampler / terminations / language / writer / logger /
components / runner).  The rollout control flow lives in
``unigym.runner.sync.ComponentRunner``; recording and logging live in the
built-in ``unigym.components.output.CollectOutputComponent``; see
docs/contracts/runner_contract.md.

The output stack is fixed core composition: every sync run mounts the built-in
collect output component plus the runtime bridge output component.  The removed
``sink:`` / ``sinks:`` config keys fail fast with a teaching error.

Rollout order per policy step (engine):
    act -> postprocess -> env.step -> sampler.update -> compute_obs ->
    observation component -> adapter observation -> condition facts ->
    collect output -> bridge output -> [component due/reset decision] ->
    ResetComponent state writes + backend.on_reset -> adapter.on_reset ->
    sampler.reset -> output on_reset
unless the adapter declares otherwise (see the adapter contract for the
recorded-obs semantics of history-managing adapters).
Episode resets are per-env: after recording the final step of an env's episode
(record BEFORE reset) the env teleports that subset back to spawn and the
adapter history / command sampler are reset for the same ids.

Reset policy (yaml ``runner:`` section, optional):
    runner.reset_on_termination: false   # true -> terminated envs join the
                                         # due mask and reset the same step

The removed ``runner.reset_mask_fn`` injection key fails fast at config
construction; conditions publish reset facts and ResetComponent owns the
canonical backend reset.

Backend dispatch: the yaml ``env.backend`` key selects the collection backend
(required, canonical only; ``mujoco`` is the sole N1 backend); the env is
composed by ``unigym.run._build.build_live`` through
the neutral backend composition and talks to the engine only through
the neutral backend contract (docs/contracts/backend_contract.md).
"""

from __future__ import annotations

import argparse
import os
import time

import yaml

from unigym.capabilities.traits import CANONICAL_BACKENDS

parser = argparse.ArgumentParser(
    description="General robot locomotion data collection", allow_abbrev=False
)
parser.add_argument("--config", type=str, required=True, help="path to run yaml")
# flag aliases: every underscore flag carries its hyphen spelling
# (dest is ALWAYS the underscore form -- docs and CLI stay interchangeable)
parser.add_argument(
    "--num_envs",
    "--num-envs",
    dest="num_envs",
    type=int,
    default=None,
    help="override env.num_envs",
)
parser.add_argument("--steps", type=int, default=None, help="override collect.steps")
parser.add_argument(
    "--output_dir",
    "--output-dir",
    dest="output_dir",
    type=str,
    default=None,
    help="override output dir",
)
parser.add_argument(
    "--ckpt_dir",
    "--ckpt-dir",
    dest="ckpt_dir",
    type=str,
    default=None,
    help="override adapter ckpt dir",
)
parser.add_argument(
    "--instruction", type=str, default=None, help="override adapter.instruction (language adapters)"
)
parser.add_argument("--seed", type=int, default=None)
# config overrides: dot-path rewrites applied after the yaml
# load, before the engine is built; effective diff -> meta.json
parser.add_argument(
    "-s",
    "--set",
    dest="set",
    action="append",
    default=None,
    metavar="KEY=VALUE",
    help="config override, e.g. -s manual.control_dt=0.02 "
    "-s run_name=x31tmp (repeatable; type-inferred: "
    "int/float/bool/JSON)",
)
# spawn adapter params (most-specific overlay of the yaml adapter section;
# scalars / scalar lists only -- the channel cannot touch any other
# config section, and 'name' may be overridden to switch the adapter,
# e.g. manual: {"name": "manual", "control_dt": 0.02} )
parser.add_argument(
    "--adapter_params",
    "--adapter-params",
    dest="adapter_params",
    type=str,
    default=None,
    metavar="JSON",
    help="spawn overlay of the yaml adapter section as a "
    "JSON object, e.g. --adapter-params "
    '\'{"name": "manual", "control_dt": '
    '"data_out/<run>"}\' (shallow merge; scalars / '
    "scalar lists only; unknown keys fail fast)",
)
# run label: display metadata only -- the WebUI ledger shows
# label || run_name || run_id; it never enters any filesystem path.
parser.add_argument(
    "--label",
    dest="label",
    type=str,
    default=None,
    metavar="TEXT",
    help="display-only run label (<= 80 chars, WebUI "
    "ledger face); pure metadata -- run_id/out_dir "
    "are never derived from it",
)
# runtime worker (bridge; run-slimming -- the run is a PURE SHM worker:
# every run publishes status/frames and serves the command slot)
parser.add_argument(
    "--serve_camera",
    "--serve-camera",
    dest="serve_camera",
    type=str,
    default=None,
    help="removed in N1: the neutral MuJoCo path serves no cameras, so "
    "providing this fails fast",
)
parser.add_argument(
    "--serve_state_dir",
    "--serve-state-dir",
    dest="serve_state_dir",
    type=str,
    default=None,
    help="serve-registry json directory (default " "UNIGYM_SERVE_DIR or /tmp)",
)
parser.add_argument(
    "--run_log",
    "--run-log",
    dest="run_log",
    type=str,
    default=None,
    help="this run's log file (carried into the serve registry by the spawn builder)",
)
parser.add_argument(
    "--serve_pause",
    "--serve-pause",
    dest="serve_pause",
    action="store_true",
    help="start with the debug step-gate PAUSED: "
    "the engine parks at the FIRST step boundary and "
    "does not advance until `unigym resume` or "
    "`unigym step` (release: `unigym debug --pause` "
    "sets this)",
)
parser.add_argument(
    "--serve_frame_mb",
    "--serve-frame-mb",
    dest="serve_frame_mb",
    type=float,
    default=4.0,
    help="per-slot frame capacity in MB (default 4)",
)


def _peek_backend(config_path: str) -> str:
    """Resolve ``env.backend`` from the run yaml before any engine import.

    Fail-fast contract (backend_contract §1; audit 2026-10 P0-2): an
    unreadable config or a yaml syntax error dies HERE with an actionable
    {error, hint} message -- never a silent fall-back to a default
    backend (a typo'd path on a mujoco config would otherwise ride the
    whole launch chain before dying in ``main()``).  A config that parses
    but omits (or blanks) ``env.backend`` ALSO dies HERE: ``backend`` is
    required and canonical-only.
    """
    try:
        with open(config_path) as f:
            peek = yaml.safe_load(f)
    except (OSError, yaml.YAMLError) as e:
        raise SystemExit(
            f"[collect] error: cannot peek env.backend from config "
            f"{config_path}: {e!r} "
            f"| hint: fix the config path / yaml syntax first -- the "
            f"backend decides the launch chain, no silent default is "
            f"taken"
        ) from e
    if not isinstance(peek, dict):
        raise SystemExit(
            f"[collect] error: config {config_path} must be a yaml mapping "
            f"(got {type(peek).__name__}) "
            f"| hint: see backend_contract §1 (env.backend selects the "
            f"backend; it is required and canonical-only)"
        )
    env = peek.get("env") or {}
    if not isinstance(env, dict):
        raise SystemExit(
            f"[collect] error: config {config_path}: 'env' must be a "
            f"mapping (got {type(env).__name__}) "
            f"| hint: see backend_contract §1 (env.backend selects the "
            f"backend; it is required and canonical-only)"
        )
    backend = env.get("backend")
    if backend is None or not str(backend).strip():
        raise SystemExit(
            f"[collect] error: config {config_path}: 'env.backend' is "
            f"missing/empty | hint: set env.backend to one of: "
            f"{', '.join(CANONICAL_BACKENDS)} "
            f"(canonical names only; non-canonical aliases are rejected)"
        )
    canonical = str(backend).strip().lower()
    if canonical not in CANONICAL_BACKENDS:
        raise SystemExit(
            f"[collect] error: config {config_path}: 'env.backend' = "
            f"{backend!r} is not a canonical env backend | hint: set "
            f"env.backend to one of: {', '.join(CANONICAL_BACKENDS)} "
            f"(canonical names only; non-canonical aliases are rejected)"
        )
    return canonical


backend_label = _peek_backend(parser.parse_known_args()[0].config)


parser.add_argument(
    "--device",
    type=str,
    default="cpu",
    help="device used by the backend simulation (the neutral MuJoCo path is cpu)",
)
parser.add_argument(
    "--headless", action="store_true", help="accepted for CLI parity; headless is always forced"
)
args_cli = parser.parse_args()
args_cli.headless = True

# collect_cli is the sync output driver: it owns the collect output/writer/
# recorder stack.  The runner kind is required at construction and never
# selected dynamically.
args_cli.runner_kind = "sync"


def main():
    with open(args_cli.config) as f:
        cfg = yaml.safe_load(f)
    # Code packs activate through the explicit runtime at this composition
    # boundary; build_spec receives the same runtime (no module global).  A
    # spawned worker is a fresh process, so scenes and asset resources must be
    # discovered here before spec construction.
    from unigym.pack_api import discover

    runtime = discover(entry_points=True)
    runtime.activate_all()
    # runtime layout: the worker ensures the artifact tree too (idempotent;
    # this also covers direct `collect_cli` invocations)
    from unigym import runtime_dirs
    from unigym.core.spawn import load_cfg as _launch_cfg

    runtime_dirs.ensure_tree(_launch_cfg())
    # normalization / scene preset / placeholder expansion / CLI overrides:
    # the pure-data half of the old inline path (unigym/run/spec.py).
    from unigym.run.spec import build_spec
    from unigym.runner.sync_config import parse_sync_config

    spec = build_spec(
        cfg,
        args_cli,
        runtime=runtime,
    )
    sync = parse_sync_config(
        spec.cfg,
        args_cli,
        run_name=spec.run_name,
        runner_kind=spec.runner_kind,
        bridges=spec.bridges,
        recorder=spec.recorder,
        config_path=spec.config_path,
    )

    # A spawned worker may find its own pending run.json ledger
    # (run.json.pending-<mypid>) in out_dir before it starts, so
    # "exists"/"non-empty" is not the collision signal -- a dir holding ONLY
    # our pending ledger is OURS; any real data (shards/meta/summary/videos or
    # a previous run's ledger) rotates to the timestamped sibling.  The pid tag
    # means a shared-name spawn can never clobber the previous run's ledger.
    out_dir = sync.out_dir
    if out_dir is None:
        raise SystemExit("[collect] error: run output dir is unresolved")
    spawn_dir = out_dir
    own_pending = f"run.json.pending-{os.getpid()}"
    if os.path.exists(out_dir) and set(os.listdir(out_dir)) - {"run.json", own_pending}:
        out_dir = f"{out_dir}_{time.strftime('%Y%m%d_%H%M%S')}"
    # ADOPT: the ledger must live where the data lives (file move only --
    # content stays worker-authored).  No rotation -> adopt in place;
    # rotation -> adopt into the rotated dir.
    if os.path.isfile(os.path.join(spawn_dir, own_pending)):
        try:
            os.makedirs(out_dir, exist_ok=True)
            os.replace(os.path.join(spawn_dir, own_pending), os.path.join(out_dir, "run.json"))
        except OSError:
            pass  # ledger stays behind: the scan face keeps listing the
            # run (pending files are read too)
    from dataclasses import replace

    sync = replace(sync, out_dir=out_dir)

    # the only construction point: spec -> live session
    from unigym.run._build import build_run
    from unigym.runner.sync import ComponentRunner

    run = build_run(spec, sync)
    engine = run.runner
    if not isinstance(engine, ComponentRunner):
        raise RuntimeError(
            f"collect_cli built {type(engine).__name__}, expected the component runner"
        )
    try:
        engine.run(stop_when=engine.stop_when)
    finally:
        # normal path: the bridge output component already closed the worker
        # (idempotent);
        # exception path: still DONE + unlink so no zombie segment is left
        run.close()


if __name__ == "__main__":
    main()
