#!/usr/bin/env python
"""unigym launcher: the thin command dispatcher for the public core.

Only commands whose owning module still exists are registered.  The retired
daemon/bridge/client surface fails fast with a teaching message instead of
importing a module that is no longer part of the N1 core.
"""

from __future__ import annotations

import argparse
import importlib
import sys

from unigym._optional import MissingExtraError
from unigym.capabilities.traits import CANONICAL_BACKENDS

_SELF = __name__

#: name -> (module, register function, one-line description).  A command
#: module is imported only when that command is dispatched.
_COMMANDS: dict[str, tuple[str, str, str]] = {
    "run": (_SELF, "_register_run", "run one or more collect configs"),
    "wait": (_SELF, "_register_run", "poll completion criteria"),
    "probe-mod": (_SELF, "_register_run", "removed probe surface (teaching error)"),
    "bash": (_SELF, "_register_run", "interactive container with unigym mounts"),
    "pytest": (_SELF, "_register_run", "host venv pytest at repo root"),
    "daemon": (_SELF, "_register_daemon", "removed daemon surface (teaching error)"),
    "doctor": (
        "unigym.scripts.doctor_cli",
        "add_doctor_subparser",
        "health check / env discovery / local-overlay writer",
    ),
    "pack": (
        "unigym.packs.cli",
        "add_pack_subparser",
        "pack registry: list / show / path / doctor",
    ),
    "asset": (
        "unigym.commands.asset_cli",
        "add_asset_subparser",
        "L0 asset primitive: catalog, payload paths and selection locks",
    ),
}


def _removed_run(_args: argparse.Namespace, _extra: list[str]) -> int:
    print(
        "[unigym] the launcher client was removed in N1; run the collector "
        "directly: python -m unigym.scripts.collect_cli --config <run.yaml>",
        file=sys.stderr,
    )
    return 2


def _removed_daemon(_args: argparse.Namespace, _extra: list[str]) -> int:
    print(
        "[unigym] the daemon surface was removed in N1; no daemon process is "
        "started by this core build",
        file=sys.stderr,
    )
    return 2


def _removed_probe(_args: argparse.Namespace, _extra: list[str]) -> int:
    print(
        "[unigym] the probe-mod surface was removed in N1; probe modules are "
        "not part of this core build -- use `unigym doctor` for environment "
        "discovery",
        file=sys.stderr,
    )
    return 2


def _register_run(sub: argparse._SubParsersAction) -> None:
    """Register run/wait/probe-mod/bash/pytest."""
    from unigym.scripts import spawn_spec as ss

    r = sub.add_parser("run", help="run one or more collect configs")
    r.add_argument("config", nargs="+", help="run yaml(s); multiple run in order")
    r.add_argument(
        "-b",
        "--backend",
        choices=CANONICAL_BACKENDS,
        default=None,
        help="override yaml env.backend (canonical names only)",
    )
    r.add_argument("--bg", action="store_true", help="background spawn")
    r.add_argument("--json", action="store_true", help="single JSON document on stdout")
    r.set_defaults(fn=_removed_run)

    w = sub.add_parser("wait", help="poll completion criteria")
    w.add_argument("--state", default=None, help="state json from `run --bg`")
    w.add_argument("--timeout", type=float, default=None)
    w.add_argument("--poll", type=float, default=None)
    w.add_argument("--once", action="store_true", help="single check, no loop")
    w.add_argument("--json", action="store_true", help="single JSON verdict")
    w.set_defaults(fn=_removed_run)

    pm = sub.add_parser("probe-mod", help="removed probe surface (teaching error)")
    pm.add_argument("name", nargs="?")
    pm.add_argument(
        "-b",
        "--backend",
        choices=CANONICAL_BACKENDS,
        default=None,
        help="removed backend override",
    )
    pm.set_defaults(fn=_removed_probe)

    b = sub.add_parser("bash", help="interactive container with unigym mounts")
    b.set_defaults(fn=lambda a, pt: ss.cmd_bash(a, pt))

    t = sub.add_parser("pytest", help="host venv pytest at repo root")
    t.set_defaults(fn=lambda a, pt: ss.cmd_pytest(a, pt))


def _register_daemon(sub: argparse._SubParsersAction) -> None:
    """Register the removed daemon surface as an explicit teaching error."""
    dm = sub.add_parser("daemon", help="removed daemon surface")
    dms = dm.add_subparsers(dest="daemon_cmd")
    for name in ("start", "stop", "status"):
        child = dms.add_parser(name, help=f"removed: daemon {name}")
        child.set_defaults(fn=_removed_daemon)
    dm.set_defaults(fn=_removed_daemon)


def _new_parser() -> tuple[argparse.ArgumentParser, argparse._SubParsersAction]:
    p = argparse.ArgumentParser(prog="unigym", description="UniGym command launcher")
    p.add_argument("--version", action="version", version="unigym (neutral N1 core)")
    return p, p.add_subparsers(dest="cmd", required=True)


def _build_help_parser() -> argparse.ArgumentParser:
    p, sub = _new_parser()
    for name, (_module, _register, description) in _COMMANDS.items():
        sub.add_parser(name, help=description)
    return p


def _load_register(name: str):
    module_name, register_name, _description = _COMMANDS[name]
    if module_name == _SELF:
        return globals()[register_name]
    module = importlib.import_module(module_name)
    return getattr(module, register_name)


def _build_command_parser(name: str) -> argparse.ArgumentParser:
    p, sub = _new_parser()
    _load_register(name)(sub)
    return p


def _command_from_argv(argv: list[str]) -> str | None:
    for token in argv:
        if token == "--":
            break
        if token in ("-h", "--help", "--version"):
            continue
        if token.startswith("-"):
            continue
        return token if token in _COMMANDS else None
    return None


def main(argv: list[str] | None = None) -> None:
    """Parse and dispatch one command; missing extras exit 2 with one line."""
    argv = list(sys.argv[1:] if argv is None else argv)
    command = _command_from_argv(argv)
    try:
        parser = _build_command_parser(command) if command is not None else _build_help_parser()
        a, extra = parser.parse_known_args(argv)
        if a.cmd == "pytest" and not extra:
            extra = ["-q"]
        sys.exit(a.fn(a, extra))
    except MissingExtraError as exc:
        print(f"[unigym] {exc}", file=sys.stderr)
        sys.exit(2)


if __name__ == "__main__":
    main()
