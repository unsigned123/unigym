"""core.session -- attached run operations .

The bodies of the client.py SHM-family
commands (pause/resume/step/inspect) extracted behind explicit-argument
methods.  A Session is a STATELESS-ATTACH
object: one temporary SHM attach (design §1(4)), one command at a time
(single-controller discipline, runtime_contract §3), closed as soon as
the operation returns.  The daemon's /api/op/<run>/<op> handlers call
these; during the CLI migration the CLI calls them directly (SCAFFOLDING
-- removed in the final step when the CLI switches to daemon HTTP only).

Output FORMATTING stays in the CLI layer (stdout shapes are the stable
contract); Session returns plain data and raises typed errors whose
messages are the exact pre-daemon CLI strings (minus the "[unigym <cmd>]"
prefix, which is CLI formatting).
"""

from __future__ import annotations

from pathlib import Path

from unigym.runtime import bridge as _bridge
from unigym.runtime.bridge import ShmClient

_REPO_ROOT = Path(__file__).resolve().parents[2]


class SessionError(RuntimeError):
    """Attach/resolution failure (message = pre-daemon CLI text minus
    prefix)."""


class SessionOpError(SessionError):
    """A command failed (ack status=1, timeout, or missing frame)."""

    hint: str


def resolve_run_id(run: str, state_dir: str | None = None) -> str:
    """`latest` -> newest live run id (else the id unchanged)."""
    if run != "latest":
        return run
    ids = _bridge.active_run_ids()
    if not ids:
        raise SessionError("no live bridge run (start with: unigym run CONFIG --serve)")
    return ids[-1]


def attach(run: str, timeout_s: float = 10.0, state_dir: str | None = None) -> Session:
    """Attach to a live run (temporary SHM attach; closes via close())."""
    run_id = resolve_run_id(run, state_dir)
    try:
        client = ShmClient(run_id)
    except (_bridge.BridgeError, FileNotFoundError) as e:
        raise SessionError(f"cannot attach to '{run}': {e}") from e
    return Session(client, timeout_s=timeout_s, state_dir=state_dir)


class Session:
    """One temporary attach; explicit-argument operations (§2 discipline)."""

    def __init__(self, client: ShmClient, timeout_s: float = 10.0, state_dir: str | None = None):
        self.client = client
        self.timeout_s = float(timeout_s)
        self.state_dir = state_dir

    # -- pass-through identity/status -----------------------------------
    @property
    def run_id(self) -> str:
        return self.client.run_id

    @property
    def phase(self) -> str:
        return self.client.phase

    @property
    def paused(self) -> bool:
        return self.client.paused

    @property
    def port(self) -> int:
        return self.client.port

    def status(self) -> dict:
        """Full SHM status snapshot (read-only)."""
        return self.client.read_status()

    def close(self) -> None:
        self.client.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    # -- commands ---------------------------------------------------------
    def _send(self, cmd: str, payload: dict | None = None, timeout_s: float | None = None) -> dict:
        timeout = self.timeout_s if timeout_s is None else timeout_s
        try:
            status, res = self.client.send(cmd, payload, timeout=timeout)
        except _bridge.BridgeTimeout as e:
            raise SessionOpError(str(e)) from e
        except _bridge.BridgeError as e:
            # 'run finished before ack ...' races (run dies between the
            # attach and the ack poll) used to escape every daemon-level
            # ``except SessionError`` clause and crash the HTTP handler
            # with an empty response -- normalize like BridgeTimeout.
            raise SessionOpError(str(e)) from e
        if status != 0:
            err = res.get("error", res) if isinstance(res, dict) else str(res)
            exc = SessionOpError(err)
            # run-side handlers may attach a next-action hint; carried for
            # the daemon's {error, hint} face
            if isinstance(res, dict) and res.get("hint"):
                exc.hint = res["hint"]
            raise exc
        return res

    def pause(self, timeout_s: float | None = None) -> dict:
        """Freeze at the step boundary -> {"phase", "paused"} post-state."""
        self._send("pause", timeout_s=timeout_s)
        return {"phase": self.phase, "paused": self.paused}

    def resume(self, timeout_s: float | None = None) -> dict:
        self._send("resume", timeout_s=timeout_s)
        return {"phase": self.phase, "paused": self.paused}

    def shutdown(self, timeout_s: float | None = None) -> dict:
        self._send("shutdown", timeout_s=timeout_s)
        return {"phase": self.phase, "paused": self.paused}

    def step(self, n: int = 1, timeout_s: float | None = None) -> dict:
        """Auto-pause then queue n policy steps (stays paused).

        Returns {"auto_paused", "stepping", "hint"} -- exactly the keys
        of the `unigym step --json` document (minus the constant
        ok:true, which is CLI formatting).
        """
        auto_paused = False
        if not self.paused:
            try:
                self._send("pause", timeout_s=timeout_s)
            except SessionOpError as e:
                raise SessionOpError(f"pause failed: {e}") from e
            auto_paused = True
        res = self._send("step", {"n": int(n)}, timeout_s=timeout_s)
        return {
            "auto_paused": auto_paused,
            "stepping": res.get("stepping", int(n)),
            "hint": res.get("hint"),
        }

    def inspect(
        self,
        expr: str | None = None,
        target: str | None = None,
        key: str | None = None,
        timeout_s: float | None = None,
    ) -> dict:
        """Debug console: eval expr / fixed query / summary -> ack result."""
        if expr:
            payload = {"target": "eval", "expr": expr}
        elif target:
            payload = {"target": target, "key": key}
        else:
            payload = {"target": "summary"}
        return self._send("inspect", payload, timeout_s=timeout_s)

    def query(self, kind: str, timeout_s: float | None = None, params: dict | None = None):
        """Typed structured query (runtime_contract §4 cmd 10-11,16).

        ``metrics`` -> the typed document itself; ``config`` -> the
        effective-config snapshot (or None); ``scene`` -> the curated
        scene face (``params={"full": True}`` = the raw escape hatch).
        """
        res = self._send(kind, params, timeout_s=timeout_s)
        if kind == "metrics":
            return res
        return res.get(kind)
