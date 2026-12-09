# tests/integration

Composition, CLI, subprocess and real-run paths. Integration tests are
automatically tagged `slow` and are outside the fast lane.

## Current scope

### CLI subprocess smoke

`test_cli_smoke.py` runs the launcher (`python -m unigym.scripts.launch`) as a
real subprocess from the repository root, in a clean environment with the
dispatch overrides removed. It proves the process boundary only:

- top-level `--help` renders the command surface and exits 0;
- an unknown subcommand is an argparse usage error (exit 2);
- `run --help` renders the canonical backend choice without an asset/deps root;
- the removed daemon surface is still visible and fails fast with a teaching
  error rather than an import traceback.

No simulator, network, GPU or daemon is started. Assertions use stable CLI
tokens, not full help wording or machine paths.

### Runner seams and removed output grammar

`test_run_runner_kind.py` builds a real tiny-arm run over `World.flat()` for
both runner kinds and proves the external runner owns no writer/logger/value
store/bridge, while the sync runner builds the component runner.  It also
proves the removed `sink:` / `sinks:` config grammar fails fast with a teaching
error for every runner kind.

`test_run_session_baseline.py` covers the neutral backend/session lifecycle,
state writes and the built-in component pipeline (`action`, `observation`,
`output:collect`, `output:bridge`).

## Run explicitly

```bash
pytest tests/integration -q
python tools/ci/run_lane.py --lane integration
```
