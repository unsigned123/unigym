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

### External sink and runner seams

`test_external_sink.py` builds a real tiny-arm run over `World.flat()` and
injects the importable custom sink from `tests/_support/fakes/external_sink.py`
by API (`SinkConfig(factory=...)`) and by a temporary YAML `sink.factory` path.
It drives the full `runner.run(stop_when=instance.stop_when)` loop, proves the
sink saw all four lifecycle callbacks and stopped after two episodes.

`test_sink_selection_paths.py` proves the default collect, explicit collect,
custom `sinks=` and `sink:` shorthand paths all build and run. The baseline
tests cover the neutral env/session lifecycle and state writes.

## Run explicitly

```bash
pytest tests/integration -q
python tools/ci/run_lane.py --lane integration
```
