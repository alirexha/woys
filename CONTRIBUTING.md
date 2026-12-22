# Contributing to woys

Bug reports, fixes, docs and ideas are welcome. For a large change, open an
issue first so we can agree on the approach before you spend time on it.
Support is best effort, so a reply can take a while.

Contributions are accepted under the [MIT License](LICENSE), the same as the
rest of the project.

## Set up

You need [uv](https://docs.astral.sh/uv/). You do not need a GPU or PipeWire
for the lint checks and the fast tests.

```bash
git clone https://github.com/alirexha/woys.git
cd woys
uv python install 3.11
uv sync --frozen --extra dev
```

The sync downloads torch and ONNX Runtime, so the first one is large.

The fast tests also need the `pactl` program and the PortAudio library. On
Debian or Ubuntu:

```bash
sudo apt-get install -y pulseaudio-utils libportaudio2
```

To run woys itself, follow [docs/INSTALL.md](docs/INSTALL.md).

## Checks

CI runs these commands on every pull request. Run them before you push:

```bash
uv run ruff check src/ scripts/ tests/
uv run ruff format --check src/ scripts/ tests/
uv run mypy --strict src/woys/ src/audio/ src/tui/
uv run pytest -m "not slow"
shellcheck -S error install.sh uninstall.sh
bash scripts/check_version_drift.sh
```

If you change the dependencies in `pyproject.toml`, update both lock files and
commit them. CI fails when `requirements.txt` is out of date:

```bash
uv lock
uv pip compile pyproject.toml -o requirements.txt --quiet
```

Tests marked `slow` need an NVIDIA GPU, PipeWire or downloaded voice models.
CI skips them. If your change touches the engine and you have the hardware,
run them too and say so in the pull request:

```bash
uv run pytest -m slow
```

## Changes to timing need measurements

Buffer sizes, chunk length, crossfade settings, thread priority and GPU clock
handling all trade latency against clean sound, and the result depends on the
hardware. A change to any of them, or to their defaults, needs:

- numbers from before and after, measured the same way on the same machine;
- the GPU, CPU, driver version, PipeWire version and `config.toml` values used;
- the command you ran, so somebody else can repeat it.

`woys diag` and the `scripts/bench_*.py` files are the usual tools.
[docs/05-perf.md](docs/05-perf.md) holds the existing results. If you cannot
measure a change, open an issue and describe the idea instead.

## Other rules

- `src/server/` is upstream code from
  [w-okada/voice-changer](https://github.com/w-okada/voice-changer). Leave its
  files, its `LICENSE` and its copyright notices as they are.
- Do not commit voice models or recordings of real people.
- Add a line under `## [Unreleased]` in `CHANGELOG.md` for anything a user
  would notice.
- Report security problems privately, as described in
  [SECURITY.md](SECURITY.md).
