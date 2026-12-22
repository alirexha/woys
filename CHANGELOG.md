# Changelog

All notable changes to this project. Format: [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

## [0.17.1] - 2026-12-22 - updated packages

- The README has a short clip to listen to: a voice before and after woys.
- Dependencies updated to versions with security fixes, among them torch 2.10.0
  and onnx 1.24.0. Run `./install.sh` again to get them; it downloads several GB.
- `woys convert --fp16` no longer runs on GTX 900 and GTX 10 series cards, which
  the new torch does not support. Plain `woys convert` works without a GPU.

## [0.17.0] - 2026-12-22 - open source, with a free sample voice

- woys is now open source under the MIT License. The original work was
  "All Rights Reserved" until this change. The upstream code in `src/server/`
  keeps its own MIT license and copyright notices.
- `NOTICE` lists every upstream file and states the terms of the downloaded
  model weights, which the MIT License does not cover.
- New sample voice: `vctk_p226_v2_40k`, a man reading English, speaker p226 of
  the VCTK corpus. Its license (Apache-2.0, trained on CC BY 4.0 speech) lets
  anyone use it in any program. The old one, `amitaro_v2_16k`, was limited by
  its terms to VCClient, and woys no longer downloads it. `./install.sh` fetches
  the new voice from a fixed revision, checks its SHA-256 and converts it to
  ONNX. See decision 0014.
- If you already have woys: your `amitaro_v2_16k.onnx` stays, and a config or
  profile that names it keeps using it. If your config names no voice, the next
  `./install.sh` switches you to the new one; `woys models use amitaro_v2_16k`
  switches back. Without a new install, nothing changes.
- `scripts/download_weights.py` now needs the woys venv, because it converts the
  sample voice. Run `./install.sh` again, or call it with
  `~/.local/share/woys/venv/bin/python`.
- The interface and `woys diag` call the per-chunk time `avg per chunk` now. The
  old label, `avg total e2e`, read like the whole delay, which is much longer.
- New `CONTRIBUTING.md`. Bug reports and pull requests are welcome.
- Security reports go through GitHub's private report form.
- The README starts with a picture of the interface, made by
  `scripts/shot_tui.py` from sample data.
- Dependabot proposes monthly updates for `uv.lock` and the GitHub Actions.
- Locked packages updated: soundfile 0.14.0 and Pillow 13.0.0 at run time;
  pytest, pytest-asyncio, ruff, mypy and py-spy for development. The fast tests
  pass with them. Nobody has run them on a GPU yet.

## [0.16.2] - 2026-09-30 - unused parts removed

- The evdev global hotkey is gone, with the `[evdev]` extra and the
  `enable_evdev_hotkey` / `evdev_hotkey` config fields. Nothing ever started
  it. Bind `woys toggle` to a desktop shortcut instead (see
  `docs/TROUBLESHOOTING.md`). A `config.toml` that still has the two keys loads
  and saves as before; woys ignores them.
- The Arch package is gone. It never built a working package. `./install.sh` is
  the only install path.

## [0.16.1] - 2026-09-30 - engine split

- `src/audio/engine.py` is split into smaller modules. No behaviour changes: the
  recorded output bytes of the engine loop are the same as before.
- `audio.engine` still exports every name it had.

## [0.16.0] - 2026-09-30 - fixes

Bug fixes. Chunk sizes, latency and the audio settings are unchanged.

### Upgrade notes

- `./uninstall.sh` now keeps your voice models. Pass `--purge-models` to delete
  them. It also removes `woys-pw-out` now.
- `./install.sh` now stops when gcc, make or the PipeWire development headers
  are missing. It also finds `uv` on your PATH or wherever `UV_BIN` points.
- The GPU clock-lock sudoers rule changed: the old `nvidia-smi -lgc *` rule let
  any extra arguments run as root. Replace it with the rule in
  `docs/22-gpu-clock-lock.md`.
- The config lives in `$XDG_CONFIG_HOME/woys/` (default `~/.config/woys/`;
  `WOYS_CONFIG_DIR` overrides). An existing `~/.config/woys/config.toml` is
  still used if the XDG location has none.
- `woys run --autostart` / `--monitor` now apply to that session only.
  `--no-monitor` is new.
- 11 unused runtime dependencies (librosa, scipy, torchaudio, torchcrepe, ...)
  and the `[convert]` / `[worldpitch]` extras are gone.

### Fixed

- A typo in `config.toml` no longer costs your profiles: woys starts on default
  values and refuses to save over the broken file.
- A running TUI no longer deletes profiles you saved, deleted or imported from
  the CLI meanwhile. `profile import` refuses to replace an existing profile
  unless `--force` is given.
- Cached foundation weights are hash-checked and fetched again on a mismatch.
- A corrupt model no longer hangs the engine at "loading sessions". A failed
  model swap keeps the current voice and reports the error.
- An onnxruntime build without a CUDA provider now stops with an error. There is
  no CPU mode.
- `woys diag` fails on a crash, zero processed chunks or dropped chunks. A
  missing configured voice model is an error, not a silent switch to the default
  voice.
- `woys status`, `toggle` and `pitch` are faster (~0.6 s -> ~0.1 s per keypress).
- `woys toggle`, `models use` and `profile use` report failures and exit
  non-zero. Pitch is limited to +-24.
- `woys chain teardown` / `disable` and `woys pw teardown` exit 2 when modules
  stay loaded.

### Security

- Config dir 0700, log dir/files 0700/0600, lock file 0600. An existing
  `$XDG_RUNTIME_DIR/woys` gets owner and mode checks. `models download` refuses
  repo files named like a foundation weight.

## [0.15.0] - 2026-05-16 - reliability and security

### Changed

- `woys run` stops with an error when CUDA is not available. Before, it fell back
  to the CPU, which is 10-50 times too slow.
- `woys` without arguments is now the same as `woys run`: it opens the interface
  and does not start the engine.
- A second `woys run` refuses to start while one is running.
- `woys info` reports ONNX Runtime, the CUDA provider and the active model.
- New `woys chain status --check` for the systemd units.
- `woys convert --fp16` measures the quality of the fp16 model against fp32 and
  prints a warning when it is poor.

### Fixed

- Pitch shift is applied before the coarse pitch is computed, as upstream does.
- Two quick voice changes no longer lose one of them.
- A playback helper that keeps dying stops the engine instead of restarting
  forever.
- Less volume loss at chunk borders in unvoiced sounds (equal-power crossfade).
- Quitting shows an overlay and no longer freezes the interface.
- `models use` saves the choice when the TUI is not running.
- `uninstall.sh` tears down the RNNoise chain.
- A config upgrade keeps values you set on purpose (`_user_overrides`).
- Wrong values in `config.toml` are reported and reset. A `.vcprofile` with wrong
  values is refused.

### Security

- The control socket checks the user id of the caller.
- The path in the generated systemd unit is validated.

## Before 0.15

Short list of the older changes that still matter. The tags hold the older code.

- 0.14.1: apps show one woys microphone while the RNNoise chain is on.
- 0.13.3: device names `woys-clean` and `woys-no-cleanup`.
- 0.13.2: fixed the RNNoise chain sending audio to the speakers.
- 0.13.1: the `m` key in the interface toggles the monitor.
- 0.13.0: optional RNNoise chain (`woys chain`).
- 0.12.4: default `chunk_seconds` 0.15 -> 0.25, with new crossfade settings.
- 0.11.0: optional GPU clock lock and keep-alive (`gpu_anti_jitter_mode`).
- 0.9.0: native PipeWire playback helper `woys-pw-out`; the default since 0.9.1.
- 0.8.0: the fairseq embedder and the `vcclient-cachy` launcher were removed.
- 0.7.0: GC is off while the engine runs, the engine thread gets real-time
  priority, and cuDNN is warmed up for every input length.
- 0.6.5: the microphone `vcclient-mic` was renamed to `woys-mic`.
- 0.6.0: the project was renamed from vcclient-cachy to woys.
- 0.5.0: fast voice changes with a pool of loaded models.
- 0.4.0: `.vcprofile` sharing and the tray icon.
- 0.3.0: model library, profiles and optional fp16 models.
- 0.2.0: speed improvements.
- 0.1.0: first version.
