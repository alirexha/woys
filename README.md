# woys

woys changes your voice in real time on Linux: it converts your microphone
with an RVC voice model on your NVIDIA GPU, and apps like Discord see the
result as a normal microphone.

https://github.com/user-attachments/assets/67d0174b-5ea0-4546-91ae-dd36ab0d3a7f

*Turn the sound on. First a woman reads, then the same clip runs through woys
with the sample voice, pitch -12. The clip is LJ Speech (public domain), and
woys processed it on a CPU for this demo.*

![The woys terminal interface while the engine runs: status, model, pitch, latency, audio health and input level](docs/images/tui.png)

*The terminal interface. The numbers in this picture are sample data, not a
measurement. The rows in ms count the work per chunk, not the whole delay from
mic to output, which is ~640 ms (see Status below).*

Support is best effort. Bug reports and pull requests are welcome; see
[CONTRIBUTING.md](CONTRIBUTING.md).

## What you need

- **GPU:** NVIDIA RTX 2070 or better. CUDA support is **required**; there is
  no CPU fallback. The engine has been measured on an RTX 2070 Mobile +
  i7-10750H.
- **VRAM:** ~1.35 GiB measured with the foundation models + the sample
  voice loaded (foundation models dominate; one RVC voice is ~150 MB of
  that). See `docs/05-perf.md`.
- **System RAM:** measured engine RSS peaks at ~1.5 GB with the
  foundation models + one RVC voice loaded. 8 GB total system RAM
  is comfortable for the engine alongside Discord / a game / a
  browser; 16 GB is generous. Below 4 GB free is not tested.
- **OS / audio:** Linux + PipeWire. PipeWire 1.2+ tested; PulseAudio
  / bare-ALSA are not supported (the engine speaks to PipeWire
  directly via `pw-cat` and `pactl`). Tested on CachyOS; other recent
  distros with PipeWire should work but are unverified.
- **Build tools:** `uv`, `gcc`, `make`, `pkg-config` and the PipeWire
  headers. `docs/INSTALL.md` has the package names.
- **Disk:** ~1 GB for the foundation weights + sample voice (more
  if you bring your own RVC voices, typically 60-150 MB each), plus
  ~3.5 GB for the Python environment.
- **Internet:** required on first install to download the foundation
  weights (~700 MB total) and the sample voice (53 MB).

## Install

Two tiers. Tier 1 is the "did it work?" path; Tier 2 is where you
swap in your own voices once Tier 1 produces sound.

### Tier 1: install and hear your voice converted

```bash
git clone https://github.com/alirexha/woys.git
cd woys
./install.sh                  # downloads weights, sets up the venv, registers `woys`
woys run --autostart          # starts the engine + TUI; press `m` to monitor your output through your speakers
```

That's it. Speak into your default mic; press `m` inside the TUI to
hear the converted output through your speakers. Without that, you need
an app like Discord pointed at the new `woys-mic` source to hear it;
see `docs/DISCORD-SETUP.md`.

The `./install.sh` step is the slow one: it downloads ~700 MB of
foundation weights (`contentvec-f.onnx`, `rmvpe_wrapped.onnx`) and
a 53 MB sample voice from HuggingFace. It converts that voice to ONNX
on your machine (`vctk_p226_v2_40k.onnx`). It also creates a Python venv
and installs the engine. Plan for 5-15
minutes depending on your internet connection.

### Tier 2: add more voices

The default install gives you ONE sample voice, a man reading English.
The same collection has more voices on the same open terms. This adds
speaker p311:

```bash
curl -L -o p311.pth https://huggingface.co/Nekochu/RVC-VCTK_Voice-sample/resolve/main/M/p311/Mp311.pth
woys convert p311.pth -o ~/.local/share/woys/models/vctk_p311.onnx
woys models list               # see what's now in your library
woys models use vctk_p311      # pick one by file stem
```

If a HuggingFace repo already holds `.onnx` files, `woys models download
<hf-repo>` fetches them all.

If the TUI is running, `woys models use` hot-swaps the voice right away
(it prints `[models] hot-swapped → …`). Otherwise it saves the choice to
`config.toml` and the next `woys run` loads it.

## What You Get

**The engine:** `woys` ships the inference engine, the PipeWire glue,
a Textual TUI, and a CLI. The smoke-test sample voice
(`vctk_p226_v2_40k.onnx`) comes with `./install.sh` so Tier 1 above
produces audible output without an extra download.

**No bundled voice models beyond the smoke-test sample.** RVC voice
models are downloaded separately from HuggingFace. They're free.
A typical RVC voice is 60-150 MB; download time is 10-60 seconds
on a decent connection.

**Finding more voices:**

- **Start here:** [`Nekochu/RVC-VCTK_Voice-sample`](https://huggingface.co/Nekochu/RVC-VCTK_Voice-sample),
  the repo `./install.sh` pulls the sample voice from. It has three male
  and seven female speakers of the VCTK corpus, as `.pth` files under
  Apache-2.0. See `docs/MODELS.md` for the terms and the credits.
- **Browse more:** [`huggingface.co/models?other=rvc`](https://huggingface.co/models?other=rvc)
  — search for "rvc" or "voice changer"; many community voice
  models live here.
- **Legal:** RVC voice clones are subject to whatever license the
  uploader applied (often unclear). **For your own use anything you
  have rights to is fine; for streaming or recording with someone
  else's voice, get permission. Voice cloning of public figures
  without consent is legally and ethically hazardous.** See
  `docs/MODELS.md` for the full license discussion (including the
  GPL-3.0 status of the foundation weights).

**Converting your own `.pth`:** if you have an RVC checkpoint
`.pth` file (the format most community RVC tools produce), `woys
convert` exports it to `.onnx` for use with this engine. See
`docs/MODELS.md`.

## Status (v0.17.0)

woys works for daily use on the machine it was made on: a laptop with an RTX
2070 Mobile and an i7-10750H. Other hardware has not been measured.

Measured there with the default settings:

- **Delay from mic to output: ~640 ms.** Most of it is audio buffering: the
  engine works on chunks of 0.25 s.
- **Inference alone: 37.55 ms** on average for one second of audio, outside the
  engine. The test in `tests/test_smoke_rvc_onnx.py` fails above 80 ms.
- **Audible cuts: 58.2 per minute** in continuous synthetic speech. Most are
  short clicks. They do not repeat in a rhythm (autocorrelation at the chunk
  length: 0.000).
- **GPU memory: ~1.35 GiB**, almost all of it for the foundation models.

These numbers come from the earlier sample voice. The current one has not been
measured on a GPU yet. `docs/05-perf.md` has the details.

Two settings in `~/.config/woys/config.toml` change the balance:

- `chunk_seconds = 0.15` lowers the delay to ~540 ms, with more cuts.
- `gpu_anti_jitter_mode = "both"` keeps the GPU clock steady between chunks. On
  the test laptop it cut the underruns in a real call from 7.3 to 0.2 per second
  (measured with 0.15 s chunks). It is off by default because it needs a sudo
  rule. It uses stock clocks only and is undone when the engine stops. See
  `docs/22-gpu-clock-lock.md`.

## What it is

woys is a fork of
[w-okada/voice-changer](https://github.com/w-okada/voice-changer) (MIT), cut down
to one job: RVC voices on Linux. It has a terminal interface instead of the web
page, a virtual microphone through PipeWire that stays available, and one
install script. The other voice engines and the Windows, WSL and macOS code are
gone.

## Goals

- Clean sound first, then a low delay. The delay should stay below ~700 ms, where
  a conversation still feels normal.
- NVIDIA GPU only, with ONNX Runtime. No CPU mode.
- One command to install: `./install.sh`.
- No silent failures: if the GPU, the virtual mic or a model is missing, woys
  says so and stops.

## Hooking up apps

Once the engine is running, apps see a new audio input device: the
PipeWire source `woys-mic`, which input pickers that show descriptions
(Discord, pavucontrol, KDE) list as **`woys-no-cleanup`**. Point your
app's input at it:

- **Discord:** `docs/DISCORD-SETUP.md` (note: disable Discord's
  Krisp noise suppression — it eats RVC output).
- **CS2:** `docs/CS2-SETUP.md`.
- **Any PipeWire-aware app:** pick `woys-no-cleanup` (or `woys-mic`,
  if the app lists node names) from its input-device picker.

If you enable the RNNoise post-processing chain (next section), apps
show `woys-clean` (cleaned) as the one option to pick. The raw source
is still there, labelled `_internal-raw-bypass` (node name `woys-mic`).

### Optional: RNNoise chain

If you want a further ~27% cut reduction at +40 ms additional
latency cost, install the LADSPA plugin and let `woys` manage the
chain:

```bash
sudo pacman -S noise-suppression-for-voice  # Arch / CachyOS; other distros: look for `rnnoise` LADSPA
woys chain enable    # systemd user unit; loads now + on every login
# in your app, select `woys-clean` (the cleaned daily driver)
# raw path while the chain is on: `_internal-raw-bypass` (node woys-mic)
woys chain disable   # remove unit + tear down chain
```

For one-shot use without systemd:

```bash
woys chain setup
woys chain status    # shows modules, sources, ALSA-leak self-check
woys chain teardown
```

See `docs/23-rnnoise-chain.md` for the measurements.

## Credits

This fork is built on the work of **[w-okada](https://github.com/w-okada)**
and the original [voice-changer](https://github.com/w-okada/voice-changer)
project. Any code within `src/server/` that descends from upstream remains
under the original MIT license (full text in `src/server/LICENSE`), as
does the local `upstream/` reference clone some development checkouts
keep (it is not tracked in this repository). Everything outside
`src/server/` is original work by alirexha.

## License

[MIT](LICENSE). The upstream code in `src/server/` is also MIT, with its own
copyright notices in [`src/server/LICENSE`](src/server/LICENSE).
[`NOTICE`](NOTICE) lists which files come from upstream.

The license covers the code, not the voice models. The models that
`./install.sh` downloads have their own terms: GPL-3.0 for the foundation
weights, and Apache-2.0 for the sample voice, whose training speech (the
VCTK corpus) is CC BY 4.0. See
[`docs/MODELS.md`](docs/MODELS.md).
