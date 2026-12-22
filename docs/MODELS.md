# Voice models — finding, converting, swapping

woys ships **no bundled voice models**. The `install.sh` step pulls
foundation weights (contentvec, RMVPE) and a single small public RVC
voice model (`amitaro_v2_16k.onnx`) for the smoke test. Everything else you
add yourself.

## Where models live

All weights cache under:

```
~/.local/share/woys/models/
```

| File                      | Role                                                | Size  |
|---------------------------|-----------------------------------------------------|-------|
| `contentvec-f.onnx`       | Content encoder (extracts speaker-agnostic feats)   | 360 MB |
| `rmvpe_wrapped.onnx`      | Pitch (f0) detector — RVC's preferred              | 345 MB |
| `amitaro_v2_16k.onnx`     | Sample RVC voice (has its own terms, see below)    | 64 MB |
| `<your-voice>.onnx`       | Whatever voice models you drop in here              | varies |

> Old versions of woys also kept `hubert_base.pt` (~180 MB) for the
> fairseq embedder fallback. Since v0.8.0 the embedder is always ONNX
> contentvec; `hubert_base.pt` is no longer needed and is no longer
> downloaded.

**Licenses of these files.** The MIT License of woys covers its code, not the
models. woys never redistributes them: `scripts/download_weights.py` fetches
them from Hugging Face to your own machine.

- `contentvec-f.onnx` and `rmvpe_wrapped.onnx` are under **GPL-3.0**. Both
  come from [`wok000/weights_gpl`](https://huggingface.co/wok000/weights_gpl)
  (`content-vec/contentvec-f.onnx` and `rmvpe/rmvpe_20231006.onnx`), and its
  model card declares that license. If you build something that BUNDLES these
  files (a Docker image, a Flatpak, an install tarball), you must meet the
  GPL-3.0 terms for them.
- `amitaro_v2_16k.onnx`, the sample voice, has its own
  [terms of use](https://huggingface.co/wok000/vcclient_model/blob/main/rvc_v2_alpha/amitaro16k/terms_of_use.txt)
  (in Japanese). They limit the model to use in VCClient, the program woys was
  forked from. They also require you to say openly that your voice was converted
  to Amitaro's, and they rule out sensitive content. woys downloads this voice
  for the first test only; read the terms before you use it for anything else.
  The voice owner's own rules: <https://amitaro.net/voice/voice_rule/>.

## Finding RVC models

RVC ONNX models float around the internet. Common sources:

- **Hugging Face** — search [`models?other=rvc`](https://huggingface.co/models?other=rvc).
  The `wok000` and `lj1995` repos host the foundation weights and many sample voices.
- **weights.gg** — community hub with thousands of `.pth` voice clones.
- **Rejekts / RVC_PlayGround** Spaces — usable for testing without download.

License rules:
- For *your own* use, anything you have rights to is fine.
- For *streaming or recording* with someone else's voice, get permission.
  Voice cloning of public figures without consent is legally and ethically
  hazardous.

## Adding an ONNX model

If you already have an `.onnx`:

```
cp /path/to/your-voice.onnx ~/.local/share/woys/models/
```

To switch the engine to it, edit `~/.config/woys/config.toml`:

```toml
rvc_model = "/home/<you>/.local/share/woys/models/your-voice.onnx"
```

Restart the TUI (`q` then `woys run --autostart`) — the new model
loads on engine start.

## Converting `.pth` → `.onnx`

As of v0.2.0, `woys convert` is the one-liner path:

```
woys convert /path/to/your-voice.pth
# → writes /path/to/your-voice.onnx
# → validates the result loads in the engine before exiting
```

Flags:

- `-o /custom/output.onnx` — pick the output path (default: alongside input)
- `--opset 17` — ONNX opset (default 17, matches the engine)
- `--fp16` — half-precision export. RVC v2 models only; v1 quality often degrades

The subcommand probes the `.pth` automatically: detects v1 vs v2,
embedding channels, sample rate, f0 vs nono variant. If the file isn't a
recognized RVC checkpoint, you get a clear error (not a silent failure).

If the auto-probe fails on an exotic checkpoint, the manual paths below
are still available:

### Option A — upstream voice-changer's web UI

If you have Docker:

```
docker run -d --gpus all --rm -p 18888:18888 \
    --name vcclient-upstream wokad/voice-changer:latest
```

1. Open `http://localhost:18888`.
2. Click **Edit** on a slot, upload your `.pth`. (Any `.index` file
   upstream's UI offers is not used by woys -- the optional faiss
   speaker-similarity index is not supported. See "Voice quality
   tips" below for details.)
3. Click **Export ONNX**. The result lands in the slot directory.
4. `docker exec vcclient-upstream find /resources -name '*.onnx'` → copy out.
5. `docker stop vcclient-upstream`.

This is the easiest path because upstream's converter handles the metadata
inspection (sample rate, embedder type, f0 flag, etc.) automatically.

### Option B — manual `torch.onnx.export`

For users who don't want Docker, here's the minimal recipe. **You need to know
the model's flavor first** — that's `RVC v1`, `v2`, with-f0 / without-f0, and
`embChannels` of 256 (v1) or 768 (v2). Most models off Hugging Face are v2 / 768
/ with-f0; weights.gg metadata usually mentions it.

```python
# convert_pth_to_onnx.py — drop into woys root and run
import sys, torch
sys.path.insert(0, "src/server")  # so upstream-style imports resolve

from voice_changer.RVC.onnxExporter.SynthesizerTrnMs768NSFsid_ONNX import (
    SynthesizerTrnMs768NSFsid as Synth,
)

PTH = "your-voice.pth"          # input
OUT = "your-voice.onnx"         # output

# A .pth is a pickle: weights_only=True refuses to run code embedded in
# it. If that fails for your file, switch to weights_only=False only for
# a .pth you trust -- it executes whatever the file contains.
state = torch.load(PTH, map_location="cpu", weights_only=True)
hps = state.get("config")
if hps is None:
    raise SystemExit("model file has no embedded config — use Option A instead")

net = Synth(*hps, is_half=False)
net.load_state_dict(state["weight"], strict=False)
net.eval()

# Dummy inputs — match RVC's expected dtypes/shapes.
feats = torch.randn(1, 200, 768)              # content vec, 768-dim for v2
p_len = torch.LongTensor([200])
pitch = torch.LongTensor([[0] * 200])
pitchf = torch.zeros(1, 200)
sid = torch.LongTensor([0])

torch.onnx.export(
    net, (feats, p_len, pitch, pitchf, sid), OUT,
    input_names=["feats", "p_len", "pitch", "pitchf", "sid"],
    output_names=["audio"],
    opset_version=17,
    dynamic_axes={
        "feats":  {1: "feats_dynamic_axes_1"},
        "pitch":  {1: "pitch_dynamic_axes_1"},
        "pitchf": {1: "pitchf_dynamic_axes_1"},
    },
)
print(f"wrote {OUT}")
```

Run:

```
~/.local/share/woys/venv/bin/python convert_pth_to_onnx.py
```

For 256-dim (v1) models, swap the import to `SynthesizerTrnMs256NSFsid_ONNX`
and change `feats` to `(1, 200, 256)`.

For nono (no-f0) models, swap to `..._nono_ONNX` and drop the `pitch`/`pitchf`
inputs.

### (v0.2.0+ has the convert subcommand — see top of this section.)

## Voice quality tips

- **Use 40k models for quality, 16k for latency.** The amitaro_v2_16k sample
  is ideal for testing latency; for production-quality voice, 40k is better.
- **Pitch shift should match speaker pitch.** A male-to-female voice usually
  needs `+12` semitones; female-to-male `-12`. Start at 0 and tweak with `+`/`-`.
- **woys is index-free.** RVC's optional faiss `.index` file
  (speaker-similarity blending during conversion) is NOT supported.
  Per pre-fix
  `woys models download` fetched any `.index` file in the HF repo
  but the engine never consumed it (`index_rate` had no
  implementation). The product decision was to drop the unused
  download and the `faiss-cpu` runtime dependency rather than
  implement an unused feature. The `.pth` -> `.onnx` conversion
  path also does not use the index.

## Removing a model

Just delete the `.onnx` file. If it was the active model, the engine falls
back to the configured default on next start.

```
rm ~/.local/share/woys/models/old-voice.onnx
```
