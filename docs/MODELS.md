# Voice models — finding, converting, swapping

woys ships **no bundled voice models**. The `install.sh` step pulls
foundation weights (contentvec, RMVPE) and a single small public RVC
voice model (`vctk_p226_v2_40k.onnx`) for the first test. Everything else you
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
| `vctk_p226_v2_40k.onnx`   | Sample RVC voice (Apache-2.0, see below)           | 106 MB |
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
- `vctk_p226_v2_40k.onnx`, the sample voice, is under **Apache-2.0**. You may
  use, change and share it in any program, also commercially. Nekochu trained it
  and published it in
  [`Nekochu/RVC-VCTK_Voice-sample`](https://huggingface.co/Nekochu/RVC-VCTK_Voice-sample)
  (`M/p226/rmvpe/Mp226rmvpe.pth`, fixed at commit
  `005c2f948ee9dafd7e3aa7f261b4c3a24beebeef`). `scripts/download_weights.py`
  checks the file's hash and converts it to ONNX with the code behind
  `woys convert`.

  The training speech is speaker p226 of the
  [CSTR VCTK Corpus](https://datashare.ed.ac.uk/handle/10283/3443) (version
  0.92) by Christophe Veaux, Junichi Yamagishi and Kirsten MacDonald, University
  of Edinburgh. Its license is
  [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), which asks for this
  credit. Keep the credit if you share the voice or build on it. The speakers
  gave their voices for a public corpus; do not try to find out who they are.

**The old sample voice.** woys 0.16.2 and earlier installed
`amitaro_v2_16k.onnx`. Its
[terms of use](https://huggingface.co/wok000/vcclient_model/blob/main/rvc_v2_alpha/amitaro16k/terms_of_use.txt)
(in Japanese) limit it to use in VCClient, the program woys was forked from, so
woys no longer downloads it. An update leaves your copy where it is:

- If `config.toml` or a profile names it, woys keeps using it.
- If `config.toml` names no voice, woys now uses the new sample voice. It uses
  the old one only when the new one is not on the disk.
- `woys models use amitaro_v2_16k` brings it back. Read its terms first, and the
  voice owner's own rules: <https://amitaro.net/voice/voice_rule/>.

## Finding RVC models

RVC ONNX models float around the internet. Common sources:

- **Hugging Face** — search [`models?other=rvc`](https://huggingface.co/models?other=rvc).
  The license tag there is often wrong or empty. Look for a card that says whose
  voice it is and what the training audio allows.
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

- **Use 40k models for quality, 16k for latency.** The sample voice is a 40k
  model.
- **Pitch shift should match speaker pitch.** A male-to-female voice usually
  needs `+12` semitones; female-to-male `-12`. Start at 0 and tweak with `+`/`-`.
  The sample voice is a man's.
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
