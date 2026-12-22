# 0014: `vctk_p226_v2_40k` as the install-time default voice

## Decision

The install-time default voice is `vctk_p226_v2_40k.onnx`: speaker p226 of the
VCTK corpus. `scripts/download_weights.py` downloads the `.pth` from a fixed
revision, checks its SHA-256 and converts it to ONNX. `SAMPLE_VOICE` in
`src/audio/engine_config.py` names it.

## Status

`accepted`. Replaces 0012.

## Context

The old default, `amitaro_v2_16k`, came with a `terms_of_use.txt` that limits it
to use in VCClient. woys is a fork of VCClient, not VCClient, so it should not
send that file to every new user. The repository is public and MIT-licensed; the
voice it installs has to be free for anyone to use in any program.

The rules for the new voice:

- The person who made the model gives a license that allows use, change and
  sharing in any software, also commercially.
- The training speech allows that too, and the speaker agreed to it.
- The download has a fixed revision.
- It is RVC v2 with pitch, as ONNX or as a `.pth` that `woys convert` reads.

## Decision

Default voice = `vctk_p226_v2_40k`, because its license and the source of its
training speech are both open and both can be checked.

## Alternatives considered

- **Keep `amitaro_v2_16k`.** Its terms do not cover woys.
- **`Alpha-Humana/RVC_v2_Rio`** (CC BY 4.0, "based on my own voice"). Good
  terms, and the runner-up. Nothing outside the card shows whose voice it is, and
  the model sits in an 86 MB zip next to an index file woys does not use.
- **`ampixa/nepali-rvc-voices-v1`** (CC BY 4.0, IndicVoices-R). Well documented,
  but the card adds conditions of its own and calls the voices experimental.
- **No default voice.** Honest, but the first run would make no sound until the
  user finds and converts a model.

## Rationale

The model card of `Nekochu/RVC-VCTK_Voice-sample` declares Apache-2.0 and names
the data: "Dataset: VCTK". The VCTK README says: "This corpus is licensed under
the Creative Commons License: Attribution 4.0 International". The corpus was
recorded for speech synthesis; its full title is "English Multi-speaker Corpus
for CSTR Voice Cloning Toolkit". Its speakers are known only by number.

p226 is one of the voices trained with RMVPE pitch, the pitch detector woys uses.

A `.pth` has to be converted once. The engine needs torch, onnx and onnxsim for
`woys convert` anyway, so the installer already has what it takes. The pinned
hash is that of the `.pth`: the bytes of the ONNX file depend on the versions
that export it. A `.pth` is a pickle, but this one loads with torch's safe loader
(`weights_only=True`), so nothing in the file can run code.

An update must not break a working setup. Nothing is deleted, a config that names
the old voice keeps it, and `default_rvc_model()` falls back to the old file when
the new one is not on the disk.

## Trade-offs accepted

- The license is a line in the model card. The repository has no license file.
- The VCTK pages do not publish the consent form the speakers signed.
- The installer does one more step, and `scripts/download_weights.py` no longer
  runs with a bare system Python.
- The ONNX file is ~106 MB; the old one was 64 MB. A 40 kHz voice may also cost
  more GPU time than the old 16 kHz one. Nobody has measured it on a GPU.
- A user who never picked a voice hears a different one after the next install.
  The installer says so.

## Re-litigation triggers

- The model's repository goes away or its license changes.
- A listening test on real hardware says the voice is not good enough.
- A voice with a published consent statement and an ONNX file appears.
