# 0012: `amitaro_v2_16k` as the default voice

Status: replaced by [0014](0014-vctk-p226-default-voice.md)

## Decision

The installer downloaded `amitaro_v2_16k.onnx` so that a first run makes sound.

## Why it was replaced

The voice has its own `terms_of_use.txt`, which limits it to use in VCClient. Its
repository, `wok000/vcclient_model`, declares no license for the whole. See
`docs/MODELS.md` and `NOTICE`.
