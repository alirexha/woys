# 0002: RVC is the only voice model type

Status: accepted

## Decision

woys supports RVC models only. The upstream project, w-okada/voice-changer, also had
MMVC, Beatrice, so-vits-svc and DDSP-SVC. That code was removed.

## Why

- **Voices:** most voices that people share are RVC `.pth` files.
- **Speed:** RVC v2 handles a 250 ms chunk in 16-100 ms on an RTX 2070 Mobile.
- **Export:** upstream already had a working ONNX export for RVC.

## Alternatives

- **FreeVC:** good quality, but few trained voices.
- **KNN-VC:** needs a data set of the target voice at run time.
- **OpenVoice and similar:** driven by text, not made for live input.
- **so-vits-svc:** heavier, with a longer warm-up.

## Cost

RVC makes small artifacts where two chunks meet. woys hides them with a crossfade,
longer chunks and the optional RNNoise chain. Each voice is its own file.

## What would change this

A newer model type with as many voices, an ONNX export and fewer artifacts.
