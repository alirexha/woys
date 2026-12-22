# Decision records

Why some parts of woys are the way they are. Each file covers one decision: what
was picked, why, what it costs, and what would change it.

| #    | Decision | Status |
|------|----------|--------|
| [0001](0001-ort-vs-tensorrt.md) | ONNX Runtime with CUDA; TensorRT is optional and off | accepted |
| [0002](0002-rvc-as-vc-method.md) | RVC is the only voice model type | accepted |
| [0003](0003-textual-tui-vs-alternatives.md) | Textual for the terminal interface | accepted |
| [0004](0004-sample-rate-48000.md) | 48 000 Hz for input and output | accepted |
| [0005](0005-toml-config.md) | TOML for config files | accepted |
| [0006](0006-rnnoise-opt-in-chain.md) | RNNoise is an optional PipeWire chain | accepted |
| [0007](0007-gpu-anti-jitter-default-off.md) | `gpu_anti_jitter_mode` is off by default | accepted |
| [0008](0008-nsf-state-passing-out-of-scope.md) | The RVC model itself is not changed to remove chunk artifacts | deferred |
| [0009](0009-native-pipewire-helper-in-c.md) | The playback helper is written in C | accepted |
| [0010](0010-fp16-contentvec-evaluation-stale.md) | ContentVec stays in fp32 | provisional |
| [0012](0012-amitaro-default-voice.md) | `amitaro_v2_16k` as the default voice | replaced by 0014 |
| [0013](0013-latency-target-retired.md) | The delay target is ~700 ms, not 80 ms | accepted |
| [0014](0014-vctk-p226-default-voice.md) | `vctk_p226_v2_40k` as the default voice | accepted |

`provisional` means: this is how it works today, but it needs a new measurement.
`deferred` means: an open question.

To add one, copy the structure of an existing file, use the next free number and
add a line to the table.
