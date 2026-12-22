# Performance numbers

All numbers are wall-clock measurements from one machine. The sample voice at that
time was `amitaro_v2_16k`. The current one, `vctk_p226_v2_40k`, has not been
measured on a GPU yet.

## 1. Hardware and software

- **CPU:** Intel i7-10750H (6c/12t)
- **GPU:** NVIDIA RTX 2070 Mobile (driver `595.71.05`)
- **Kernel:** `7.0.3`
- **Audio:** PipeWire `1.6.4` + `pipewire-pulse` 15.0.0
- **Python:** 3.11.15
- **ML stack:** `torch==2.5.1+cu124`, `onnxruntime-gpu==1.22.0`, cuDNN `9.1.0`

## 2. The whole path, with the default settings

| Metric | Value |
|---|---:|
| Delay from mic to output | ~640 ms |
| Cuts per minute, continuous synthetic speech | 58.2 |
| Autocorrelation at the chunk length (0 = no rhythm) | 0.000 |
| GPU memory | ~1.35 GiB |

With `chunk_seconds = 0.15`, `sola_search_ms = 4.0`, `sola_crossfade_ms = 30.0`
and `sola_context_ms = 100.0` the delay is ~540 ms, with 66.6 cuts per minute and
an autocorrelation of 0.067.

The effect of `gpu_anti_jitter_mode` is measured in
[22-gpu-clock-lock.md](22-gpu-clock-lock.md), the RNNoise chain in
[23-rnnoise-chain.md](23-rnnoise-chain.md).

## 3. Inference only

Source: `tests/test_smoke_rvc_onnx.py` (also `scripts/smoke_rvc_onnx.py`). One
second of audio at 16 kHz goes through ContentVec, RMVPE and the RVC voice. No
audio I/O, no crossfade, no resampling.

```
ORT 1.22.0 · CUDA EP active (CUDAExecutionProvider on RTX 2070)
e2e latency over 10 iters (mean ± stdev):  37.55 ± 10.18 ms  (min 28.84, max 51.93)
  contentvec-f       :  7.55 ms
  rmvpe_wrapped      : 17.12 ms
  amitaro_v2_16k     : 13.86 ms
```

28.84 ms is the steady state. The spread up to 51.93 ms is mostly kernel selection
in the first runs.

## 4. Inference time against chunk size

```
chunk_ms  samples   mean_ms   std_ms   min_ms   max_ms   ×realtime
   500     8000      30.65     7.81    26.32    47.74    16.3×
   250     4000      23.67     0.35    23.17    24.50    10.6×
   200     3200      23.28     0.19    23.00    23.70     8.6×
   150     2400      21.89     0.25    21.53    22.43     6.9×
   120     1920      21.20     0.21    20.93    21.66     5.7×
   100     1600      23.51     0.27    23.18    24.36     4.3×
    80     1280      22.62     0.28    22.23    23.48     3.5×
    60      960      21.37     0.29    20.95    21.93     2.8×
```

Inference takes about the same time (≈22 ms) for chunks from 60 to 250 ms. Below
~120 ms the fixed costs dominate. In the real-time engine the same work takes
longer, because its threads share the Python interpreter lock.

## 5. Where the delay comes from

- **Chunk length.** The engine waits for a full chunk (0.25 s) before it can
  start. ContentVec needs ~80-150 ms of input for stable features, so very short
  chunks sound worse.
- **Output buffer.** `output_latency_ms = 280` absorbs uneven write times. Lower
  values caused audible cuts in voice calls.
- **Inference and PipeWire** make up the rest.

## 6. Where the memory goes

- contentvec-f.onnx fp32: ≈ 700 MiB
- rmvpe_wrapped.onnx fp32: ≈ 400 MiB
- one RVC voice, fp32: ≈ 150 MiB
- ONNX Runtime and cuDNN work space: ~100 MiB

`woys fp16-convert` makes an fp16 RMVPE, which the engine then uses. It saves
262 MiB (1356 → 1094 MiB).

## 7. ONNX Runtime settings

`src/audio/sessions.py` sets them:

- `ORT_ENABLE_ALL` turns on every graph optimizer.
- `cudnn_conv_algo_search = EXHAUSTIVE` times the convolution algorithms once per
  input length and keeps the fastest. The warm-up at engine start pays for that.
- `arena_extend_strategy = kSameAsRequested` grows the memory arena only by what
  is needed.

Tried without a gain:

- **IOBinding** (keeping tensors on the GPU between the models): -1.6 % and
  -0.8 % at chunks of 0.15 s and 0.10 s, which is within noise.
- **TensorRT:** wrong output for RVC. See
  [decision 0001](decisions/0001-ort-vs-tensorrt.md).

## 8. Acoustic loopback

`scripts/bench_loopback.py` plays an impulse into `WoysSink` and records
`woys-mic`. Its result depends on which of the two programs starts first, so do
not rely on it for exact numbers.
