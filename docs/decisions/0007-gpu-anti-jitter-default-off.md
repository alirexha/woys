# 0007: `gpu_anti_jitter_mode` is off by default

Status: accepted

## Decision

The default is `"off"`. `"both"` is the setting that helps, and users turn it on
themselves.

## Why

On an RTX 2070 Mobile, `"both"` cut the underruns in a real call from 7.3 to 0.2 per
second. But it needs a sudo rule for `nvidia-smi`, uses ~5 W more, and only makes
sense on an NVIDIA laptop GPU with dynamic boost. `"off"` works everywhere.

## Alternatives

- **`"keepalive"`:** needs no sudo, but the GPU clock stays at ~1680 MHz, the same as
  without it.
- **`"clock_lock"`:** needs sudo, and has the same problem.
- **`"both"`:** the best result, but not without the sudo rule.

## Cost

Laptop users get a worse result until they read
[22-gpu-clock-lock.md](../22-gpu-clock-lock.md).

## What would change this

A way to hold the clock without sudo.
