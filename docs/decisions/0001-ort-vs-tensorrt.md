# 0001: ONNX Runtime with CUDA

Status: accepted

## Decision

woys runs its models with the CUDA execution provider of ONNX Runtime. The
TensorRT provider stays in the code as an option (`use_tensorrt = true`), off by
default.

## Why

TensorRT was measured on an RTX 2070 Mobile (ORT 1.22, TensorRT 10.16) and does not
work for these models:

- The fp16 RMVPE model does not load. TensorRT's STFT importer needs Float32 input.
- RVC loads, but its output is wrong. The cosine similarity with the CUDA output is
  0.02 / 0.44 / 0.48 / 0.28 for the four input lengths. It should be ≥ 0.95.
- The speedup is 1.04-1.87×, on ContentVec only.

## Alternatives

- **CPU:** far too slow for real time.
- **A custom inference runtime:** too much work to build and maintain.

## Cost

About 30 lines of code for an option that is off.

## What would change this

A version of ONNX Runtime or TensorRT that fixes the STFT import, or an RVC export
that TensorRT handles. Before TensorRT is turned on for a voice, its output must
reach a cosine similarity ≥ 0.95 with CUDA for all four input lengths. One voice
that passes says nothing about the others.
