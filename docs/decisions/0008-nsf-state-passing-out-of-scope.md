# 0008: The RVC model is not changed to remove chunk artifacts

Status: deferred

## Decision

RVC may restart its internal oscillator (NSF) at every chunk, which could cause the
rhythm at the chunk length. woys does not change the model. It hides the effect with
a crossfade, 0.25 s chunks and the optional RNNoise chain.

## Why

- A fix in the model needs a new export of every voice, also the ones users bring.
- The current settings already bring the autocorrelation at the chunk length to 0.000.
- It was never confirmed that the oscillator is the cause.

## Alternatives

- **Export the oscillator state:** 12-24 hours of work, plus the new exports.
- **Even longer chunks:** the delay would pass ~700 ms.

## Cost

A few irregular clicks stay audible.

## What would change this

An RVC version that carries this state from chunk to chunk.
