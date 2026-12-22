# 0010: ContentVec stays in fp32

Status: provisional

## Decision

ContentVec runs in fp32. `woys fp16-convert --include-contentvec` can make an fp16
file, but the engine does not use it unless the config names it.

## Why

The fp16 output had a cosine similarity of only ~0.75 with fp32, which changes the
voice. That was measured once, with an old set of voices, so it needs a new test.

## Alternatives

- **fp16 by default:** saves GPU memory, but the quality is not proven.
- **Remove the option:** it could still help on a GPU with 4 GB.

## Cost

More GPU memory than strictly needed.

## What would change this

A test with 3-5 current voices: the same audio through both versions, with a cosine
similarity ≥ 0.95 of the RVC output for all four input lengths.
