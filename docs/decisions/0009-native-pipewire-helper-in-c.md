# 0009: The playback helper is written in C

Status: accepted

## Decision

`bin/woys-pw-out.c` plays the converted audio. It reads samples from stdin into a ring
buffer, and PipeWire's real-time callback copies from there.

## Why

The real-time thread must never wait for data. `pw-cat` reads stdin inside that
thread. When a chunk arrives late, it plays zeros for one PipeWire quantum (21.33 ms),
which is heard as a cut. In the C helper the real-time thread only copies memory.

## Alternatives

- **`sounddevice` / PortAudio:** one more layer with its own buffering.
- **`pipewire-python`:** not maintained.
- **`ctypes` or `cffi`:** Python code must not run in the real-time thread.
- **`pw-cat`:** has the problem above. It is still available as an option.

## Cost

The install needs gcc, make and the PipeWire headers. `pacat` and `pw-cat` stay in the
code as other backends.

## What would change this

A maintained tool or library that does the same.
