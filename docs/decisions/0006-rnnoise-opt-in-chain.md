# 0006: RNNoise is an optional PipeWire chain

Status: accepted

## Decision

`woys chain enable` adds RNNoise after `woys-mic` and offers the result as
`woys-clean`. It is not part of the engine and not on by default.

## Why

It lowers the audible cuts by 27 %, but adds ~40 ms of delay and needs the system
package `noise-suppression-for-voice`. Not every user wants to pay that. See
[23-rnnoise-chain.md](../23-rnnoise-chain.md) for the measurements.

## Alternatives

- **RNNoise inside the engine:** no system package, but a bundled library and a build
  step.
- **On by default:** ~680 ms of delay for everyone, and a required package.
- **The chain of NoiseTorch:** failed with "No such entity" on PipeWire 1.6.4.

## Cost

Users have to pick `woys-clean` in their apps after the setup.

## What would change this

A voice model without these clicks, or a change in the plugin package.
