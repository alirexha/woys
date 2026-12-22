# 0004: 48 000 Hz for input and output

Status: accepted

## Decision

`mic_rate` and `sink_rate` are 48 000 Hz by default. The engine converts to 16 kHz
for the models and back.

## Why

48 000 Hz is the default rate of PipeWire and of most USB mics. With the same rate,
neither PipeWire nor the app has to resample again.

## Alternatives

- **44 100 Hz:** PipeWire would resample to 48 000 anyway.
- **16 000 Hz:** the rate of the models, but it sounds thin in apps, and the mic does
  not deliver it.
- **96 000 Hz:** more work and no gain, because the models take 16 kHz.

## Cost

Two resamplers run in the engine. Their cost is small. A voice with a 48 kHz output
skips the second one.

## What would change this

Another default rate in PipeWire, or models that need another input rate.
