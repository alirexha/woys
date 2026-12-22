# 0013: The delay target is ~700 ms, not 80 ms

Status: accepted

## Decision

The first goal was a delay below 80 ms. It is dropped. The limit is now ~700 ms, where
a conversation still feels normal. The default settings give ~640 ms.

## Why

- 80 ms is not possible with RVC here. The audio buffers alone take longer.
- With 0.15 s chunks the delay is ~540 ms, but a rhythm at the chunk length is audible
  (autocorrelation 0.067). With 0.25 s chunks it is gone (0.000). The cleaner sound is
  worth 100 ms.

## Alternatives

- **Keep 80 ms:** a goal that is never met says nothing.
- **~320 ms:** the range where Telegram can still cancel an echo. It needs chunks
  below ~0.10 s, and then the engine drops chunks.

## Cost

People you call on Telegram may hear some echo. The comparison of the two settings was
one listening test on a desktop, not in a call.

## What would change this

Faster models, or a voice model without the rhythm.
