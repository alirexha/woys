# RNNoise chain

The remaining clicks in the converted voice are short artifacts of the RVC model.
RNNoise, a noise suppressor, removes some of them. woys can put it after its
virtual mic and offer the result as a second microphone, `woys-clean`.

It is optional. It adds ~40 ms of delay and needs a system package.

## Measured impact

60 s of synthetic speech, `gpu_anti_jitter_mode = "both"`, RTX 2070 Mobile, both
sources recorded at the same time:

| metric | woys-mic | cleaned | change |
|---|---:|---:|---:|
| cuts/min | 75.4 | **54.7** | **-27 %** |
| delay from mic to output | ~640 ms | ~680 ms | +40 ms |

## Setup

```bash
sudo pacman -S noise-suppression-for-voice
woys chain enable
```

`woys chain enable` installs a systemd user unit. It loads the chain now and on
every login. To remove it:

```bash
woys chain disable
```

Without systemd:

```bash
woys chain setup    # loads now; gone after a reboot
woys chain teardown # unloads
```

`woys chain status` shows the loaded modules, the sources apps can see, and
whether audio leaks to the speakers. `woys chain status --check` exits non-zero
when that check fails, and also when `pactl` or `pw-link` cannot answer.

`woys chain teardown` and `woys chain disable` exit with status 2 when a module is
still loaded afterwards or a `systemctl` step failed.
`pactl list short modules | grep woys` shows what is left. `woys pw teardown` does
the same for the woys-mic modules.

## Selecting the cleaned mic in apps

In the input-device picker of Discord, Telegram or CS2, choose **`woys-clean`**. If
it is missing, restart the app: some apps read the device list only once.

The raw output is still there while the chain is on: the node `woys-mic`, shown as
**`_internal-raw-bypass`**. Pick it if the cleaned voice sounds too suppressed, or
run `woys chain teardown` to get the plain `woys-no-cleanup` source back.

The other `_internal-...` sources are parts of the chain. Do not pick them.
PipeWire has no way to hide them from these apps, so the prefix marks them.

## How it is built

```
USB mic → woys engine → WoysSink → loopback → woys-mic
                                        ↓
                                   module-loopback (30 ms, mono)
                                        ↓
                       woys-mic-rnnoise-bridge (module-ladspa-sink, RNNoise)
                                        ↓ sink_master
                       woys-mic-clean (module-null-sink, Audio/Sink, mono)
                                        ↓ monitor port
                       woys-clean (module-remap-source, for apps)
```

- The whole chain is mono, because the `noise_suppressor_mono` plugin processes
  one channel. A stereo LADSPA sink would start two filters, and their stereo
  stream would not connect to the mono `sink_master`.
- `woys-mic-clean` must have `media.class=Audio/Sink`. WirePlumber refuses
  `Audio/Source/Virtual` as a playback target. The filter output would then go to
  the default output, which is the speakers.
- `woys-clean` exists only for its name. The monitor of a sink is always shown as
  "Monitor of ...".

## Why it helps

RNNoise looks at frames of 10 ms and lowers the parts that do not look like speech.
Some clicks at chunk borders look like noise to it, so it lowers them too. It was
not trained for clicks, so it does not catch all of them.

## Why it is off by default

- It adds 40 ms to a delay of ~640 ms.
- The gain is real but modest.
- It needs a package that is not part of woys.

## Troubleshooting

**"woys-mic source not present"**: run `woys pw setup` first.

**"librnnoise_ladspa.so not found"**: install `noise-suppression-for-voice`. The
file should be at `/usr/lib/ladspa/librnnoise_ladspa.so`.

**Apps don't see `woys-clean`**: check `pactl list short sources`. If it is there,
restart the app.

**`woys chain status` reports an ALSA leak**: run `woys chain teardown`, then
`woys chain setup`. If it stays, open an issue with the output of `pw-link -l` and
`pactl list short modules`.

**The voice sounds robotic**: the plugin suppresses hard. A breathy voice or music
can suffer. Use `woys-mic` instead.

Copyright (c) 2026 alirexha. MIT License, see LICENSE.
