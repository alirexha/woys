# GPU clock lock and keepalive

On laptops, NVIDIA's dynamic boost lowers the GPU clock while the engine waits
~98 ms for the next chunk of audio. The next inference then starts slowly, and
that can cause audible cuts. Two optional features counter this:

| feature      | what it does                                    | needs sudo? |
|--------------|-------------------------------------------------|-------------|
| clock_lock   | `nvidia-smi -lgc <floor>,<ceiling>`             | yes         |
| keepalive    | a tiny GPU operation every 25 ms                | no          |
| both         | clock_lock + keepalive                          | yes         |

Both are off by default. Turn them on with `gpu_anti_jitter_mode` in
`~/.config/woys/config.toml`.

On the test laptop (RTX 2070 Mobile, NVIDIA driver 595, ORT-CUDA 1.22) **only
`both` makes a real difference**. One of them alone stays within the noise.

## Quick start

Add to `~/.config/woys/config.toml`:

```toml
gpu_anti_jitter_mode = "both"   # off | keepalive | clock_lock | both
```

For "both" or "clock_lock" you also need a passwordless sudoers entry
(see "Sudoers setup" below).

## Hardware safety statement

Both features use **stock GPU specs only**. The implementation explicitly
refuses any setting that:

- Locks the ceiling above `clocks.max.graphics` (the GPU's NVIDIA-validated
  boost ceiling)
- Locks the floor below 600 MHz
- Touches power limits (`-pl`), memory clocks (`-ac`), or applies
  undervolting

The lock is reverted automatically on:

- `engine.stop()` (normal shutdown, TUI quit, `woys` Ctrl-C from an
  interactive shell)
- `SIGTERM` to the woys process (e.g., `kill <pid>`)
- `SIGINT` (e.g., Ctrl-C in `woys engine`)

Stopping `woys-mic.service` does **not** release the lock: that unit
only sets up and tears down the virtual mic and never signals the
engine process.

The lock is **not** reverted on `SIGKILL` (`kill -9`) — the kernel
delivers SIGKILL out-of-band and Python can't intercept. If the GPU stays at a
locked clock with no woys process running, run `sudo nvidia-smi -rgc` to release
it.

The torch keepalive issues a 1024-element float32 `tensor.add(1.0)`
(~50 µs of GPU work) every 25 ms on a CUDA stream separate from
ORT's session stream. Total continuous GPU duty cycle ~0.2 %. No
state outside the engine process; the CUDA stream is destroyed when
the engine thread exits.

Neither feature touches firmware, BIOS, the NVIDIA driver, or any
persistent system state. Both can be reverted by:

- Setting `gpu_anti_jitter_mode = "off"` in config.toml (engine restart)
- Or removing `/etc/sudoers.d/woys-gpu-clock` to disable the
  passwordless sudo (then the engine refuses to start with
  clock_lock and surfaces a clear error)
- Or rebooting (the lock auto-clears on driver reload)

## Sudoers setup (clock_lock + both modes)

The clock_lock feature calls `sudo -n nvidia-smi -lgc/-rgc`. For
the engine to invoke this without prompting on every start, add a
passwordless entry for those two specific subcommands.

This needs sudo 1.9.10 or newer (check with `sudo -V`), which added
regular expressions to sudoers command arguments. Create
`/etc/sudoers.d/woys-gpu-clock` with the following contents (replace
`<your-username>` with your username):

```
# woys — passwordless nvidia-smi for the GPU clock lock. Needs sudo >= 1.9.10.
<your-username> ALL=(root) NOPASSWD: /usr/bin/nvidia-smi ^-lgc [0-9]{1,5},[0-9]{1,5}$
<your-username> ALL=(root) NOPASSWD: /usr/bin/nvidia-smi -rgc
```

Set permissions to 0440 and verify with visudo:

```
sudo chmod 0440 /etc/sudoers.d/woys-gpu-clock
sudo visudo -c -f /etc/sudoers.d/woys-gpu-clock
```

The sudoers rules themselves are what limit the arguments: the first
allows exactly `-lgc <number>,<number>` and nothing else, and the second
allows exactly `-rgc` with no further arguments. The engine's own range
check does not protect this entry, because any program running as your
user can call `sudo -n nvidia-smi` directly without going through woys.

Do **not** use a `-lgc *` wildcard rule. In sudoers `*` also matches
spaces, so it lets anything running as your user pass extra options
(`-lgc 1,1 -f <file>`, `-r`, `-pl ...`) to nvidia-smi as root without a
password. On sudo older than 1.9.10 there is no single-line rule that is
safe; use `gpu_anti_jitter_mode = "off"` or `"keepalive"` there, since
both clock-lock modes need the passwordless entry.

## Troubleshooting

**"nvidia-smi -lgc <floor>,<ceiling> failed: sudo: a password is required"**
  
  The sudoers.d entry isn't installed or the user in it doesn't
  match `whoami`. Re-run the install above and confirm with
  `sudo -n nvidia-smi -lgc 1845,2100`.

**"resolved clock-lock range (floor=X, ceiling=Y) is out of sanity bounds"**

  Auto-detection of `clocks.max.graphics` returned a value the engine
  refuses (out of [600, 4000] MHz range). Set
  `gpu_clock_lock_floor_mhz` and `gpu_clock_lock_ceiling_mhz`
  explicitly in config.toml.

**"gpu_clock_lock_active=False after engine start"**

  The lock applied successfully but reverted (either at engine.stop()
  or via SIGTERM/SIGINT). Check `EngineStats.last_error` and the
  engine log for the revert reason.

**Lock applied but `clocks.gr` still varies**

  On laptop GPUs with constrained TGP (e.g., RTX 2070 Mobile in a
  thermally-loaded chassis), `nvidia-smi -lgc <floor>,<ceiling>` is
  treated as a HINT by the GPU's internal boost mechanism. The lock
  ENABLES the GPU to run at the floor when sustained load demands
  it, but doesn't force the floor when the workload is bursty (the
  engine's mic_read window is too long for a hard floor). Combining
  clock_lock with the torch keepalive (`gpu_anti_jitter_mode = "both"`)
  provides the constant workload demand needed to actually keep the
  clock at the floor.

## Measured impact (RTX 2070 Mobile, 5 minutes of synthetic input, 0.15 s chunks)

| metric                | off    | keepalive | clock_lock | both   |
|-----------------------|-------:|----------:|-----------:|-------:|
| writer_jitter p99 (ms)|   99.7 |      89.3 |      109.4 |   59.4 |
| inference avg (ms)    |   84.0 |      75.5 |       76.1 |   47.9 |
| inference p99 (ms)    |  154.9 |     152.5 |      152.6 |   97.3 |
| rvc.run p99 (ms)      |  122.8 |     119.7 |      121.1 |   80.4 |
| underrun rate (/s)    |   6.77 |      7.55 |       6.56 |   6.85 |
| GPU clocks p50 (MHz)  |   1710 |      1680 |       1680 |   1845 |

`both` lowers the writer jitter p99 by ~40 % and is the only mode that holds the
GPU at the lock floor (1845 MHz). The underrun rate did not change in this
synthetic test. In a real call it dropped from 7.3 to 0.2 per second.

## Why only "both" works

The lock alone tells the GPU that it may run at 1845 MHz. With ~50 ms of work and
then ~100 ms of waiting, the GPU is not busy enough to stay there.

The keepalive alone uses ~0.2 % of the GPU. That is activity, but not enough to
raise the clock.

Together, the lock allows the clock and the keepalive keeps the GPU awake. The
keepalive uses its own CUDA stream, so it does not get in the way of inference.

## How to disable

Set `gpu_anti_jitter_mode = "off"` in `~/.config/woys/config.toml`
and restart the engine. The lock auto-reverts on engine stop and
the torch keepalive thread exits.

To completely remove the sudoers entry:

```
sudo rm /etc/sudoers.d/woys-gpu-clock
```

Copyright (c) 2026 alirexha. MIT License, see LICENSE.
