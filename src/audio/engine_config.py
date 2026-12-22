"""Engine configuration: `EngineConfig`, the model defaults and the list of
user-visible fields.

Kept free of numpy / onnxruntime so the config layer (`tui.config`,
`woys.profiles`, `woys models`) can import it without loading the engine and
its CUDA libraries. `audio.engine` re-exports every name here.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

MODELS_DIR = Path.home() / ".local" / "share" / "woys" / "models"

# The sample voice that scripts/download_weights.py installs (decision 0014).
SAMPLE_VOICE = "vctk_p226_v2_40k.onnx"
# The sample voice of woys 0.16.2 and earlier. No longer downloaded.
OLD_SAMPLE_VOICE = "amitaro_v2_16k.onnx"


def default_rvc_model(models_dir: Path = MODELS_DIR) -> Path:
    """The voice to use when config.toml names none.

    A checkout that was updated without running install.sh again has only the
    old sample voice on disk. It keeps that voice instead of failing on a
    file that was never downloaded.
    """
    new, old = models_dir / SAMPLE_VOICE, models_dir / OLD_SAMPLE_VOICE
    return old if old.exists() and not new.exists() else new


DEFAULT_RVC_MODEL = default_rvc_model()
DEFAULT_RMVPE = MODELS_DIR / "rmvpe_wrapped.onnx"
DEFAULT_CONTENTVEC = MODELS_DIR / "contentvec-f.onnx"


# Single source of truth for "this EngineConfig
# field is user-visible". AppConfig's forwarded set, profiles._PROFILE_FIELDS,
# vcprofile.py snapshot keys, and the migration code's allowlist all derive
# from this. New EngineConfig field added without listing it here will fail
# tests/test_engine_config_drift.py - that's the design.
#
# Excluded categories:
#   - System-only knobs that need an engine restart anyway (session_pool_size,
#     cpu_affinity_core, realtime_priority, eager_warmup, pacat_writer_queue_size,
#     prime_silence_seconds, pacat_watchdog_interval_s, threshold).
#   - Path-typed model defaults (rvc_model, rmvpe_model, contentvec_model) -
#     handled with bespoke str↔Path conversion at the AppConfig boundary.
#   - Subprocess / TRT toggles (inference_subprocess, use_tensorrt) -
#     experimental, intentionally kept out of the user-tunable surface.
USER_VISIBLE_ENGINE_FIELDS: tuple[str, ...] = (
    "f0_up_key",
    "sid",
    "chunk_seconds",
    "mic_rate",
    "sink_rate",
    "sink_name",
    "monitor",
    "output_latency_ms",
    "output_process_time_ms",
    "embedder",
    "sola_enabled",
    "sola_crossfade_ms",
    "sola_search_ms",
    "sola_context_ms",
    "input_gain_db",
    "input_gate_dbfs",
    "input_gate_hysteresis_ms",
    "prefer_pw_cat",
    "prefer_native_pw",
    "prefer_native_pw_buffer_ms",
    "gpu_keepalive_enabled",
    "gpu_keepalive_interval_ms",
    "gpu_keepalive_input_len",
    "gpu_anti_jitter_mode",
    "gpu_clock_lock_enabled",
    "gpu_clock_lock_floor_mhz",
    "gpu_clock_lock_ceiling_mhz",
    "gpu_clock_lock_floor_offset_mhz",
    "gpu_keepalive_torch_stream",
    "gpu_keepalive_torch_interval_ms",
)


@dataclass
class EngineConfig:
    rvc_model: Path = DEFAULT_RVC_MODEL
    rmvpe_model: Path = DEFAULT_RMVPE
    contentvec_model: Path = DEFAULT_CONTENTVEC

    # Audio I/O
    mic_rate: int = 48_000
    sink_rate: int = 48_000
    # Measured on an RTX 2070 Mobile (ORT-CUDA, cuDNN HEURISTIC, full real-time engine):
    #
    #   chunk   late_chunks/total   inference avg   p99
    #   0.10    13-42 / 100         77-98 ms       103-148 ms
    #   0.15    0 / 80              76-80 ms       104-129 ms
    #   0.20    0 / 60              92-96 ms       115-122 ms
    #   0.25    0 / 50              83 ms          124 ms
    #
    # At chunk=0.10 the per-chunk budget is 100 ms but real engine inference is 77-98 ms:
    # about 50 ms more than the standalone benchmark, because the engine sub-thread shares
    # the GIL and the scheduler with other threads. 13-42 % of chunks miss the budget at
    # 0.10, even on the smallest voice. At chunk=0.15 the budget is 150 ms and no chunk
    # misses it, on light and heavy voices alike. 0.15 is the practical floor on this
    # hardware.
    #
    # The default is 0.25 because it sounds better. With sola_context_ms=200 it brings the
    # spectral autocorrelation at the chunk period to exactly 0.000, so the rhythmic "train
    # wagon on rails" artifact disappears. The cost is +100 ms of total latency (~540 ms ->
    # ~640 ms), still below the ~700 ms at which conversation gets awkward.
    #
    # The choice rests on one listening comparison of WAV files on a desktop. It has not
    # been validated over Discord or game voice chat, where mic capture, transcoding, voice
    # activation and the other side's output buffer add their own latency. Treat 0.25 as a
    # sensible default, not a settled fact for every use.
    chunk_seconds: float = 0.25
    channels: int = 1

    # SOLA crossfade. Disable at your peril: without it, audible clicks at every chunk
    # boundary when chunk_seconds is short.
    sola_enabled: bool = True
    # 50 ms goes with chunk_seconds=0.25. For low-latency settings with a smaller chunk, 30
    # ms measured best.
    sola_crossfade_ms: float = 50.0  # overlap window between consecutive chunks
    # The search window has to cover at least one full pitch period of a typical voice (at a
    # 40 kHz model rate, 240 samples = 6 ms for f0 >= 167 Hz). With a sub-period search,
    # sustained vowels produce phase mismatches SOLA can't reach, which are heard as
    # dropouts. At chunk_seconds=0.25 a 16 ms range also catches aligned harmonic peaks
    # outside a 4 ms window, and the autocorrelation at the chunk period drops to 0.000. For
    # low-latency settings with a smaller chunk, 4 ms measured best.
    sola_search_ms: float = 16.0  # how far to shift looking for in-phase alignment
    # History fed to the model alongside each new chunk so the embedder / vocoder
    # convolutions don't see edge artifacts. 200 ms goes with chunk_seconds=0.25: the wider
    # context gives SOLA's correlation search more overlap to work with at the larger chunk
    # size.
    sola_context_ms: float = 200.0
    # Minimum correlation for SOLA to trust an alignment. Below 0.30 the alignment is
    # unreliable (transient, mostly silent, or mid-consonant), and falling back to offset=0
    # introduces less phase artifact than accepting a low-confidence peak.
    sola_corr_threshold: float = 0.30

    # RVC
    f0_up_key: int = 0  # semitones
    sid: int = 0
    # RMVPE voiced-frame confidence threshold. Below this,
    # frames are treated as unvoiced (pitchf=0 → RVC NSF emits noise rather
    # than harmonic content). Smaller values catch more frames as voiced
    # (potential breath-as-pitch confusion); larger miss soft-voiced
    # content. Recommended range [0.1, 0.5]. Upstream's default is 0.3.
    threshold: float = 0.3

    # Embedder selection. Only "onnx" is supported (direct ORT contentvec-f.onnx call). The
    # field stays so that existing config.toml files keep loading; any other value raises
    # early.
    embedder: str = "onnx"

    # Routing
    sink_name: str = "WoysSink"
    input_device: str | int | None = None  # None = default mic
    # When False (default): output goes ONLY to WoysSink → woys-mic.
    # When True: ALSO write a best-effort copy to the host's default output
    # (laptop speakers / headphones) for self-monitoring.
    monitor: bool = False
    # Output latency in ms requested from the playback backend. Lower values (80, 220)
    # produced audible cuts in real voice calls. With this value the wall-clock sum at
    # chunk_seconds=0.15 is chunk 150 + inference 80 + buffer 280 + codec 30 = ~540 ms.
    output_latency_ms: int = 280
    # Process-time hint to pacat: write callbacks granulate to this many
    # ms. 20 ms keeps writes from coalescing into bursts that would
    # alternately starve and overrun the buffer. Ignored by pw-cat, which
    # uses PipeWire's quantum negotiation instead.
    output_process_time_ms: int = 20

    # Off by default: pw-cat leaves zero-filled gaps of ~43 ms when bursty chunk writes on
    # its stdin race PipeWire's per-quantum callback. The migration in `tui/config.py` moves
    # configs with the old default `True` to `False`.
    prefer_pw_cat: bool = False

    # When True, the engine spawns `bin/woys-pw-out` (native PipeWire client) instead of
    # pw-cat / pacat. The helper decouples the engine's bursty chunk writes from PipeWire's
    # per-quantum (1024/48000 = 21.33 ms) RT callback via a lock-free SPSC ring buffer. It
    # never falls back silently: if the helper is missing, `_open_pacat` raises so the
    # install gap is visible.
    #
    # Native-pw and pacat sound the same on the tested machine, where the main source of
    # cuts is engine-side writer jitter (~80 ms), upstream of any output backend. Native-pw
    # is the default because it reports an honest per-quantum underrun count and doesn't
    # respawn mid-session.
    prefer_native_pw: bool = True

    # Minimum ring-buffer slack (in milliseconds) the native helper holds beyond the
    # immediate chunk size. The default is 0, because a larger ring did not help:
    #
    #   * `player_underruns` counts ring-empty events. A bigger buffer lowers the counter,
    #     but the same micro-cuts stay audible: they come from engine writer jitter (~80 ms
    #     std-dev), not from the ring.
    #   * The added latency (191 ms of slack at a setting of 80) was more than Telegram's
    #     echo cancellation could handle, so an echo became audible.
    #
    # The knob stays tunable for setups that want to trade latency for fewer underruns (e.g.
    # where a 21 ms quantum is too tight).
    #
    #   buffer_ms   ring frames        ring ms     slack       use case
    #   ---------   -----------------  ---------   ---------   ----------
    #   0 (def)     8192 (chunk_only)  ~170 ms     ~21 ms      default
    #   80          16384              ~341 ms     ~191 ms     latency-tolerant
    #   200         32768 (cap)        ~683 ms     ~533 ms     near-mute
    #
    # The helper's SPSC ring uses a power-of-2 mask so actual size is
    # `next_pow2(chunk_frames + buffer_ms x sink_rate / 1000)`.
    prefer_native_pw_buffer_ms: int = 0

    # Software input pre-attenuation, in dB. Default 0.0 (passthrough).
    # Hot mics (USB condenser mic at high volume etc.) clip the signal which
    # RVC amplifies as harsh distortion downstream. Setting a small
    # negative value (-3 to -6 dB) trims headroom without quieting much.
    # Applied per chunk before resample → embedder.
    input_gain_db: float = 0.0

    # Cap on simultaneous cached RVC sessions (each ~150 MiB VRAM). VRAM math on an RTX 2070
    # (8 GiB): pool_size=4 is ~600 MiB of voice models, plus foundation models (700-1500 MiB
    # depending on rmvpe fp16 vs fp32), plus cuDNN handle / arena (~500 MiB). Together with
    # a game that wants 3-4 GiB, an 8 GiB GPU is tight. Lower this to 2 if you see CUDA OOM.
    # Go higher only on >12 GiB cards.
    session_pool_size: int = 4
    # If true, on engine.start() we eagerly create + cudnn-warm sessions for
    # every .onnx in the models dir (minus foundations). Adds ~6-12 s to
    # cold start for a 10-voice library, but every subsequent swap is a
    # pointer swap (~10 ms). Recommended for users with persistent engines.
    eager_warmup: bool = False

    # Pacat underrun mitigations. Channels emitted by the engine. The PipeWire null-sink
    # loaded by `woys pw setup` defaults to 2 channels; emitting 2 here avoids an in-graph
    # 1->2 upmix on every chunk.
    output_channels: int = 2
    # Bounded queue between the engine main loop and the pacat writer
    # thread. Size 8 ≈ 2 s of slack at chunk_seconds=0.25; full-queue
    # events are exposed as `queue_full_events` (xrun proxy).
    pacat_writer_queue_size: int = 8
    # Initial silence written to the playback backend before any real engine output. In
    # trials it did not reduce xruns (pacat seems to apply its prebuf threshold to the
    # silence and trip more often), so the default is 0 (off). Kept as a tunable for
    # backends that might benefit.
    prime_silence_seconds: float = 0.0
    # Threshold of the input gate. Each time the gate fires, a full chunk of zeros goes to
    # the writer. It must sit well below room ambient: -55 dBFS is only ~6 dB below typical
    # room noise on a USB condenser mic, and short valleys in speech (between syllables, on
    # plosive onsets, during fricatives) cross it. With -75 dBFS and the hysteresis below,
    # the gate only fires on sustained silence.
    #
    # When mic RMS is below this floor, the engine emits zeros instead of running RVC. This
    # stops the vocoder from hallucinating a ~-24 dBFS "voicing floor" on near-silent input.
    # Set to a very negative number (e.g. -200.0) to disable entirely.
    input_gate_dbfs: float = -75.0
    # Hysteresis on the input gate. The gate must see `input_gate_hysteresis_ms` of
    # continuously-below-threshold input before it fires, so brief dips in voiced speech
    # (typically 30-150 ms between syllables or on consonant onsets) don't trigger it. 0
    # means immediate gating with no smoothing. 200 ms is roughly the upper end of a natural
    # pause between syllables; anything longer is silence.
    input_gate_hysteresis_ms: float = 200.0
    # Watchdog polls the pacat subprocess every N seconds; on death it
    # spawns a replacement and bumps `pacat_restarts`.
    pacat_watchdog_interval_s: float = 0.05
    # If set, pin the engine main thread + writer thread to this CPU core
    # (via os.sched_setaffinity). Reduces L2/L3 cache-miss jitter on the
    # i7-10750H. None = no pinning.
    cpu_affinity_core: int | None = None
    # The engine thread runs SCHED_FIFO at priority 60 by default, so desktop work
    # (compositor, browser: SCHED_OTHER) cannot preempt it mid-inference. That stays below
    # typical PipeWire/ALSA threads (priority 80-88) and well below kernel RT (98-99).
    #
    # `_apply_thread_priority` calls `sched_setscheduler(SCHED_FIFO, 60)` and falls back to
    # nice(-10), then to a logged warning if RT is denied. nice(-10) alone does not prevent
    # preemption by another SCHED_OTHER task.
    #
    # Falls back cleanly: hosts without `RLIMIT_RTPRIO ≥ 60` (and
    # without CAP_SYS_NICE) get the old nice(-10) behavior. The
    # default `True` is safe - worst case is "no improvement" on
    # locked-down systems, never a hang or crash.
    realtime_priority: bool = True

    # Run cv -> rmvpe -> rvc inference in a child process with its own CUDA context. ORT
    # inference in the engine's daemon thread costs ~23 ms in the typical case, because the
    # writer / watchdog / stderr-reader threads contend for the GIL during numpy ops between
    # ONNX sessions. The child process gets an exclusive GIL, RT priority, gc.disable(),
    # cuDNN EXHAUSTIVE and the full pre-warm.
    #
    # IPC: shared memory for hot-path audio arrays (zero-copy via
    # numpy buffer protocol), Pipes for control + small metadata
    # (pickle overhead ~50-200 µs per call, < 1 % of inference time).
    #
    # Off by default: on a quiet GPU, subprocess and in-process inference measure the same
    # within noise. The subprocess only wins when another program (e.g. a game) contests the
    # GPU.
    #
    # With persistent GPU contention (e.g. a game and woys at the same time), set
    # `inference_subprocess=True` in `~/.config/woys/config.toml` to isolate audio I/O from
    # GIL-bound inference.
    inference_subprocess: bool = False

    # When `inference_subprocess=True`, control whether the CHILD process disables Python GC
    # during its inference loop. Set False if long sessions show memory growth from cyclic
    # references.
    inference_subprocess_disable_gc: bool = True

    # Opt-in periodic gc.collect(0) during the run loop.
    # gc.disable is on for the engine's lifetime, which can be hours; for
    # users who hit cyclic-ref memory bloat on long sessions, set this to
    # e.g. 1000 to run a gen-0 collect every N chunks (~150 s at
    # chunk_seconds=0.15). Cost: ~1-3 ms per collect - small enough to
    # be a non-event for the audio thread; large enough to cause an
    # observable jitter spike on tight chunk_seconds=0.10. Default 0
    # = off (current behavior).
    engine_periodic_gc_chunks: int = 0

    # TensorRT execution provider, DISABLED BY DEFAULT.
    #
    # TensorRT does not work well on this hardware/model combination (ORT 1.22 + TRT 10.16 +
    # RVC v2 + RMVPE):
    #
    #   - RMVPE FP16 STFT fails TRT init outright: TRT 10.16's STFT importer requires
    #     Float32 input, and RMVPE is auto-promoted to FP16. The per-session try/except
    #     falls back to CUDA EP, so RMVPE doesn't benefit from TRT at all.
    #
    #   - RVC initializes successfully but produces MATHEMATICALLY
    #     WRONG output. Cosine similarity vs CUDA EP across the 4
    #     soxr shapes: 0.02 / 0.44 / 0.48 / 0.28 (target ≥ 0.95).
    #     The Int64 binding warnings from TRT's parser are the
    #     observable symptom; the underlying issue is some
    #     combination of int64 indexing in the NSF source module
    #     and lack of shape inference annotations on the model.
    #
    #   - The speedup, ignoring correctness, is 1.04-1.87x on cv only. With cos_sim broken
    #     on RVC, it is no real gain.
    #
    # The code stays for experiments (set `use_tensorrt = true` in
    # `~/.config/woys/config.toml`) and for the day ORT or the RVC export handles shape
    # inference and int64 for TRT. The default is CUDA EP only.
    #
    # Per-session TRT init status (success vs CUDA fallback) is
    # surfaced via `EngineStats.trt_active_for` and printed in
    # `woys diag` so the experimenting user sees exactly which
    # sessions take which path.
    use_tensorrt: bool = False

    # When False (default), `_make_session` hard-fails (CpuFallbackError) if a CUDA EP is
    # installed but ONNX Runtime bound a model session CPU-only. Realtime RVC on CPU runs
    # ~10-50x over the chunk-period latency budget: it does not work at all, and a silent
    # fallback would look like a working engine. Test-only seam: True lets the CPU test
    # harnesses build real sessions on a GPU-less box. woys is GPU-only, so this must never
    # be plumbed to config.toml, a profile or a CLI flag; EngineStats.cpu_fallback_active
    # (shown by `woys diag`) reports it if it is ever on.
    allow_cpu_fallback: bool = False

    # GPU keep-alive thread to mitigate dynamic-boost variance.
    #
    # On the measured laptop, audible cuts come from the tail of RVC inference (rvc.run
    # p50=33 ms / p99=68 ms), which correlates 1:1 with GPU clock changes: 34 % of
    # nvidia-smi clock samples sit > 100 MHz below the median during the engine's bursty
    # workload. The mic_read window (~98 ms / chunk) is a long enough idle gap for the
    # laptop GPU's dynamic boost to back off, and the next chunk's RVC pays for the
    # recovery.
    #
    # When enabled, a daemon thread issues a tiny ORT op on the
    # contentvec session every `gpu_keepalive_interval_ms` ms.
    # The op is intentionally cheap (~1-3 ms of GPU work) and uses
    # an input shape pre-warmed at engine start so cuDNN doesn't
    # re-tune. The intent is "keep utilization above the deboost
    # threshold," not "do useful inference." Steady-state cost is
    # ~5-15 % continuous GPU duty cycle.
    #
    # Default off. This keepalive op runs on the same CUDA stream as engine inference and
    # can queue against it; the torch version below uses its own stream.
    gpu_keepalive_enabled: bool = False
    gpu_keepalive_interval_ms: int = 25
    # Length (in 16 kHz samples) of the keepalive dummy input. 1600 = 100 ms
    # of audio = ~5 features at 50 Hz framerate; tunable down to 320 = 20 ms
    # if the chosen value over-loads the GPU stream. Pre-warmed at engine
    # start with the same EXHAUSTIVE cuDNN search the realtime shapes get,
    # so steady-state keepalive runs hit the cached path.
    gpu_keepalive_input_len: int = 1600

    # GPU clock lock + torch separate-stream keepalive.
    #
    # The cuts come from NVIDIA's dynamic boost dropping the clock during the engine's
    # mic_read idle window. Two software measures counter that without firmware or hardware
    # risk:
    #
    #   "clock_lock"  - calls `sudo nvidia-smi -lgc <floor>,<ceiling>`
    #                   at engine start and `-rgc` at engine stop. Forces
    #                   the GPU to stay at or above the configured floor
    #                   so no idle-time deboost. SIGTERM/SIGINT-safe.
    #                   Stock specs only; no overclock, no power-limit
    #                   change, no firmware. Sudoers entry needed
    #                   (see docs/22-gpu-clock-lock.md).
    #
    #   "keepalive"   - torch.cuda.Stream() based. A daemon thread issues a tiny
    #   `tensor.add(1.0)` (~50 µs of GPU work) every `gpu_keepalive_interval_ms`. It runs on
    #   a CUDA stream separate from ORT's, so it doesn't queue against engine inference. No
    #   sudo. Replaces the ORT-stream keepalive entirely.
    #
    # The setting is `gpu_anti_jitter_mode`:
    #
    #   "off"        - neither (default)
    #   "keepalive"  - torch keepalive only
    #   "clock_lock" - clock lock only (sudo)
    #   "both"       - clock lock + torch keepalive (sudo, max effect)
    #
    # The two underlying booleans (gpu_clock_lock_enabled,
    # gpu_keepalive_torch_stream) stay configurable for advanced users
    # but the mode field takes precedence when set to anything other
    # than "off".
    gpu_anti_jitter_mode: str = "off"

    # Lock floor in MHz. 0 means auto-detect from
    # `nvidia-smi --query-gpu=clocks.max.graphics` (returns the GPU's
    # absolute boost ceiling, then subtracts the
    # `gpu_clock_lock_floor_offset_mhz` margin to land on a value the GPU
    # actually sustains under load). On RTX 2070 Mobile this resolves
    # to ~1845 MHz floor with default offset 255. 0 sentinel (instead of
    # None) so the field round-trips through TOML cleanly.
    gpu_clock_lock_enabled: bool = False
    gpu_clock_lock_floor_mhz: int = 0
    gpu_clock_lock_ceiling_mhz: int = 0
    # When auto-detecting the floor, subtract this from `clocks.max.graphics`. max-255 lands
    # on the highest clock the GPU sustained by itself in measurements (RTX 2070 Mobile:
    # max=2100 -> floor=1845). Tunable for laptops with different boost behavior.
    gpu_clock_lock_floor_offset_mhz: int = 255

    # Torch separate-stream keepalive. When both this and the ORT-stream version
    # (`gpu_keepalive_enabled`) are on, this one wins; the ORT version is the fallback where
    # torch is missing. Tiny CUDA op (1024-element float32 add) every
    # `gpu_keepalive_torch_interval_ms` on a torch.cuda.Stream() separate from ORT's.
    gpu_keepalive_torch_stream: bool = False
    gpu_keepalive_torch_interval_ms: int = 25
