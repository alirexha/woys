"""`EngineStats`: the counters, rolling windows and error history the engine
shares with the TUI, `woys diag` and `woys engine`.

Split out of `audio.engine` (which re-exports it). Every read-modify-write
of a shared field goes through `_internal_lock`, aliased as the engine's
`_stats_lock`; see the module docstring of `audio.engine` for the threads
involved.
"""

from __future__ import annotations

import threading
from collections import deque
from dataclasses import dataclass, field
from typing import Any


@dataclass
class EngineStats:
    running: bool = False
    # Set True iff `_run_loop` exited via an
    # *unhandled exception* (not a clean `stop()`). `running` alone cannot
    # distinguish "the worker crashed" from "someone called stop()", and
    # exit-code correctness for the headless / WM-scripting path depends on
    # that distinction.
    crashed: bool = False
    chunks_processed: int = 0
    last_input_rms: float = 0.0
    last_inference_ms: float = 0.0
    avg_inference_ms: float = 0.0
    last_total_ms: float = 0.0
    avg_total_ms: float = 0.0
    # Outlier visibility. avg_*_ms hides single slow chunks that
    # arrive after the audio sink has already underrun. max_* tracks the
    # worst chunk since session start; late_chunks counts chunks where total
    # processing exceeded the chunk budget (chunk_seconds * 1000).
    max_inference_ms: float = 0.0
    max_total_ms: float = 0.0
    late_chunks: int = 0
    # Per-stage timing for the most recent chunk so the slow_chunk_log breakdown points at
    # which ONNX session was responsible.
    last_cv_ms: float = 0.0
    last_rmvpe_ms: float = 0.0
    last_rvc_ms: float = 0.0
    # Last N chunks where total_ms exceeded the chunk budget. Each entry is a
    # dict {chunk_idx, total_ms, inf_ms, cv_ms, rmvpe_ms, rvc_ms, input_rms}.
    # Surface via the SLOW socket command -> /tmp/woys-slow-chunks.txt.
    slow_chunk_log: list[dict[str, float]] = field(default_factory=list)
    # Chunks whose inference time was > 2x the running p50 of recent inference, regardless
    # of whether total_ms passed chunk_seconds*1000. `slow_chunk_log` misses these:
    # inference can have a long tail (measured p50=40 ms / p99=96 ms) without any chunk
    # going over budget. The list lets us correlate inf_ms with input shape, history size,
    # RMS, and the per-session-stage breakdown. Capped at 50 entries.
    tail_chunk_log: list[dict[str, float]] = field(default_factory=list)
    last_error: str | None = None
    # Timestamp of the most recent `last_error` write (monotonic seconds). The TUI uses this
    # to render an age ("error: ... (3 s ago)"), so an old error can be told from a fresh
    # one. Set under `_stats_lock` by `record_error()`; cleared together with `last_error`
    # by the chunk-success path one `chunk_seconds` after the most recent failure (so a real
    # cascade still surfaces, but a one-off transient self-clears once the engine is healthy
    # again).
    last_error_ts: float | None = None
    # Cold-start progress. start() returns right after spawning the worker; the worker does
    # the slow preamble and updates this field through these states: "" / "starting" /
    # "checking default sink" / "applying GPU clock lock" / "loading sessions" / "spawning
    # inference subprocess" / "warming pipeline" / "eager warming voice library" / "ready" /
    # "crashed: <ExceptionName>". The TUI polls it via `_refresh_stats` and shows a live
    # stage instead of freezing.
    warmup_stage: str = ""
    # Count of chunks the engine had to drop on its way to the monitor stream because the
    # bounded `_monitor_queue` was full. Each drop means the monitor sink (host default
    # audio device) was slower than the chunk cadence: the self-monitor briefly glitches but
    # the engine's main thread is NOT blocked.
    monitor_drops: int = 0
    # Bounded timestamped error history. `last_error` is a single string written from many
    # places in 6 threads, so in a cascade (`subprocess died -> sessions reloading -> pacat
    # respawn failed`) it only shows the LAST symptom.
    # Tuple shape: `(monotonic_ts, thread_name, message)`. `maxlen=20`
    # is bounded so memory does not grow without limit on a degraded
    # session. Reads are unlocked (snapshot semantics are OK; the
    # consumer is `woys diag` / TUI status, not a control-flow path).
    # Writes go through `RealtimeEngine.record_error()`, which appends
    # under `_stats_lock` AND mirrors to `last_error` for back-compat.
    error_history: deque[tuple[float, str, str]] = field(default_factory=lambda: deque(maxlen=20))

    # Health counters, surfaced in the TUI + `diag`.
    # xruns: parsed from pacat -v stderr. Closest thing to a true PulseAudio-side underrun
    # count without reaching into pw-dump.
    # queue_full_events: writer queue was full when the engine tried to enqueue → engine has
    # out-paced the writer/sink, treat as a self-detected underrun.
    # player_restarts: watchdog respawned the playback backend (pacat / pw-cat / native-pw
    # helper) because it died mid-session. `pacat_restarts` below is an alias.
    # writer_jitter_ms: std dev (ms) of recent inter-chunk write intervals. Exceeding ~5 %
    # of chunk_seconds*1000 is the underrun precursor we care about.
    xruns: int = 0
    queue_full_events: int = 0
    player_restarts: int = 0
    writer_jitter_ms: float = 0.0
    # The native-pw helper prints "underruns=N\n" on stderr roughly once per second; the
    # engine's stderr-reader parses those lines into this counter. Stays 0 in pw-cat / pacat
    # modes (those backends don't emit `underruns=` lines, and pw-cat gives no underrun
    # signal at all).
    player_underruns: int = 0
    # Count of chunks the engine had to drop because inference raised (GPU OOM, numerical,
    # transient ORT error). A single bad chunk must not crash the engine: we drop the chunk,
    # leave a brief silence (SOLA tail covers most of it), and keep going. First few hits
    # log to `last_error`; subsequent ones increment silently to avoid spamming the TUI.
    dropped_chunks: int = 0
    # Counters for the places that emit zeros or lose samples without any other sign.
    # Together with `dropped_chunks` and `queue_full_events` they cover every known path to
    # silence. Surfaced in `woys diag` output and the TUI STATUS reply.
    #
    #   input_overflows    - sd.InputStream.read() reported `overflowed=True` (mic-side ring
    #   underflow).
    #   gated_chunks       - input gate fired and emitted a chunk of zeros; bypasses SOLA +
    #   resamplers + inference.
    #   nan_chunks         - RVC vocoder output had NaN/inf and was sanitized to zero.
    #   sola_fallback_count - SOLA's alignment search peak correlation fell below
    #   `corr_threshold`; the algorithm used `offset = 0` (centered, no shift). SOLA emits
    #   `chunk_n` samples per call regardless, so this only says how often the search gives
    #   up; it doesn't cause cuts.
    #   sola_search_clipped - the alignment search's peak landed at the FAR edge of the [0,
    #   search] window with corr above threshold. Distinct from `sola_fallback_count`: the
    #   offset was trusted, but the true alignment may lie beyond the one-sided window. A
    #   non-zero rate on real audio is evidence against the "RVC output is only ever late"
    #   assumption behind the one-sided search (`sola._best_offset` docstring).
    #
    # There is no counter for padding: SOLA emits constant-size chunks, so nothing is
    # padded.
    input_overflows: int = 0
    gated_chunks: int = 0
    nan_chunks: int = 0
    sola_fallback_count: int = 0
    sola_search_clipped: int = 0

    # Per-stage producer-side timing, to explain `writer_jitter_ms`. These two stages plus
    # the inference timing sum to per-iteration wall time:
    #
    #   mic_read_ms       blocking read of chunk_mic samples (PortAudio
    #                     / ALSA - should hover near chunk_seconds *
    #                     1000 in steady state; variance reflects
    #                     ALSA period scheduling + USB iso jitter)
    #   inference_ms      RVC inference (existing, percentiles new)
    #   enqueue_lag_ms    output resample + _to_sink_bytes + put_nowait
    #                     (should be sub-ms in steady state; spikes
    #                     mean GC pause / GIL contention / queue full)
    #
    # `woys diag` surfaces p50/p95/p99 of each so cadence variance can be attributed to a
    # specific stage.
    last_mic_read_ms: float = 0.0
    last_enqueue_lag_ms: float = 0.0

    # 128-deep rolling window for all stat surfaces so p95/p99 readings have enough samples
    # to be stable.
    _recent_inference: deque[float] = field(default_factory=lambda: deque(maxlen=128))
    _recent_total: deque[float] = field(default_factory=lambda: deque(maxlen=128))
    # Inter-write intervals in ms (writer thread fills this).
    _writer_intervals_ms: deque[float] = field(default_factory=lambda: deque(maxlen=128))
    # 128 chunks is ~19 s at chunk_seconds=0.15.
    _recent_mic_read_ms: deque[float] = field(default_factory=lambda: deque(maxlen=128))
    _recent_enqueue_lag_ms: deque[float] = field(default_factory=lambda: deque(maxlen=128))

    # Per-stage rolling windows for cv / rmvpe / rvc inference. `inf_ms` mixes the
    # contribution of each stage; these identify which stage owns the p99 tail. Populated by
    # `_infer` in both in-process and IPC-subprocess paths.
    _recent_cv_ms: deque[float] = field(default_factory=lambda: deque(maxlen=128))
    _recent_rmvpe_ms: deque[float] = field(default_factory=lambda: deque(maxlen=128))
    _recent_rvc_ms: deque[float] = field(default_factory=lambda: deque(maxlen=128))
    # RVC stage further split into pre / run / post so the rvc tail can be attributed to GPU
    # work or to Python pre-/post-processing (np.repeat, to_pitch_coarse, astype,
    # isnan/isinf scan). Populated only by the in-process path; the IPC child reports an
    # aggregate `rvc_ms` over the wire.
    _recent_rvc_pre_ms: deque[float] = field(default_factory=lambda: deque(maxlen=128))
    _recent_rvc_run_ms: deque[float] = field(default_factory=lambda: deque(maxlen=128))
    _recent_rvc_post_ms: deque[float] = field(default_factory=lambda: deque(maxlen=128))
    # Set of `audio16k.shape[-1]` values seen at inference entry. The pre-warm targets
    # soxr's polyphase alternation pattern (4 shapes seen on a 48 kHz USB condenser mic:
    # 1957/1958/2446/2447). If runtime introduces shapes outside the pre-warm set, cuDNN
    # re-tunes on the cold shape (~80 ms one-off cost vs ~25 ms cached). Healthy: set size ≤
    # 4 AND ⊆ warmup_shapes after the first 30 s of runtime.
    unique_audio16_lens: set[int] = field(default_factory=set)
    # Snapshot of the warmup-time shape set, taken once at the end of
    # `_warmup_realtime_pipeline`. Compared against `unique_audio16_lens` in `woys diag` to
    # spot shapes the warmup missed.
    warmup_audio16_lens: set[int] = field(default_factory=set)

    # Inference subprocess telemetry. None / 0 when running
    # in-process (legacy path).
    child_pid: int | None = None
    child_restarts: int = 0
    last_ipc_roundtrip_ms: float = 0.0
    _recent_ipc_roundtrip_ms: deque[float] = field(default_factory=lambda: deque(maxlen=128))

    # Per-session TRT EP status. After `_ensure_sessions`
    # runs, this maps each loaded model's filename to True (TRT
    # active) or False (CUDA EP fallback because TRT init failed).
    # `trt_init_errors` records the failure reason per model so
    # `woys diag` can print it. Empty when `cfg.use_tensorrt=False`.
    trt_active_for: dict[str, bool] = field(default_factory=dict)
    trt_init_errors: dict[str, str] = field(default_factory=dict)

    # True if any model session bound
    # CPU-only. Only reachable through the test-only cfg.allow_cpu_fallback --
    # otherwise `_make_session` raises CpuFallbackError instead.
    # Printed by `woys diag`.
    cpu_fallback_active: bool = False

    # Thread priority + affinity warnings. Each entry describes one failure (engine main,
    # writer, child), so all of them are visible, not just the last. A bounded deque,
    # because a long session with repeating keepalive / monitor / debug-log failures would
    # grow a list without limit.
    priority_warnings: deque[str] = field(default_factory=lambda: deque(maxlen=20))

    # GPU keep-alive thread observability. Stays at zero when `gpu_keepalive_enabled=False`
    # (default).
    keepalive_calls: int = 0
    last_keepalive_ms: float = 0.0
    keepalive_avg_ms: float = 0.0
    _recent_keepalive_ms: deque[float] = field(default_factory=lambda: deque(maxlen=128))

    # Torch keepalive (separate CUDA stream). Distinct from the ORT keepalive counter so the
    # active backend is unambiguous. Reads "torch_*" in `woys diag`.
    torch_keepalive_calls: int = 0
    torch_keepalive_last_ms: float = 0.0
    torch_keepalive_avg_ms: float = 0.0
    _recent_torch_keepalive_ms: deque[float] = field(default_factory=lambda: deque(maxlen=128))

    # GPU clock-lock state. Set by `_apply_gpu_clock_lock()` on
    # engine start when `cfg.gpu_clock_lock_enabled=True` (or
    # `gpu_anti_jitter_mode in {"clock_lock","both"}`); cleared by
    # `_revert_gpu_clock_lock()`. The lock is reverted on engine.stop()
    # AND on SIGTERM/SIGINT (see RealtimeEngine.__init__ - _signal_handler).
    gpu_clock_lock_active: bool = False
    gpu_clock_lock_floor_mhz: int = 0
    gpu_clock_lock_ceiling_mhz: int = 0
    # Latest nvidia-smi -lgc / -rgc result message; surfaced in
    # `woys diag` so apply / revert failures are visible.
    gpu_clock_lock_last_message: str = ""
    # True iff the most recent
    # `nvidia-smi -rgc` failed (sudo revoked, driver flicker). The next
    # engine.start() inspects this flag and attempts a fresh -rgc before
    # applying a new lock; otherwise the GPU stays locked across
    # sessions with only `last_error` (easily clobbered) as evidence.
    gpu_clock_lock_revert_failed: bool = False

    # The rolling-window deques above (~11 of them) are appended from one thread (engine
    # worker, writer, GPU keepalive thread) and read from ANOTHER thread (TUI poll / `woys
    # diag`) via the `inference_samples()` / `writer_interval_samples_ms()` accessors below.
    # `np.array(deque)` and `list(deque)` iterate, and a concurrent append raises
    # `RuntimeError: deque mutated during iteration`, which silently kills the thread that
    # hits it. If that is the writer thread, the audio stops.
    #
    # Both sides take this lock. Append sites in `engine.py` wrap with
    # `with self._stats_lock:`; iteration sites in the methods below
    # wrap with `with self._internal_lock:`. The engine's
    # `_stats_lock` (set in `RealtimeEngine.__init__`) IS this lock
    # (`engine._stats_lock = stats._internal_lock`), so callers on
    # either side reach the same primitive.
    _internal_lock: Any = field(default_factory=threading.RLock, repr=False, compare=False)

    # Track the helper's last-known exit cause(s) so the
    # watchdog's "respawned" message doesn't clobber the original
    # death reason from `_stderr_reader_loop`. List-of-strings, capped
    # at 10 entries; surfaced in `woys diag` output. Each entry is
    # one of:
    #   "native-pw: error: <reason>"  - from the helper's own stderr
    #   "<backend> exited code=<N> at chunks=<idx>"  - from watchdog
    #     when no stderr-side cause was captured before the exit
    helper_exit_reasons: list[str] = field(default_factory=list)

    # Permanent alias: the TUI status panel and any external scripts that read
    # `pacat_restarts` keep working.
    @property
    def pacat_restarts(self) -> int:
        return self.player_restarts

    @pacat_restarts.setter
    def pacat_restarts(self, value: int) -> None:
        self.player_restarts = value

    # Public read-accessors for the rolling stat windows, so cli.py doesn't depend on the
    # leading-underscore deques.
    def inference_samples(self) -> list[float]:
        """Snapshot of the recent-inference rolling window in ms.

        copy under
        `_internal_lock` so a concurrent appender doesn't raise
        `RuntimeError: deque mutated during iteration`. Same for the
        ~11 sibling snapshot accessors below.
        """
        with self._internal_lock:
            return list(self._recent_inference)

    def total_samples(self) -> list[float]:
        """Snapshot of the recent-total rolling window in ms."""
        with self._internal_lock:
            return list(self._recent_total)

    def mic_read_samples_ms(self) -> list[float]:
        with self._internal_lock:
            return list(self._recent_mic_read_ms)

    def enqueue_lag_samples_ms(self) -> list[float]:
        with self._internal_lock:
            return list(self._recent_enqueue_lag_ms)

    # Per-stage inference rolling-window accessors.
    def cv_samples_ms(self) -> list[float]:
        """Snapshot of the rolling per-chunk contentvec inference times in ms."""
        with self._internal_lock:
            return list(self._recent_cv_ms)

    def rmvpe_samples_ms(self) -> list[float]:
        """Snapshot of the rolling per-chunk RMVPE pitch-extraction times in ms."""
        with self._internal_lock:
            return list(self._recent_rmvpe_ms)

    def rvc_samples_ms(self) -> list[float]:
        """Snapshot of the rolling per-chunk RVC vocoder inference times in ms."""
        with self._internal_lock:
            return list(self._recent_rvc_ms)

    def writer_interval_samples_ms(self) -> list[float]:
        """Snapshot of the writer-thread inter-flush intervals in ms. The std-dev is
        `writer_jitter_ms`; p99 is the metric that matters for audible cuts."""
        with self._internal_lock:
            return list(self._writer_intervals_ms)

    def rvc_pre_samples_ms(self) -> list[float]:
        """Time spent in numpy pre-processing between RMVPE done and
        `self._rvc.run` invocation: feats_2x = np.repeat, to_pitch_coarse,
        slice/reshape/astype on coarse + aligned pitch tensors."""
        with self._internal_lock:
            return list(self._recent_rvc_pre_ms)

    def rvc_run_samples_ms(self) -> list[float]:
        """Time spent inside `self._rvc.run` itself (the GPU op).
        Compare against rvc_pre and rvc_post to split the rvc tail
        between GPU and Python overhead."""
        with self._internal_lock:
            return list(self._recent_rvc_run_ms)

    def rvc_post_samples_ms(self) -> list[float]:
        """Time spent in numpy post-processing between rvc.run return
        and the result returned to caller: np.array(out).astype.squeeze,
        isnan/isinf scan, optional nan_to_num replacement."""
        with self._internal_lock:
            return list(self._recent_rvc_post_ms)


# EngineStats fields that describe more than one run, so start() keeps them
# when it resets the per-session counters: the error ring, and the GPU
# clock-lock state (`_apply_gpu_clock_lock` recovers a lock whose revert
# failed on the previous stop).
_STATS_KEPT_ACROSS_RUNS = frozenset(
    {
        "error_history",
        "gpu_clock_lock_active",
        "gpu_clock_lock_floor_mhz",
        "gpu_clock_lock_ceiling_mhz",
        "gpu_clock_lock_last_message",
        "gpu_clock_lock_revert_failed",
        "_internal_lock",
    }
)
