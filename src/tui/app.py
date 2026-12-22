"""Minimal Textual TUI for woys.

Shows live engine state (running, mic RMS, latency), exposes pitch shift via
keys, persists changes to `~/.config/woys/config.toml`.

Keys
----
  t       toggle engine on/off
  +/-     pitch shift up/down (1 semitone)
  0       reset pitch shift
  p       cycle through saved profiles  (v0.3.0)
  m       toggle the self-monitor output stream  (v0.13.1)
  s       force-save config
  ?       show this key map in a modal overlay
  q       quit
"""

from __future__ import annotations

import asyncio
import logging
import os
import subprocess
import sys
import threading
import time
from dataclasses import replace
from pathlib import Path
from typing import Any, ClassVar

from rich.text import Text
from textual import events
from textual.app import App, ComposeResult
from textual.binding import Binding, BindingType
from textual.containers import Vertical
from textual.markup import escape
from textual.reactive import reactive
from textual.screen import ModalScreen
from textual.widgets import Footer, Header, Label, ProgressBar, Static

from audio import RealtimeEngine
from audio.engine import DEFAULT_RVC_MODEL, _SwapRequest
from audio.pipewire import PipeWireError, VirtualMic
from tui.config import (
    AppConfig,
    app_config_to_engine_config,
    load_config,
    mark_override,
    save_config,
)
from tui.control import ControlServer, JobRegistry
from woys.instance_lock import InstanceLockBusy, acquire_instance_lock
from woys.profiles import (
    apply_profile,
    config_lock,
    cycle_profile,
    list_profiles,
    read_disk_profiles,
)

# `_refresh_stats` ticks at 0.25 s; the
# widget tree isn't realized for the first couple of seconds. Within this
# many ticks a render failure is expected and stays silent; after it, a
# render failure is logged + counted.
_REFRESH_STARTUP_TICKS = 8

# RVC f0 shifts past ±24 st mangle the
# voice (formants and pitch decouple to where the output stops sounding
# like a voice), and config.toml only accepts f0_up_key in -24..24: a
# saved +30 came back as 0 on the next launch, and a huge socket delta
# overflowed the engine's 2 ** (f0_up_key / 12) on every chunk. So pitch
# is clamped to ±24; the first tap past the limit in each direction
# toasts, further taps stay silent so the toast doesn't spam.
_PITCH_WARN_ST = 24

# "no mic signal" hint. `_refresh_stats`
# ticks at 0.25 s and reads `stats.last_input_rms`. If the engine is
# running but RMS stays below `_MIC_SILENCE_RMS` for `_MIC_SILENCE_TICKS`
# consecutive ticks (~6 s), the StatusPanel renders a hint and a single
# toast fires. Pre-fix a dead/muted mic looked indistinguishable from a
# normal quiet moment in the meter alone (the bar simply stayed empty).
_MIC_SILENCE_RMS = 0.001
_MIC_SILENCE_TICKS = 24

# How long a MODEL / PROFILE / `p` job waits for the engine worker to pick
# up a queued model swap before the job reports it as not applied.
_SWAP_WAIT_S = 10.0


def _fmt_age(seconds: float) -> str:
    """Format a duration as a short, human-readable age suffix.

    Used by the StatusPanel error banner so the reader can tell a stale
    "happened 4 minutes ago" failure from a fresh one. Rendered next to
    the error string; the timestamp itself lives on `EngineStats.
    last_error_ts` (F-23-14, commit-075).
    """
    if seconds < 1.0:
        return "now"
    if seconds < 60.0:
        return f"{int(seconds)} s ago"
    if seconds < 3600.0:
        return f"{int(seconds // 60)} m ago"
    return f"{int(seconds // 3600)} h ago"


class HelpScreen(ModalScreen[None]):
    """`?` opens a modal listing every
    keybinding. The footer renders binding *labels* but truncates on a
    narrow terminal and never explains what each action does; the
    module docstring is comprehensive but only readable by opening the
    source. The modal closes on any key. Bound from the main app via
    `action_help`."""

    DEFAULT_CSS = """
    HelpScreen { align: center middle; }
    #help-box {
        width: 60;
        max-width: 90%;
        padding: 1 2;
        border: thick $accent;
        background: $surface;
    }
    """

    HELP_TEXT = (
        "[bold]woys -- key bindings[/]\n\n"
        "  [bold]t[/]         toggle engine on/off\n"
        "  [bold]+[/] / [bold]-[/]     pitch shift up/down (1 st)\n"
        "  [bold]0[/]         reset pitch to 0\n"
        "  [bold]p[/]         cycle through saved profiles\n"
        "  [bold]m[/]         toggle the self-monitor output stream\n"
        "  [bold]s[/]         force-save config to ~/.config/woys/config.toml\n"
        "  [bold]?[/]         show this help\n"
        "  [bold]q[/] / Ctrl-C  quit\n\n"
        "[dim]press any key to close[/]"
    )

    def compose(self) -> ComposeResult:
        yield Static(self.HELP_TEXT, id="help-box")

    def on_key(self, event: events.Key) -> None:
        # Any key closes the modal, and only that: stop the key here so the
        # app's binding for it (t toggles, q quits, ...) doesn't fire too.
        event.stop()
        event.prevent_default()
        self.dismiss(None)


class ShutdownScreen(ModalScreen[None]):
    """a persistent "shutting down…"
    overlay so the quit feedback survives the 2-10 s teardown window.

    Pre-fix `action_quit` fired a `notify("shutting down…")` toast then
    awaited `engine.stop()` via `asyncio.to_thread` (the F-13-03 fix).
    The toast fades after ~3 s -- mid-teardown the user sees the
    pre-quit screen still rendered with a "RUNNING" indicator stuck on
    the last refresh tick, and no signal that the app is intentionally
    not responding. Pressing `q` again in confusion attempts a second
    quit; Ctrl-C looks like the app froze.

    A modal screen suppresses BINDINGS on the parent stack and renders
    a centred box until the app actually exits, so the eyes-only viewer
    sees a single unambiguous "I'm shutting down" state for the full
    duration of the teardown. The screen is dismissed automatically
    when `App.exit()` tears down the screen stack -- no user
    interaction required.
    """

    DEFAULT_CSS = """
    ShutdownScreen { align: center middle; }
    #shutdown-box {
        width: 60;
        max-width: 90%;
        padding: 1 2;
        border: thick $warning;
        background: $surface;
        content-align: center middle;
    }
    """

    TEXT = (
        "[bold yellow]⚠ shutting down…[/]\n\n"
        "stopping engine, draining sockets, saving config.\n"
        "this can take up to ~10 s on a hot RVC session\n"
        "while the GPU clock-lock reverts.\n\n"
        "[dim]please wait[/dim]"
    )

    def compose(self) -> ComposeResult:
        yield Static(self.TEXT, id="shutdown-box")


class StatusPanel(Static):
    """Top status block: model, on/off, pitch, active profile, cold-start hint."""

    DEFAULT_CSS = """
    StatusPanel {
        padding: 1 2;
        border: round $accent;
        height: 10;
    }
    """

    def render_status(
        self,
        *,
        running: bool,
        model: Path,
        pitch: int,
        profile: str | None,
        cold_start: bool,
        swapping: str | None,
        error: str | None,
        error_age_s: float | None = None,
        mic_silent: bool = False,
        warmup_stage: str = "",
    ) -> str:
        # an idle/stopped engine
        # previously rendered "○ status: stopped" with no next-step.
        # First-run users had no on-screen prompt that the engine even
        # COULD be started from this view -- the only way to find out
        # was to dig into the module docstring or hit `?`. The hint
        # below is a one-line nudge that turns "stopped" from a dead-
        # end status into a discoverable affordance.
        idle_hint = ""
        if swapping:
            light = "[bold blue]◴[/]"
            state = f"loading {escape(swapping)}…"
        elif running and cold_start:
            light = "[bold yellow]◐[/]"
            # Surface the engine's real warmup substage ("loading sessions",
            # "warming pipeline", …) instead of a static label, so a multi-
            # second cold start reads as progress rather than a hang.
            stage = warmup_stage.strip()
            state = f"warming up… {stage}" if stage and stage != "ready" else "warming up…"
        elif running:
            light = "[bold green]●[/]"
            state = "RUNNING"
        else:
            light = "[dim]○[/]"
            state = "stopped"
            idle_hint = "\n   [dim]press [bold]t[/bold] to start, [bold]?[/bold] for help[/dim]"
        # Names and error text come from config.toml, file names and
        # exceptions: escape them so a stray `[` can't break the render.
        prof = f"[italic]{escape(profile)}[/]" if profile else "[dim](none)[/]"
        # render the error with an age
        # so the user can tell a stale 4-minute-old transient from a
        # fresh failure. `error_age_s` is None when the engine has not
        # populated `last_error_ts` yet (older pickle, pre-fix readers).
        err = ""
        if error:
            age = f" [dim]({_fmt_age(error_age_s)})[/dim]" if error_age_s is not None else ""
            err = f"\n[bold red]error:[/] {escape(error)}{age}"
        # a persistent on-panel
        # banner for "engine running, mic dead" -- the toast that fires
        # on the threshold crossing fades, but the StatusPanel must
        # still tell the eyes-only viewer why their voice isn't going
        # through. Only shown while running so a stopped engine isn't
        # misread as "mic broken".
        mic_warn = ""
        if mic_silent and running:
            mic_warn = (
                "\n[bold yellow]⚠ no mic signal[/] -- check input device / OS mute / `pactl info`"
            )
        return (
            f"{light}  status:  [bold]{state}[/]\n"
            f"   model:   [italic]{escape(model.name) or '(none)'}[/]\n"
            f"   pitch:   {pitch:+d} st\n"
            f"   profile: {prof}"
            f"{idle_hint}"
            f"{err}"
            f"{mic_warn}"
        )


class LatencyPanel(Static):
    """Mid latency block: avg work per chunk, avg inference, v0.5.2 audio-health row."""

    DEFAULT_CSS = """
    LatencyPanel { padding: 1 2; border: round $accent; height: 8; }
    """

    def render_lat(
        self,
        total_ms: float,
        inf_ms: float,
        chunks: int,
        xruns: int = 0,
        queue_full: int = 0,
        restarts: int = 0,
        jitter_ms: float = 0.0,
        underruns: int = 0,
    ) -> str:
        # v0.5.2: highlight any non-zero xrun count in red - the user
        # listens to the audio in another window, this is their visual
        # check that the session is clean. `xruns` only moves on the pacat
        # backend; the default native-pw helper reports `underruns`.
        xrun_color = "red" if xruns or underruns or queue_full else "green"
        return (
            f"avg per chunk : [bold]{total_ms:6.1f} ms[/]\n"
            f"avg inference : {inf_ms:6.1f} ms\n"
            f"chunks done   : {chunks}\n"
            f"audio health  : "
            f"[{xrun_color}]xruns={xruns} underruns={underruns}[/] "
            f"qfull={queue_full} "
            f"restarts={restarts} "
            f"jitter={jitter_ms:.1f}ms"
        )


class WoysApp(App[int]):
    # v0.13.1 - explicit TITLE so Textual's header doesn't fall back to
    # the class name. The class was named VCClientApp pre-v0.6.0 (when
    # the package was vcclient-cachy); rename followed the v0.6.0
    # rebrand to woys.
    TITLE = "woys"

    CSS = """
    Screen { background: $surface; }
    #meter { margin: 1 2; }
    Label.k { text-style: dim; }
    """

    BINDINGS: ClassVar[list[BindingType]] = [
        Binding("t", "toggle_engine", "toggle"),
        Binding("plus,equals_sign", "pitch_up", "pitch +"),
        Binding("minus", "pitch_down", "pitch -"),
        Binding("0", "pitch_reset", "pitch 0"),
        Binding("p", "cycle_profile", "profile"),
        Binding("m", "toggle_monitor", "monitor"),
        Binding("s", "save_cfg", "save"),
        # `?` opens HelpScreen. Both
        # `question_mark` and `?` are accepted so the literal key works
        # on shift-layouts where `?` is shift+/.
        Binding("question_mark,?", "help", "help"),
        Binding("q,ctrl+c", "quit", "quit"),
    ]

    rms = reactive(0.0)
    pitch = reactive(0)
    running = reactive(False)

    def __init__(
        self,
        *,
        cfg: AppConfig | None = None,
        engine: RealtimeEngine | None = None,
        no_pw_setup: bool = False,
        autostart: bool = False,
        monitor: bool | None = None,
    ) -> None:
        super().__init__()
        self.cfg = cfg or load_config()
        # `woys run --autostart / --[no-]monitor` apply to this session
        # only. `_session_overrides` keeps the on-disk value of each field
        # a flag overrode so saves write that value back, until the user
        # changes the field in the TUI (`m`, a profile).
        self._autostart = autostart
        self._session_overrides: dict[str, Any] = {}
        if monitor is not None and monitor != self.cfg.monitor:
            self._session_overrides["monitor"] = self.cfg.monitor
            self.cfg.monitor = monitor
        # v0.4.1: honor cfg.rvc_model on startup. Empty string ⇒ use the
        # engine's hardcoded default (Amitaro). Any path that doesn't exist
        # also falls back so a stale config.toml doesn't brick the engine;
        # on_mount reports that fallback, since a different voice going out
        # unannounced is worse than an error.
        self._missing_model = (
            self.cfg.rvc_model
            if self.cfg.rvc_model and not Path(self.cfg.rvc_model).exists()
            else None
        )
        rvc_path = (
            Path(self.cfg.rvc_model)
            if self.cfg.rvc_model and Path(self.cfg.rvc_model).exists()
            else DEFAULT_RVC_MODEL
        )
        # one forwarding helper, not a
        # hand-written EngineConfig(...) block. The helper iterates
        # USER_VISIBLE_ENGINE_FIELDS, so a new user-tunable field is
        # forwarded to every entry point by adding it to that one tuple.
        self.engine = engine or RealtimeEngine(
            app_config_to_engine_config(self.cfg, rvc_model=rvc_path)
        )
        self.no_pw_setup = no_pw_setup
        self.pitch = self.cfg.f0_up_key
        self._control = ControlServer(self._handle_control)
        # v0.5.0: async job table for slow socket commands (MODEL / PROFILE).
        self._jobs = JobRegistry()
        # v0.3.0: track active profile so the status panel + cycle key know.
        self._active_profile: str | None = None
        # v0.5.0: track swap targets so the TUI can show "loading X..."
        # while a swap is in flight (~10 ms cached, ~600 ms cold). A list,
        # not one slot: jobs overlap, and the first to finish must not hide
        # one still loading. Job threads write it, the refresh tick reads.
        self._swaps_in_flight: list[str] = []
        self._swaps_lock = threading.Lock()
        # `_refresh_stats` tick + error
        # counters. The first few ticks run before the widget tree is
        # realized (expected, silent); after that a render failure is
        # logged + counted instead of being swallowed by a bare `pass`.
        self._refresh_ticks = 0
        self._refresh_errors = 0
        # mic-silence detector state.
        # `_silence_ticks` counts consecutive refresh ticks where the
        # engine is running but `last_input_rms < _MIC_SILENCE_RMS`;
        # `_silence_warned` gates the one-shot toast so the user gets
        # one explicit nudge per silence episode, not one every tick.
        self._silence_ticks = 0
        self._silence_warned = False
        # track which extreme of the
        # ±_PITCH_WARN_ST window the user has already been warned about,
        # so a tap-key drag past the threshold toasts ONCE per crossing
        # rather than every tap.
        self._pitch_warned_high = False
        self._pitch_warned_low = False
        # track
        # the most recent `last_error` we toasted so the same error is
        # not re-toasted on every refresh tick. Cleared when the engine
        # clears its `last_error` so a *new* error matching an earlier
        # string still surfaces.
        self._last_notified_error: str | None = None
        # Set when quit starts. The control socket keeps answering while
        # engine.stop() runs off the loop; nothing may start or swap the
        # engine in that window, or quit exits with it still running.
        self._quitting = False

    def on_mount(self) -> None:
        # a PipeWire-setup failure is BLOCKING.
        # Pre-fix this recorded an 8 s toast then fell straight through to
        # autostart -- the app showed a green RUNNING status on a setup
        # with no woys-mic device (degraded behavior pretending
        # all is fine, on the product's core function, on the *default*
        # `woys` invocation). Now: no autostart, and a persistent error on
        # the status panel (rendered every refresh tick) with the remedy.
        if self._missing_model is not None:
            msg = (
                f"configured model not found: {self._missing_model} -- using the "
                f"default voice {DEFAULT_RVC_MODEL.name} instead. Pick one with "
                f"`woys models use <name>`."
            )
            # record_error: status banner, `woys diag` history, file log.
            self.engine.record_error(msg)
            self.notify(msg, severity="error", timeout=12, markup=False)
            self._last_notified_error = msg
        pw_ok = True
        if not self.no_pw_setup:
            try:
                VirtualMic().ensure()
            except (PipeWireError, OSError, subprocess.SubprocessError) as e:
                # F-CX6-02: broadened from `PipeWireError` only -- an OSError
                # / SubprocessError from the pactl shell-out is the same
                # "virtual mic not loaded" outcome.
                pw_ok = False
                msg = (
                    f"PipeWire setup failed: {e} -- the woys-mic device is NOT "
                    f"loaded. Fix: run `woys pw setup` (or `woys pw status` to "
                    f"inspect), then restart. (--no-pw-setup skips this step.)"
                )
                self.engine.record_error(msg)
                self.notify(msg, severity="error", timeout=12, markup=False)
        if pw_ok and (self._autostart or self.cfg.autostart_engine):
            self._start_engine()
        self._control.start()
        self.set_interval(0.25, self._refresh_stats)

    # ---- control socket -----------------------------------------------------

    def _handle_control(self, cmd: str) -> str:
        cmd = cmd.strip()
        if self._quitting and (cmd == "TOGGLE" or cmd.startswith(("MODEL ", "PROFILE "))):
            return "ERR quitting"
        if cmd == "TOGGLE":
            outcome = self.call_from_thread(self._toggle_engine)
            if outcome is None:
                # `woys toggle` exits non-zero only on ERR, so a failed
                # start must not read as success.
                return f"ERR {self.engine.stats.last_error or 'engine start failed'}"
            return f"OK toggled ({outcome})"
        if cmd.startswith("PITCH "):
            arg = cmd[len("PITCH ") :].strip()
            if arg in ("0", "+0", "-0"):
                self.call_from_thread(self.action_pitch_reset)
                return "OK pitch=0"
            try:
                delta = int(arg)
            except ValueError:
                return f"ERR bad pitch: {arg!r}"

            def step() -> int:
                # Read and write on the event loop: up to four handlers
                # run at once, and reading self.pitch here on the worker
                # would let two of them start from the same base.
                self._apply_pitch(int(self.pitch) + delta)
                return int(self.pitch)

            return f"OK pitch={self.call_from_thread(step)}"
        if cmd == "STATUS":
            from tui.control import PROTOCOL_VERSION

            s = self.engine.stats
            model_name = Path(str(self.engine.cfg.rvc_model)).name
            return (
                f"OK proto={PROTOCOL_VERSION} "
                f"running={s.running} "
                f"pitch={int(self.pitch)} "
                f"profile={self._active_profile or '-'} "
                f"model={model_name} "
                f"avg_total_ms={s.avg_total_ms:.1f} "
                f"avg_inf_ms={s.avg_inference_ms:.1f} "
                f"max_total_ms={s.max_total_ms:.1f} "
                f"late_chunks={s.late_chunks}/{s.chunks_processed} "
                # v0.7.0-rc4/rc5 - silent-drop counters. rc5 dropped
                # `sola_drain_ms` (zero-pad bookkeeping) - see
                # internal notes. `sola_fallback`
                # now means "alignment search gave up" only; it doesn't
                # affect emit length under rc5's constant-output SOLA.
                f"gated={s.gated_chunks} "
                f"input_overflows={s.input_overflows} "
                f"nan_chunks={s.nan_chunks} "
                f"sola_fallback={s.sola_fallback_count} "
                f"queue_full={s.queue_full_events} "
                f"dropped={s.dropped_chunks}"
            )
        if cmd == "SLOW":
            # v0.6.9 round 5 - dump slow_chunk_log to a file the user can cat.
            # Socket reply stays small; full breakdown lives on disk so multi-
            # line output isn't truncated by the recv buffer.
            # B13 / corr-012 / sec-002: write under XDG_RUNTIME_DIR (mode 0700
            # by spec) instead of `/tmp/woys-slow-chunks.txt` (predictable
            # path, symlink-attackable on multi-user systems).
            from tui.control import runtime_path

            log = list(self.engine.stats.slow_chunk_log)
            out_path = runtime_path("slow-chunks.txt")
            lines = [
                "# slow chunk log - chunks where total_ms > chunk_seconds * 1000",
                f"# session count: {len(log)} late, "
                f"chunks_processed={self.engine.stats.chunks_processed}",
                "# columns: chunk_idx total_ms inf_ms cv_ms rmvpe_ms rvc_ms input_rms",
            ]
            for r in log:
                lines.append(
                    f"#{int(r['chunk_idx'])}: "
                    f"total={r['total_ms']:.1f}ms "
                    f"inf={r['inf_ms']:.1f}ms "
                    f"cv={r['cv_ms']:.1f}ms "
                    f"rmvpe={r['rmvpe_ms']:.1f}ms "
                    f"rvc={r['rvc_ms']:.1f}ms "
                    f"input_rms={r['input_rms']:.4f}"
                )
            # O_NOFOLLOW: refuse a symlink planted at the path instead of
            # writing through it; 0600 like the rest of the runtime dir.
            try:
                fd = os.open(out_path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC | os.O_NOFOLLOW, 0o600)
                with os.fdopen(fd, "w") as f:
                    os.fchmod(fd, 0o600)
                    f.write("\n".join(lines) + "\n")
            except OSError as e:
                return f"ERR cannot write {out_path}: {e}"
            return f"OK wrote {len(log)} entries to {out_path}"
        if cmd.startswith("MODEL "):
            arg = cmd[len("MODEL ") :].strip()
            from woys.models import find_by_name

            new_path = find_by_name(arg)
            if new_path is None:
                return f"ERR no such model: {arg!r} (try `models list`)"

            # Async path: submit + return job id. The job body queues the
            # swap and waits for the worker to apply it.
            def do_swap() -> None:
                self._swap_begin(new_path.name)
                # capture the PER-CALL
                # `_SwapRequest`. Pre-F-03-02 the waiter watched a
                # shared `engine._swap_done` which released ALL pending
                # waiters on the first completion -- rapid swaps
                # reported false-done. Pre-F-23-17 the request held
                # only the completion event; a failed swap recorded
                # nothing the TUI could read, so the user saw "loading
                # X..." then the old voice with no error.
                req_holder: list[_SwapRequest] = []

                def apply_main() -> None:
                    req_holder.append(self.engine.request_model_swap(new_path))
                    self.cfg.rvc_model = str(new_path.resolve())
                    # v0.5.0: model swap also updates the active profile name
                    # if a profile saved that exact rvc_model exists. This
                    # keeps STATUS's profile= field in sync with reality.
                    matched = self._profile_for_model_path(new_path)
                    if matched is not None:
                        self._active_profile = matched
                    self._save_cfg()

                try:
                    self.call_from_thread(apply_main)
                    self._await_swap(
                        req_holder[0] if req_holder else None,
                        f"model swap to {new_path.name}",
                    )
                finally:
                    self._swap_end(new_path.name)

            jid = self._jobs.submit(do_swap)
            return f"OK job={jid} model={new_path.name}"
        if cmd.startswith("PROFILE "):
            target = cmd[len("PROFILE ") :].strip()

            def do_profile() -> None:
                self._swap_begin(target)
                req_holder: list[_SwapRequest | None] = []

                def apply_main() -> None:
                    req_holder.append(self._apply_profile_named(target))

                # wait on the PER-CALL request the profile-apply returned
                # (None if the model didn't change -- nothing to wait for).
                # An unknown profile raises out of call_from_thread.
                try:
                    self.call_from_thread(apply_main)
                    self._await_swap(
                        req_holder[0] if req_holder else None,
                        f"profile {target!r} swap",
                    )
                finally:
                    self._swap_end(target)

            jid = self._jobs.submit(do_profile)
            return f"OK job={jid} profile={target}"
        if cmd.startswith("JOB "):
            jid = cmd[len("JOB ") :].strip()
            return self._jobs.status_line(jid)
        if cmd == "QUIT":
            # Only schedule the quit; never wait for it. This handler runs on
            # a ControlServer pool worker and the teardown's _control.stop()
            # joins that pool, so waiting here deadlocks the event loop.
            # action_quit also keeps engine.stop() off the loop and shows the
            # shutdown overlay, same as pressing `q`.
            self.call_from_thread(self.call_later, self.action_quit)
            return "OK quitting"
        return f"ERR unknown: {cmd!r}"

    def compose(self) -> ComposeResult:
        yield Header(show_clock=False)
        with Vertical():
            yield StatusPanel(id="status")
            yield LatencyPanel(id="latency")
            yield Label("input level", classes="k")
            yield ProgressBar(total=100, show_eta=False, show_percentage=False, id="meter")
        yield Footer()

    # ---- actions ------------------------------------------------------------

    def action_toggle_engine(self) -> None:
        """a running engine.stop() can take up to
        ~10 s (engine._thread join 2 s + InferenceClient kill ladder
        3.5 s + gc.collect + GPU clock-lock revert subprocess.run
        timeout 4 s). Pre-fix this method called `self.engine.stop()`
        synchronously on Textual's event-loop thread, freezing the UI
        (the `set_interval` callback could not fire) and showing a
        frozen "RUNNING" indicator. The fix: offload the stop to a
        worker thread; render a "stopping..." notification
        immediately so the user knows the action took. The success
        notification fires when the worker finishes (via
        `call_from_thread` so it lands on the event loop)."""
        self._toggle_engine()

    def _toggle_engine(self) -> str | None:
        """Toggle and say which way: "stopping", "starting", or None when
        the start failed (already recorded and toasted)."""
        if self._quitting:
            return None
        if self.engine.stats.running:
            self.notify("stopping engine…", severity="information", timeout=10)

            def _stop_in_background() -> None:
                self.engine.stop()
                self.call_from_thread(
                    self.notify, "engine stopped", severity="information", timeout=2
                )

            threading.Thread(target=_stop_in_background, name="woys-tui-stop", daemon=True).start()
            return "stopping"
        if not self._start_engine():
            return None
        self.notify("engine starting (cudnn warmup ~2s)", severity="information", timeout=2)
        return "starting"

    def _start_engine(self) -> bool:
        """Start the engine. Returns True on success, False if start failed
        (the failure is surfaced via `notify()` + `stats.last_error`).

        `engine.start()` can raise on common
        first-run failures -- missing model (`FileNotFoundError`), a broken
        CUDA EP (`CpuFallbackError` <: `RuntimeError`), a missing PipeWire
        sink (`PipeWireError`). Pre-fix that propagated out of `on_mount`
        (a raw traceback crashing the TUI mount) or out of the toggle
        action. This mirrors the `on_mount` `VirtualMic` handler exactly.
        """
        self.engine.cfg.f0_up_key = int(self.pitch)
        try:
            self.engine.start()
        except (PipeWireError, OSError, RuntimeError) as e:
            self.engine.record_error(f"engine start: {e}")
            self.notify(f"engine start failed: {e}", severity="error", timeout=8, markup=False)
            return False
        return True

    def _apply_pitch(self, new_pitch: int) -> None:
        """unified pitch-set path so
        every pitch action emits the same toast + the F-23-15 soft-warn
        check, instead of three identical assignment blocks. Pre-fix
        action_pitch_up/down/reset duplicated four-line bodies and the
        only feedback was the next refresh tick updating the StatusPanel
        -- so a tap-key user with their eyes on Discord had no idea
        whether `+` registered."""
        requested = new_pitch
        new_pitch = max(-_PITCH_WARN_ST, min(_PITCH_WARN_ST, new_pitch))
        self.pitch = new_pitch
        self.engine.cfg.f0_up_key = new_pitch
        self.cfg.f0_up_key = new_pitch
        mark_override(self.cfg, "f0_up_key")
        # F-23-11: one-line toast on every pitch change so the action is
        # not silent. Short timeout -- the rapid + / - users do not want
        # a stacking toast queue.
        self.notify(f"pitch {new_pitch:+d} st", severity="information", timeout=1.5)
        # F-23-15: say why the pitch stopped at ±_PITCH_WARN_ST, once per
        # crossing.
        if requested > _PITCH_WARN_ST:
            if not self._pitch_warned_high:
                self.notify(
                    f"pitch capped at +{_PITCH_WARN_ST} st -- past that formants and "
                    "pitch decouple and the voice stops sounding like a voice",
                    severity="warning",
                    timeout=5,
                )
                self._pitch_warned_high = True
        else:
            self._pitch_warned_high = False
        if requested < -_PITCH_WARN_ST:
            if not self._pitch_warned_low:
                self.notify(
                    f"pitch capped at -{_PITCH_WARN_ST} st -- past that formants and "
                    "pitch decouple and the voice stops sounding like a voice",
                    severity="warning",
                    timeout=5,
                )
                self._pitch_warned_low = True
        else:
            self._pitch_warned_low = False

    def action_pitch_up(self) -> None:
        self._apply_pitch(int(self.pitch) + 1)

    def action_pitch_down(self) -> None:
        self._apply_pitch(int(self.pitch) - 1)

    def action_pitch_reset(self) -> None:
        self._apply_pitch(0)

    def action_help(self) -> None:
        """open the HelpScreen modal.
        The footer renders the binding labels but truncates on narrow
        terminals and never spells out what each action does; this
        modal gives the full list with a one-line gloss per binding."""
        self.push_screen(HelpScreen())

    def action_toggle_monitor(self) -> None:
        """v0.13.1 - toggle the engine's self-monitor stream (writes a
        copy of the converted audio to the host's default output so the
        user can hear themselves). Live: the engine's run-loop checks
        `self.cfg.monitor` each iteration and opens / closes the
        sd.OutputStream as needed, so the toggle takes effect within
        the next chunk_seconds wall-clock window with no engine restart."""
        new_state = not self.cfg.monitor
        self.cfg.monitor = new_state
        self._session_overrides.pop("monitor", None)
        self.engine.cfg.monitor = new_state
        mark_override(self.cfg, "monitor")
        self.notify(f"monitor {'on' if new_state else 'off'}", timeout=2.0)

    def action_cycle_profile(self) -> None:
        """Phase 4 - cycle to the next saved profile.

        v0.4.1 fix: this now actually swaps the loaded RVC model.
        v0.5.0 polish: pressing `p` rapidly queues swaps via JobRegistry so
        the TUI never freezes; each swap completes in order, and the
        StatusPanel shows `loading X…` while one is in flight.
        """
        if self._quitting:
            return
        self._reload_profiles()
        names = list_profiles(self.cfg)
        if not names:
            self.notify(
                "no saved profiles. Use `woys profile save <name>` first.",
                severity="warning",
                timeout=4,
            )
            return
        next_name = cycle_profile(self.cfg, self._active_profile)
        if next_name is None:
            return

        def _runner() -> None:
            self._swap_begin(next_name)
            req_holder: list[_SwapRequest | None] = []

            def apply_main() -> None:
                req_holder.append(self._apply_profile_named(next_name))

            # a swap failure on the cycle key surfaces through
            # record_error inside _await_swap, not only through the
            # JobRegistry status_line nobody reads for this job.
            try:
                self.call_from_thread(apply_main)
                self._await_swap(
                    req_holder[0] if req_holder else None,
                    f"profile cycle to {next_name!r} swap",
                )
            finally:
                self._swap_end(next_name)

        self._jobs.submit(_runner)

    @property
    def _swap_in_flight(self) -> str | None:
        """The most recently started swap still running, if any."""
        with self._swaps_lock:
            return self._swaps_in_flight[-1] if self._swaps_in_flight else None

    def _swap_begin(self, target: str) -> None:
        with self._swaps_lock:
            self._swaps_in_flight.append(target)

    def _swap_end(self, target: str) -> None:
        with self._swaps_lock:
            self._swaps_in_flight.remove(target)

    def _await_swap(self, req: _SwapRequest | None, what: str) -> None:
        """Wait for a queued model swap; raise if it was not applied.

        Runs on a JobRegistry thread. Raising is what turns the job into
        `state=error`, so `models use` / `profile use` report the failure
        instead of success. The failure also goes to record_error so the
        StatusPanel banner and toast name it (F-23-17).
        """
        if req is None:
            return
        if not req.completion.wait(timeout=_SWAP_WAIT_S):
            msg = f"{what} not applied within {_SWAP_WAIT_S:g} s"
            self.engine.record_error(msg)
            raise TimeoutError(msg)
        if req.error is not None:
            msg = f"{what} failed: {type(req.error).__name__}: {req.error}"
            self.engine.record_error(msg)
            raise RuntimeError(msg)

    def _profile_for_model_path(self, path: Path) -> str | None:
        """v0.5.0: reverse-lookup a saved profile whose rvc_model matches `path`.

        Used by the MODEL handler to keep `_active_profile` in sync when
        the user invokes `models use <slug>` directly. Returns the first
        matching profile name (alphabetical via `list_profiles`), or None.
        """
        target = str(path.resolve())
        for name in list_profiles(self.cfg):
            bag = self.cfg._extras.get("profiles", {})
            snap = bag.get(name, {}) if isinstance(bag, dict) else {}
            if isinstance(snap, dict) and snap.get("rvc_model") == target:
                return name
        return None

    def _apply_profile_named(self, name: str) -> _SwapRequest | None:
        """Apply a saved profile to both `self.cfg` and `self.engine`. The
        RVC model swap is queued via `request_model_swap` and takes
        effect at the next chunk boundary.

        Returns the per-call `_SwapRequest` from the model swap (if a
        swap was triggered) or `None` (if the profile didn't change the
        active model). The PROFILE socket handler waits on
        `req.completion` so the JobRegistry reports done only when the
        swap actually completes, and reads `req.error` so a failed
        swap routes to `engine.record_error()`. /
        F-23-17. Raises LookupError for a profile that exists neither in
        memory nor on disk."""
        if name not in list_profiles(self.cfg):
            # Saved by the CLI after this TUI loaded its config.
            self._reload_profiles()
        if not apply_profile(self.cfg, name):
            self.notify(
                f"failed to apply profile {name!r}", severity="error", timeout=4, markup=False
            )
            # Raise rather than return None (which means "model unchanged")
            # so a PROFILE job ends in state=error.
            raise LookupError(f"no such profile: {name!r}")
        self._active_profile = name
        # The profile's values are the user's choice now, not a CLI flag's.
        applied = self.cfg._extras.get("profiles", {}).get(name, {})
        for key in list(self._session_overrides):
            if key in applied:
                del self._session_overrides[key]
        # route the multi-field
        # cfg update through `request_cfg_update`. Pre-fix the four
        # `self.engine.cfg.X = ...` assignments below were issued one
        # at a time, and the engine worker reads those fields at
        # scattered points within a single chunk -- so a profile-apply
        # interleaved with a chunk left the engine reading a half-
        # applied composite (e.g., new monitor flag, old pitch). The
        # queue+drain mechanism applies all four atomically at the
        # next chunk boundary.
        #
        # chunk_seconds / output_latency_ms still need an engine
        # restart to bite (they're set at sounddevice/pacat init) so
        # they are NOT routed through the queue -- the queue only
        # covers live-tunable fields the engine reads per-chunk.
        self.engine.request_cfg_update(
            {
                "f0_up_key": self.cfg.f0_up_key,
                "sid": self.cfg.sid,
                "monitor": self.cfg.monitor,
                "input_gain_db": self.cfg.input_gain_db,
            }
        )
        self.pitch = self.cfg.f0_up_key
        # The actual model swap - this is the v0.4.1 fix.
        new_model = (
            Path(self.cfg.rvc_model)
            if self.cfg.rvc_model and Path(self.cfg.rvc_model).exists()
            else None
        )
        swap_req: _SwapRequest | None = None
        if self.cfg.rvc_model and new_model is None:
            self.notify(
                f"profile {name}: model not found: {self.cfg.rvc_model} -- keeping "
                f"{Path(self.engine.cfg.rvc_model).name}",
                severity="warning",
                timeout=8,
                markup=False,
            )
        if new_model is not None and new_model != self.engine.cfg.rvc_model:
            swap_req = self.engine.request_model_swap(new_model)
            self.notify(
                f"profile → {name} (loading {new_model.name}, pitch {self.cfg.f0_up_key:+d})",
                severity="information",
                timeout=3,
                markup=False,
            )
        else:
            self.notify(
                f"profile → {name} (pitch {self.cfg.f0_up_key:+d})",
                severity="information",
                timeout=2,
                markup=False,
            )
        self._save_cfg()
        return swap_req

    def _reload_profiles(self) -> None:
        """Take the `[profiles]` table from disk. The CLI owns it
        (`profile save/delete/import` run while the TUI is up), so the
        copy loaded at startup goes stale."""
        bag = read_disk_profiles(self.cfg._extras.get("config_schema_version"))
        if bag is None:
            return
        if bag:
            self.cfg._extras["profiles"] = bag
        else:
            self.cfg._extras.pop("profiles", None)

    def _write_cfg(self) -> None:
        """Save under the shared config lock, with the profiles table
        refreshed first so the save never undoes a CLI profile edit."""
        with config_lock():
            self._reload_profiles()
            save_config(replace(self.cfg, **self._session_overrides))

    def _save_cfg(self) -> bool:
        """_write_cfg on the event-loop thread; a failed write (read-only
        home, or a config.toml that failed to load and must not be
        overwritten) becomes an error toast instead of an unhandled
        exception that kills the TUI."""
        try:
            self._write_cfg()
        except OSError as e:
            logging.getLogger("woys.tui").error("config not saved: %s", e)
            self.notify(f"config not saved: {e}", severity="error", timeout=8, markup=False)
            return False
        return True

    def action_save_cfg(self) -> None:
        if self._save_cfg():
            self.notify("config saved", severity="information")

    async def action_quit(self) -> None:
        """offload
        the blocking teardown trio off the event loop AND render a
        persistent overlay so the user sees something is happening for
        the full duration of the teardown.

        F-13-03 was the offload (pre-pre-fix the loop blocked for
        `engine.stop()` up to ~10 s, `_control.stop()` ~1.5 s join, and
        `save_config()` fsync -- the UI froze with the last refresh
        tick still rendered "RUNNING"). F-23-10 covers the feedback
        gap that F-13-03 left open: the F-13-03 `notify("shutting
        down…")` toast fades in ~3 s, so on a hot session with a 7-9 s
        clock-lock revert the user still saw a stale RUNNING screen
        with no signal that the app was intentionally not responding.

        Post-fix: `push_screen(ShutdownScreen())` paints the overlay
        immediately and stays until `self.exit(0)` tears down the
        screen stack. The three `asyncio.to_thread` awaits below keep
        the event loop alive for set_interval ticks (which now render
        UNDER the modal) until the teardown trio finishes.
        """
        if self._quitting:
            return
        self._quitting = True
        self.push_screen(ShutdownScreen())
        await asyncio.to_thread(self.engine.stop)
        await asyncio.to_thread(self._control.stop)
        try:
            await asyncio.to_thread(self._write_cfg)
        except OSError as e:
            # The screen is going away; hand the reason to Textual so it
            # is printed on the restored terminal after exit.
            logging.getLogger("woys.tui").error("config not saved: %s", e)
            self.exit(0, message=Text(f"[woys] config not saved: {e}"))
            return
        self.exit(0)

    # ---- live refresh -------------------------------------------------------

    def _refresh_stats(self) -> None:
        s = self.engine.stats
        self._refresh_ticks += 1

        # surface a fresh `last_error` to the
        # user as a toast. This is the *designed* engine-error escalation
        # path -- it MUST run outside the widget-render `try` below. Pre-fix
        # it sat inside a blanket `except Exception: pass`, so any widget
        # hiccup (or an early tick before the tree was realized) silently
        # swallowed engine errors -- a silent-fallback in the observability
        # surface itself.
        if s.last_error and s.last_error != getattr(self, "_last_notified_error", None):
            self.notify(s.last_error, severity="error", timeout=8, markup=False)
            self._last_notified_error = s.last_error
        # F-23-14: forget the "already notified" sentinel once the engine
        # has cleared `last_error` (via the chunk-success auto-clear).
        # Otherwise a *different* error with the same string would never
        # re-toast.
        if not s.last_error:
            self._last_notified_error = None

        # mic-silence detector. The
        # engine reports last_input_rms each chunk; if it sits at ~0
        # while we are RUNNING, the meter alone is ambiguous (a quiet
        # second looks the same as a dead mic). After
        # `_MIC_SILENCE_TICKS * 0.25 s` of near-zero RMS we toast once
        # and let the StatusPanel render a persistent banner via the
        # `mic_silent` flag below.
        mic_silent = False
        if s.running:
            if s.last_input_rms < _MIC_SILENCE_RMS:
                self._silence_ticks += 1
                if self._silence_ticks >= _MIC_SILENCE_TICKS:
                    mic_silent = True
                    if not self._silence_warned:
                        self.notify(
                            "no mic signal -- check input device / OS mute "
                            "/ run `pactl info` to inspect the default source",
                            severity="warning",
                            timeout=8,
                        )
                        self._silence_warned = True
            else:
                self._silence_ticks = 0
                self._silence_warned = False
        else:
            self._silence_ticks = 0
            self._silence_warned = False

        # F-23-14: relative age for the error banner. Pre-fix the
        # StatusPanel rendered the error string with no time qualifier,
        # so a stale 4-minute-old transient read as if it had just
        # happened. `last_error_ts` is set under `_stats_lock` by
        # `record_error` -- a snapshot read is OK (we only need to format
        # an age, not synchronize against a write).
        error_age_s: float | None = None
        if s.last_error and s.last_error_ts is not None:
            error_age_s = time.monotonic() - s.last_error_ts

        try:
            # "Cold start" heuristic: engine is running but the rolling
            # latency window hasn't stabilized yet - first ~10 chunks.
            # Owner choice: keep the 10-chunk window even at the post-
            # v0.12.4 chunk_seconds=0.25 default where this corresponds
            # to ~2.5 s of warmup — the eyes-verification pass on
            # commit-075 preferred the longer settle window over the
            # 1-s-derived alternative (F-23-16, dropped from commit-075).
            cold_start = bool(s.running and s.chunks_processed < 10)
            status = self.query_one("#status", StatusPanel)
            status.update(
                status.render_status(
                    running=s.running,
                    model=self.engine.cfg.rvc_model,
                    pitch=int(self.pitch),
                    profile=self._active_profile,
                    cold_start=cold_start,
                    swapping=self._swap_in_flight,
                    error=s.last_error,
                    error_age_s=error_age_s,
                    mic_silent=mic_silent,
                    warmup_stage=s.warmup_stage,
                )
            )
            lat = self.query_one("#latency", LatencyPanel)
            lat.update(
                lat.render_lat(
                    s.avg_total_ms,
                    s.avg_inference_ms,
                    s.chunks_processed,
                    xruns=s.xruns,
                    queue_full=s.queue_full_events,
                    restarts=s.pacat_restarts,
                    jitter_ms=s.writer_jitter_ms,
                    underruns=s.player_underruns,
                )
            )
            meter = self.query_one("#meter", ProgressBar)
            meter.update(progress=min(100, int(s.last_input_rms * 4 * 100)))
        except Exception:
            # The widget tree isn't realized during the first few ticks --
            # that startup window is expected and silent. After it, a
            # render failure is a real problem: log it + count it, never a
            # bare `pass` (F-08-09).
            if self._refresh_ticks > _REFRESH_STARTUP_TICKS:
                self._refresh_errors += 1
                logging.getLogger("woys.tui").exception(
                    "stats refresh failed (tick %d, %d total refresh errors)",
                    self._refresh_ticks,
                    self._refresh_errors,
                )


def run_tui(
    *,
    no_pw_setup: bool = False,
    autostart: bool = False,
    monitor: bool | None = None,
) -> int:
    cfg = load_config()
    # the single-instance lock used to be
    # wired only into `woys engine`. `woys run` -- the primary entry point,
    # the one instance_lock.py's own docstring names *first* -- never
    # acquired it, leaving the documented double-engine WoysSink corruption
    # (reproduced in Phase 1 F17.7) reachable on the main path. Acquire it
    # here, before WoysApp.on_mount binds the control socket or calls
    # VirtualMic().ensure().
    try:
        with acquire_instance_lock():
            app = WoysApp(cfg=cfg, no_pw_setup=no_pw_setup, autostart=autostart, monitor=monitor)
            return app.run() or 0
    except InstanceLockBusy as e:
        print(f"error: {e}", file=sys.stderr)
        return 2


# v0.13.1 - back-compat alias for the pre-v0.6.0 class name. Several
# tests (and any user scripts) still import VCClientApp from tui.app
# directly. Safe to remove in a future major.
VCClientApp = WoysApp
