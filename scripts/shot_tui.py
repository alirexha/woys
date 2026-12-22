#!/usr/bin/env python3
"""Draw the README picture of the terminal interface.

Starts the real `WoysApp` headless with made-up engine numbers and saves one
SVG screenshot. The engine is never started: no audio device, no GPU, no
PipeWire setup and no control socket. The config directory is a throwaway one,
so the script neither reads nor writes your own settings.

The numbers below are sample data. Do not quote them as a measurement.

Usage::

    uv run python scripts/shot_tui.py [docs/images/tui.svg]

Copyright (c) 2026 alirexha. MIT License, see LICENSE.
"""

from __future__ import annotations

import asyncio
import os
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))

# Wide enough for every key in the footer, high enough for the level meter.
SIZE = (104, 24)


async def shoot(out: Path) -> None:
    # Imported late: tui.config reads WOYS_CONFIG_DIR when it is imported.
    from tui.app import StatusPanel, WoysApp
    from tui.config import AppConfig

    app = WoysApp(cfg=AppConfig(f0_up_key=4), no_pw_setup=True)
    app._control.start = lambda: None  # type: ignore[method-assign]
    app._active_profile = "discord"

    stats = app.engine.stats
    stats.running = True
    stats.warmup_stage = "ready"
    stats.chunks_processed = 1284
    stats.avg_total_ms = 48.6
    stats.avg_inference_ms = 44.9
    stats.writer_jitter_ms = 3.2
    stats.last_input_rms = 0.14

    async with app.run_test(size=SIZE) as pilot:
        # The interface redraws itself from the stats four times a second.
        await pilot.pause(1.0)
        status = str(app.query_one("#status", StatusPanel).render())
        if "RUNNING" not in status or "error" in status:
            sys.exit(f"unexpected status panel:\n{status}")
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(app.export_screenshot(title="woys"), encoding="utf-8")


def main() -> int:
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else REPO / "docs" / "images" / "tui.svg"
    with tempfile.TemporaryDirectory(prefix="woys-shot-") as scratch:
        for name in ("WOYS_CONFIG_DIR", "XDG_CONFIG_HOME", "XDG_STATE_HOME", "XDG_RUNTIME_DIR"):
            os.environ[name] = scratch
        asyncio.run(shoot(out))
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
