"""`woys info` must report the ONNX Runtime
version and CUDA EP availability.

`woys info` is where a user finds out that the CUDA EP is not available, so it must import
`onnxruntime` and show its providers.

Copyright (c) 2026 alirexha. MIT License, see LICENSE.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
if str(REPO / "src") not in sys.path:
    sys.path.insert(0, str(REPO / "src"))
if str(REPO / "src" / "server") not in sys.path:
    sys.path.insert(0, str(REPO / "src" / "server"))


def test_cmd_info_reports_onnxruntime_and_cuda_ep(capsys: pytest.CaptureFixture[str]) -> None:
    """`woys info` output must name onnxruntime and the CUDA execution provider."""
    from woys.cli import cmd_info

    rc = cmd_info()
    out = capsys.readouterr().out

    assert rc == 0
    assert "onnxruntime" in out.lower(), "woys info must report the ONNX Runtime version"
    assert "CUDAExecutionProvider" in out, (
        "woys info must report CUDA EP availability -- the diagnostic half of a silent CPU fallback"
    )
    # The active model line is the most common first-run failure surface.
    assert "rvc model" in out.lower()
