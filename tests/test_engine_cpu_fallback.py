"""`_make_session` must hard-fail the silent
CUDA->CPU fallback.

A broken onnxruntime-gpu wheel / NVIDIA driver / missing `ort.preload_dlls()` can bind a
session to the CPU. Realtime RVC on CPU runs ~10-50x over the chunk-period latency budget,
so that must be an error, not a working-looking but unusable engine.

These tests stub `ort.InferenceSession` so they need no GPU and no model
files -- they pin the *decision* `_make_session` makes about a CPU-bound
session, which is the bug class.

Copyright (c) 2026 alirexha. MIT License, see LICENSE.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
if str(REPO / "src") not in sys.path:
    sys.path.insert(0, str(REPO / "src"))

from audio import engine  # noqa: E402


class _FakeCpuOnlySession:
    """Stand-in for an ORT session that bound CPU-only (the failure mode)."""

    def __init__(self, *_args: object, **_kwargs: object) -> None:
        pass

    def get_providers(self) -> list[str]:
        return ["CPUExecutionProvider"]


def _patch(monkeypatch: pytest.MonkeyPatch, available: list[str]) -> None:
    monkeypatch.setattr(engine.ort, "get_available_providers", lambda: available)
    monkeypatch.setattr(engine.ort, "InferenceSession", _FakeCpuOnlySession)


def test_make_session_hard_fails_silent_cpu_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    """CUDA EP installed but the session bound CPU-only -> raise, don't return.

    `_make_session` must raise, not return the CPU-only session.
    """
    _patch(monkeypatch, ["CUDAExecutionProvider", "CPUExecutionProvider"])

    with pytest.raises(RuntimeError) as exc:
        engine._make_session(Path("/nonexistent/model.onnx"), use_tensorrt=False)

    assert type(exc.value).__name__ == "CpuFallbackError"
    assert "CPU" in str(exc.value)


def test_make_session_allows_cpu_when_explicitly_opted_in(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """allow_cpu_fallback=True is a deliberate override -> no raise."""
    _patch(monkeypatch, ["CUDAExecutionProvider", "CPUExecutionProvider"])

    sess = engine._make_session(
        Path("/nonexistent/model.onnx"), use_tensorrt=False, allow_cpu_fallback=True
    )
    assert engine._session_is_cpu_only(sess)


def test_make_session_cpu_only_build_hard_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    """No CUDA EP in the ORT build at all (a CPU `onnxruntime` wheel shadowing
    onnxruntime-gpu) -> the session would run CPU-only just the same, so it must hard-fail
    too, with a reinstall hint."""
    _patch(monkeypatch, ["CPUExecutionProvider"])

    with pytest.raises(engine.CpuFallbackError, match="no CUDA execution provider") as exc:
        engine._make_session(Path("/nonexistent/model.onnx"), use_tensorrt=False)
    assert "onnxruntime-gpu" in str(exc.value)


def test_make_session_cpu_only_build_allowed_by_test_seam(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """allow_cpu_fallback (test-only) still lets a CPU-only build through,
    which is what the CPU test harnesses rely on."""
    _patch(monkeypatch, ["CPUExecutionProvider"])

    sess = engine._make_session(
        Path("/nonexistent/model.onnx"), use_tensorrt=False, allow_cpu_fallback=True
    )
    assert engine._session_is_cpu_only(sess)
