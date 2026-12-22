"""The pactl wrapper of the chain module.

On a system without `pactl`, the wrapper returns `CompletedProcess(returncode=127,
stderr="pactl not found - ...")` instead of raising `FileNotFoundError`, like
`audio.pipewire._run_pactl`. Every chain entry-point (status / setup / teardown / enable /
disable) already handles that shape.

This test pins the contract:

  1. When `pactl` is on PATH: chain._pactl runs it (subprocess.run is
     reached, called with bare `"pactl"` as `argv[0]` so the test
     router can pattern-match).
  2. When `pactl` is NOT on PATH: chain._pactl returns a typed
     CompletedProcess (returncode=127, stderr names pactl) without
     raising and without reaching `subprocess.run`.
"""

from __future__ import annotations

import subprocess
from unittest.mock import patch

from woys import chain


def test_pactl_wrapper_runs_pactl_when_on_path() -> None:
    """When shutil.which finds pactl, the wrapper actually runs the subprocess and uses the
    bare "pactl" argv[0] (NOT the absolute path) so chain tests' routers can pattern-match
    on it."""
    seen: dict[str, list[str]] = {}

    def fake_run(cmd: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        seen["cmd"] = cmd
        return subprocess.CompletedProcess(args=cmd, returncode=0, stdout="ok\n", stderr="")

    with (
        patch.object(chain.shutil, "which", return_value="/usr/bin/pactl"),
        patch.object(chain.subprocess, "run", side_effect=fake_run),
    ):
        out = chain._pactl("get-default-sink")

    assert out.returncode == 0
    # The call uses bare "pactl", not the absolute path, so test routers keying on cmd[0] ==
    # "pactl" continue to match.
    assert seen["cmd"][0] == "pactl"
    assert seen["cmd"][1] == "get-default-sink"


def test_pactl_wrapper_returns_127_when_pactl_missing() -> None:
    """Without pactl the wrapper returns a typed CompletedProcess and never calls
    `subprocess.run`, which would raise FileNotFoundError."""
    called = {"run": False}

    def fake_run(*a: object, **kw: object) -> subprocess.CompletedProcess[str]:
        called["run"] = True
        # Must never be reached.
        raise FileNotFoundError("pactl")

    with (
        patch.object(chain.shutil, "which", return_value=None),
        patch.object(chain.subprocess, "run", side_effect=fake_run),
    ):
        out = chain._pactl("info")

    assert out.returncode == 127
    assert "pactl not found" in out.stderr
    assert out.args == ["pactl", "info"]
    # shutil.which gated the call, so subprocess.run never ran.
    assert called["run"] is False


def test_pactl_wrapper_matches_pipewire_helper_missing_tool_message() -> None:
    """The two wrappers no longer diverge on missing-tool semantics.
    chain._pactl's stderr message mirrors the wording in
    audio.pipewire._run_pactl's PipeWireError so a future caller
    that switches helpers gets the same user-facing string."""
    from audio import pipewire as pw_mod

    with patch.object(chain.shutil, "which", return_value=None):
        out = chain._pactl("info")
    assert "pipewire-pulse" in out.stderr

    # Mirror in pipewire.py (it raises; we read the raised message).
    with patch.object(pw_mod.shutil, "which", return_value=None):
        try:
            pw_mod._run_pactl(["info"])
        except pw_mod.PipeWireError as e:
            assert "pipewire-pulse" in str(e)
        else:
            raise AssertionError("expected PipeWireError when pactl missing")
