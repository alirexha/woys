"""Contract tests for scripts/download_weights.py.

These guard the corr-001 class of bug: the engine defaults to a foundation
file the installer doesn't fetch. The test asserts every model the engine
loads at startup is also produced by `download_weights.WEIGHTS`.

Copyright (c) 2026 alirexha. MIT License, see LICENSE.
"""

from __future__ import annotations

import hashlib
import importlib.util
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
SCRIPTS = REPO / "scripts"


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def download_weights():
    return _load_module("download_weights_under_test", SCRIPTS / "download_weights.py")


@pytest.fixture(scope="module")
def engine_defaults():
    # Imported lazily so the test runs without ORT loaded.
    if str(REPO / "src") not in sys.path:
        sys.path.insert(0, str(REPO / "src"))
    if str(REPO / "src" / "server") not in sys.path:
        sys.path.insert(0, str(REPO / "src" / "server"))
    from audio import engine, engine_config  # type: ignore[import-untyped]

    return {
        "rmvpe": engine.DEFAULT_RMVPE.name,
        "contentvec": engine.DEFAULT_CONTENTVEC.name,
        "rvc": engine_config.SAMPLE_VOICE,
    }


def test_weights_dict_covers_engine_defaults(download_weights, engine_defaults) -> None:
    """The corr-001 contract: download_weights.WEIGHTS and VOICE_NAME must cover every
    file that EngineConfig defaults reach for at startup. If you add a new
    foundation model to the engine, you MUST add it here."""
    weights_names = {*download_weights.WEIGHTS, download_weights.VOICE_NAME}
    missing = []
    for label, name in engine_defaults.items():
        if name not in weights_names:
            missing.append(f"{label} default '{name}' is not in WEIGHTS")
    assert not missing, "engine startup will crash on a fresh install:\n" + "\n".join(missing)


def test_weights_urls_resolve_to_huggingface(download_weights) -> None:
    """All foundation weights live on HuggingFace; sanity-check the URL
    shape so a bad copy-paste fails the test, not the user's fresh install.
    The local filename and the upstream filename can differ (we rename on
    save) - only require that the URL is on HF and the URL contains a
    distinguishing keyword from the local name."""
    for name, url in download_weights.WEIGHTS.items():
        assert url.startswith("https://huggingface.co/"), (
            f"{name} URL is not on huggingface.co: {url}"
        )
        # First "stem token" of the local filename (e.g. rmvpe_wrapped → rmvpe)
        # must appear somewhere in the URL.
        keyword = name.split("_")[0].split(".")[0].split("-")[0]
        assert keyword in url, f"{name} URL doesn't mention '{keyword}': {url}"


def test_sha256_table_keys_are_subset_of_weights(download_weights) -> None:
    """If WEIGHTS_SHA256 has entries, they must all reference real
    WEIGHTS keys (typo-guard)."""
    sha_keys = set(download_weights.WEIGHTS_SHA256.keys())
    weight_keys = set(download_weights.WEIGHTS.keys())
    extra = sha_keys - weight_keys
    assert not extra, f"WEIGHTS_SHA256 references unknown files: {extra}"


def test_print_hashes_does_not_crash_on_missing_cache(
    download_weights, monkeypatch, capsys, tmp_path
) -> None:
    """`--print-hashes` should report missing files to stderr without raising,
    so a fresh-checkout dev can still inspect what would be hashed."""
    nonexistent = tmp_path / "cache-does-not-exist"
    monkeypatch.setattr(download_weights, "CACHE", nonexistent)
    rc = download_weights.main(["--print-hashes"])
    out = capsys.readouterr()
    assert rc == 0
    for name in download_weights.WEIGHTS:
        assert f"{name}: missing" in out.err, f"{name} must be reported missing on stderr"
        assert name not in out.out, f"no hash line may be printed for missing {name}"


# ---- integrity gate must be real + fail-closed ----


class _FakeResponse:
    """Minimal stand-in for `urllib.request.urlopen(...)`'s context manager."""

    def __init__(self, data: bytes) -> None:
        self._data = data
        self._pos = 0

    def __enter__(self) -> _FakeResponse:
        return self

    def __exit__(self, *_exc: object) -> bool:
        return False

    def read(self, n: int = -1) -> bytes:
        end = self._pos + n if n and n > 0 else len(self._data)
        chunk = self._data[self._pos : end]
        self._pos += len(chunk)
        return chunk


def test_sha256_table_is_populated_for_every_foundation_weight(download_weights) -> None:
    """F-merged-003: the table used to ship EMPTY, making the SHA256 check
    dead code. Every weight in WEIGHTS must now have a pinned hash."""
    missing = set(download_weights.WEIGHTS) - set(download_weights.WEIGHTS_SHA256)
    assert not missing, f"WEIGHTS_SHA256 is missing entries for: {missing}"
    for name, h in download_weights.WEIGHTS_SHA256.items():
        assert len(h) == 64 and all(c in "0123456789abcdef" for c in h), (
            f"{name}: not a sha256 hex digest: {h!r}"
        )


def test_fetch_raises_on_sha_mismatch(download_weights, tmp_path, monkeypatch) -> None:
    """A download whose bytes do not match the pinned SHA256 must raise and
    leave no file behind. Pre-fix (empty table) verification was skipped and
    `fetch()` renamed the corrupt `.part` into place -- no raise."""
    monkeypatch.setattr(
        download_weights.urllib.request,
        "urlopen",
        lambda _url, timeout=0: _FakeResponse(b"corrupted not-the-real-weight bytes"),
    )
    dest = tmp_path / "rmvpe_wrapped.onnx"  # a name that IS in WEIGHTS_SHA256
    assert "rmvpe_wrapped.onnx" in download_weights.WEIGHTS_SHA256

    with pytest.raises(RuntimeError, match="SHA256 mismatch"):
        download_weights.fetch("http://example/x", dest, force=True)
    assert not dest.exists(), "the corrupt .part must not be renamed into place"


def test_fetch_fail_closed_on_missing_hash_entry(download_weights, tmp_path, monkeypatch) -> None:
    """A foundation weight with no SHA256 entry must be a hard error, not a
    silent unverified install -- fail-open -> fail-closed."""
    monkeypatch.setattr(
        download_weights.urllib.request,
        "urlopen",
        lambda _url, timeout=0: _FakeResponse(b"some bytes"),
    )
    dest = tmp_path / "unlisted_weight.onnx"  # deliberately NOT in WEIGHTS_SHA256
    assert "unlisted_weight.onnx" not in download_weights.WEIGHTS_SHA256

    with pytest.raises(RuntimeError, match="no SHA256 entry"):
        download_weights.fetch("http://example/x", dest, force=True)
    assert not dest.exists()


def test_fetch_skip_verify_bypasses_the_gate(download_weights, tmp_path, monkeypatch) -> None:
    """--skip-verify is the explicit, documented escape hatch -- it must
    still install (the gate is fail-closed, not un-bypassable)."""
    monkeypatch.setattr(
        download_weights.urllib.request,
        "urlopen",
        lambda _url, timeout=0: _FakeResponse(b"whatever bytes"),
    )
    dest = tmp_path / "unlisted_weight.onnx"
    download_weights.fetch("http://example/x", dest, force=True, skip_verify=True)
    assert dest.exists()


# ---- cached files are verified too ----


def test_fetch_redownloads_a_cached_file_that_fails_the_hash(
    download_weights, tmp_path, monkeypatch
) -> None:
    """Pre-fix an existing file was trusted as-is ("[skip] already cached"),
    so a truncated or tampered weight survived every re-install."""
    good = b"the real weight bytes"
    monkeypatch.setitem(
        download_weights.WEIGHTS_SHA256, "rmvpe_wrapped.onnx", hashlib.sha256(good).hexdigest()
    )
    monkeypatch.setattr(
        download_weights.urllib.request, "urlopen", lambda _url, timeout=0: _FakeResponse(good)
    )
    dest = tmp_path / "rmvpe_wrapped.onnx"
    dest.write_bytes(b"truncated")

    download_weights.fetch("http://example/x", dest, force=False)

    assert dest.read_bytes() == good


def test_fetch_keeps_a_cached_file_that_passes_the_hash(
    download_weights, tmp_path, monkeypatch
) -> None:
    good = b"the real weight bytes"
    monkeypatch.setitem(
        download_weights.WEIGHTS_SHA256, "rmvpe_wrapped.onnx", hashlib.sha256(good).hexdigest()
    )

    def no_network(*_a: object, **_k: object) -> None:
        raise AssertionError("a verified cached file must not be downloaded again")

    monkeypatch.setattr(download_weights.urllib.request, "urlopen", no_network)
    dest = tmp_path / "rmvpe_wrapped.onnx"
    dest.write_bytes(good)

    download_weights.fetch("http://example/x", dest, force=False)

    assert dest.read_bytes() == good


class _BrokenResponse(_FakeResponse):
    def read(self, n: int = -1) -> bytes:
        if self._pos:
            raise OSError("connection reset")
        return super().read(4)


def test_fetch_removes_the_partial_file_when_the_download_fails(
    download_weights, tmp_path, monkeypatch
) -> None:
    """Pre-fix a network error mid-download left <name>.part behind."""
    monkeypatch.setattr(
        download_weights.urllib.request,
        "urlopen",
        lambda _url, timeout=0: _BrokenResponse(b"partial bytes"),
    )
    dest = tmp_path / "models" / "rmvpe_wrapped.onnx"

    with pytest.raises(OSError, match="connection reset"):
        download_weights.fetch("http://example/x", dest, force=True)

    assert list(dest.parent.iterdir()) == []


# ---- the sample voice ----


@pytest.fixture
def voice_env(download_weights, tmp_path, monkeypatch):
    """install_voice() with a fake download and a fake converter.

    Yields the cache directory and a dict that counts the converter calls."""
    data = b"the real checkpoint"
    seen = {"converted": 0}

    def fake_convert(pth: Path, out: Path) -> Path:
        assert pth.read_bytes() == data, "only a verified download may be converted"
        seen["converted"] += 1
        out.write_bytes(b"onnx")
        return out

    def fake_validate(path: Path) -> None:
        if path.read_bytes() != b"onnx":
            raise RuntimeError("not a model")

    from woys import convert

    monkeypatch.setattr(convert, "convert_pth_to_onnx", fake_convert)
    monkeypatch.setattr(convert, "_validate_onnx_loads", fake_validate)
    monkeypatch.setattr(download_weights, "CACHE", tmp_path / "models")
    monkeypatch.setattr(download_weights, "VOICE_SHA256", hashlib.sha256(data).hexdigest())
    monkeypatch.setattr(
        download_weights.urllib.request, "urlopen", lambda _url, timeout=0: _FakeResponse(data)
    )
    return tmp_path / "models", seen


def test_voice_url_is_pinned_to_a_commit(download_weights) -> None:
    rev = download_weights.VOICE_REVISION
    assert len(rev) == 40 and all(c in "0123456789abcdef" for c in rev)
    assert f"/resolve/{rev}/" in download_weights.VOICE_URL
    assert len(download_weights.VOICE_SHA256) == 64


def test_voice_is_downloaded_converted_and_leaves_no_scratch(download_weights, voice_env) -> None:
    models, seen = voice_env
    download_weights.install_voice(force=False)
    assert [p.name for p in models.iterdir()] == [download_weights.VOICE_NAME]
    assert seen["converted"] == 1


def test_voice_with_a_wrong_hash_is_never_converted(
    download_weights, voice_env, monkeypatch
) -> None:
    models, seen = voice_env
    monkeypatch.setattr(download_weights, "VOICE_SHA256", "0" * 64)
    with pytest.raises(RuntimeError, match="SHA256 mismatch"):
        download_weights.install_voice(force=False)
    assert seen["converted"] == 0
    assert list(models.iterdir()) == []


def test_cached_voice_is_kept_and_a_broken_one_is_made_again(download_weights, voice_env) -> None:
    models, seen = voice_env
    models.mkdir()
    voice = models / download_weights.VOICE_NAME
    voice.write_bytes(b"onnx")
    download_weights.install_voice(force=False)
    assert seen["converted"] == 0

    voice.write_bytes(b"truncated")
    download_weights.install_voice(force=False)
    assert seen["converted"] == 1
    assert voice.read_bytes() == b"onnx"


def test_old_sample_voice_stays_and_the_user_is_told(download_weights, voice_env, capsys) -> None:
    models, _ = voice_env
    models.mkdir()
    old = models / download_weights.OLD_VOICE_NAME
    old.write_bytes(b"old voice")
    download_weights.install_voice(force=False)
    assert old.read_bytes() == b"old voice"
    assert "woys models use amitaro_v2_16k" in capsys.readouterr().out


def test_default_voice_falls_back_to_the_old_one_only_when_the_new_is_missing(
    tmp_path: Path,
) -> None:
    from audio.engine_config import OLD_SAMPLE_VOICE, SAMPLE_VOICE, default_rvc_model

    new, old = tmp_path / SAMPLE_VOICE, tmp_path / OLD_SAMPLE_VOICE
    assert default_rvc_model(tmp_path) == new
    old.write_bytes(b"x")
    assert default_rvc_model(tmp_path) == old
    new.write_bytes(b"x")
    assert default_rvc_model(tmp_path) == new
