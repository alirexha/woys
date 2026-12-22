"""Download the foundation weights and the sample voice into the user cache.

Run: `~/.local/share/woys/venv/bin/python scripts/download_weights.py [--force]`

Pulls (idempotent unless --force):
  - rmvpe_wrapped.onnx   - f0 detector (waveform-input variant; matches
                           upstream's RMVPEOnnxPitchExtractor contract:
                           inputs `waveform`, `threshold`; output `pitchf`)
  - contentvec-f.onnx    - ONNX content encoder
  - vctk_p226_v2_40k.onnx - the sample voice. Published as a .pth checkpoint,
                           so it is converted here with `woys convert`'s
                           code (that is why this needs the woys venv)

Destination: ~/.local/share/woys/models/

Note on the rmvpe variant: the engine's session contract expects the
**wrapped** rmvpe (waveform → pitchf), not the bare mel-input variant
(`lj1995/VoiceConversionWebUI/rmvpe.onnx`). The wok000/weights_gpl URL
below is the wrapped graph upstream uses; switching downloaders without
this distinction would cause `_make_session` to bind a `waveform` input
to a `[1, 128, time]` mel tensor, which fails.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import sys
import tempfile
import urllib.request
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
CACHE = Path.home() / ".local" / "share" / "woys" / "models"

# these URLs use the moving ref `resolve/main`.
# The load-bearing integrity protection is now `WEIGHTS_SHA256` below, which
# is populated and fail-closed -- if `main` ever serves bytes that differ
# from the pinned hash (tampering, or a legitimate upstream re-publish),
# `fetch()` raises and the file is rejected, so the moving ref is no longer
# a silent integrity hole. Pinning each URL to a literal commit SHA as
# defence-in-depth is a documented residual: it needs a known-good revision
# string for the wok000/* repos that cannot be obtained offline without
# fabricating it.
WEIGHTS: dict[str, str] = {
    "rmvpe_wrapped.onnx": (
        "https://huggingface.co/wok000/weights_gpl/resolve/main/rmvpe/rmvpe_20231006.onnx"
    ),
    "contentvec-f.onnx": (
        "https://huggingface.co/wok000/weights_gpl/resolve/main/content-vec/contentvec-f.onnx"
    ),
}

# SHA-256 integrity table. this used to ship
# empty, so `if expected` was always falsy and verification was dead code --
# `install.sh` ran the unverified download on every fresh install. It is now
# populated and the gate is **fail-closed**: a foundation weight with no
# entry here is a hard error in `fetch()` (see below), not a silent pass.
#
# Hashes computed from the dev machine's known-good copies (the same files
# that passed the Phase 7 listening test on real hardware). When
# upstream legitimately re-publishes a weight, a maintainer must re-run
# `python scripts/download_weights.py --print-hashes` and bump the entry --
# that is the correct trade for integrity.
WEIGHTS_SHA256: dict[str, str] = {
    "rmvpe_wrapped.onnx": "84f0586308e36157f75b77c8591bf636d6719c0c4ba95f8faf3df479e7566219",
    "contentvec-f.onnx": "4b31ed3d95a568fab7952de923ff7f7d3d17128ea6fce69f665509d24c3156db",
}

# The sample voice (decision 0014): speaker p226 of the VCTK corpus, trained
# and published by Nekochu under Apache-2.0. The revision is a fixed commit and
# the hash is that of the .pth. The .onnx made from it has no pinned hash: its
# bytes depend on the torch and onnx versions that export it.
VOICE_NAME = "vctk_p226_v2_40k.onnx"
VOICE_REPO = "Nekochu/RVC-VCTK_Voice-sample"
VOICE_REVISION = "005c2f948ee9dafd7e3aa7f261b4c3a24beebeef"
VOICE_URL = (
    f"https://huggingface.co/{VOICE_REPO}/resolve/{VOICE_REVISION}/M/p226/rmvpe/Mp226rmvpe.pth"
)
VOICE_SHA256 = "0a1d55e17cf08c922596710e58a0862cb54c8ea2ab037a5fc1f85c5f08ab4b18"
OLD_VOICE_NAME = "amitaro_v2_16k.onnx"


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch(
    url: str, dest: Path, force: bool, *, skip_verify: bool = False, sha256: str | None = None
) -> None:
    """Download `url` to `dest` and check it against `sha256`, or against the
    entry for `dest.name` in WEIGHTS_SHA256 when no hash is given."""
    expected = sha256 or WEIGHTS_SHA256.get(dest.name)
    if dest.exists() and not force:
        # A cached copy gets the same hash check as a fresh download: it
        # may predate the SHA table, come from the vcclient-cachy
        # migration or a hand copy, or be truncated on disk.
        size_mb = dest.stat().st_size / (1024 * 1024)
        if skip_verify or expected is None or _sha256(dest) == expected:
            print(f"  [skip] {dest.name}  ({size_mb:.1f} MiB) - already cached")
            return
        print(f"  [bad ] {dest.name}  ({size_mb:.1f} MiB) - cached copy fails SHA256, re-fetching")
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    print(f"  [get ] {dest.name}  ← {url}")
    try:
        with urllib.request.urlopen(url, timeout=60) as r, open(tmp, "wb") as f:
            chunk = 1 << 16
            while True:
                data = r.read(chunk)
                if not data:
                    break
                f.write(data)
    except BaseException:
        # Network error, full disk or Ctrl-C: don't leave a partial file.
        tmp.unlink(missing_ok=True)
        raise
    # fail-closed. A known foundation weight
    # with no SHA256 entry is a hard error -- never a silent unverified pass
    # (the pre-fix `if expected and ...` skipped verification whenever the
    # table lacked an entry, which it always did).
    if not skip_verify:
        if expected is None:
            tmp.unlink(missing_ok=True)
            raise RuntimeError(
                f"no SHA256 entry for {dest.name} in WEIGHTS_SHA256 - refusing to "
                f"install an unverified foundation weight. Add its hash (run "
                f"`python scripts/download_weights.py --print-hashes` against a "
                f"known-good copy) or pass --skip-verify if you explicitly trust "
                f"the source."
            )
        actual = _sha256(tmp)
        if actual != expected:
            tmp.unlink(missing_ok=True)
            raise RuntimeError(
                f"SHA256 mismatch for {dest.name}:\n"
                f"  expected {expected}\n"
                f"  actual   {actual}\n"
                f"Re-download or pass --skip-verify if you trust the source."
            )
    tmp.rename(dest)
    size_mb = dest.stat().st_size / (1024 * 1024)
    print(f"  [done] {dest.name}  ({size_mb:.1f} MiB)")


def install_voice(force: bool, *, skip_verify: bool = False) -> None:
    """Put the sample voice into CACHE: download the .pth, check its hash,
    convert it to .onnx.

    Work happens in a temporary directory next to the target and the finished
    file is renamed into place, so an interrupted run leaves no half-written
    voice behind. A cached voice that does not load is made again.
    """
    if importlib.util.find_spec("torch") is None:
        raise SystemExit(
            f"The sample voice needs torch to convert it, and {sys.executable} has none.\n"
            f"Run this script with ~/.local/share/woys/venv/bin/python (install.sh makes it)."
        )
    # The repo's own source, so a checkout works whatever the venv has.
    sys.path.insert(0, str(REPO / "src"))
    try:
        from woys.convert import _validate_onnx_loads, convert_pth_to_onnx
    finally:
        sys.path.remove(str(REPO / "src"))

    dest = CACHE / VOICE_NAME
    if dest.exists() and not force:
        size_mb = dest.stat().st_size / (1024 * 1024)
        try:
            _validate_onnx_loads(dest)
        except ImportError:
            raise
        except Exception as e:
            print(
                f"  [bad ] {dest.name}  ({size_mb:.1f} MiB) - does not load, making it again: {e}"
            )
        else:
            print(f"  [skip] {dest.name}  ({size_mb:.1f} MiB) - already cached")
            return
    CACHE.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".sample-voice-", dir=CACHE) as work:
        pth = Path(work) / VOICE_URL.rsplit("/", 1)[1]
        fetch(VOICE_URL, pth, force=True, skip_verify=skip_verify, sha256=VOICE_SHA256)
        convert_pth_to_onnx(pth, Path(work) / VOICE_NAME).replace(dest)
    print(f"  [done] {dest.name}  ({dest.stat().st_size / (1024 * 1024):.1f} MiB)")
    if (CACHE / OLD_VOICE_NAME).exists():
        print(
            f"  [note] The default voice is now {dest.stem}. Your old one stays where it is:\n"
            f"         a config.toml that names it still uses it, and\n"
            f"         `woys models use {Path(OLD_VOICE_NAME).stem}` brings it back. Its terms\n"
            f"         allow use in VCClient only, see docs/MODELS.md."
        )


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--force", action="store_true", help="re-download even if cached")
    p.add_argument(
        "--skip-verify",
        action="store_true",
        help="skip SHA256 integrity check (use only if upstream rehashed legitimately)",
    )
    p.add_argument(
        "--print-hashes",
        action="store_true",
        help="print SHA256 of each cached weight (for regenerating WEIGHTS_SHA256)",
    )
    args = p.parse_args(argv)
    if args.print_hashes:
        print(f"weights cache: {CACHE}")
        for name in WEIGHTS:
            path = CACHE / name
            if path.exists():
                print(f'    "{name}": "{_sha256(path)}",')
            else:
                print(f"  # {name}: missing", file=sys.stderr)
        return 0
    print(f"weights cache: {CACHE}")
    for name, url in WEIGHTS.items():
        fetch(url, CACHE / name, force=args.force, skip_verify=args.skip_verify)
    install_voice(force=args.force, skip_verify=args.skip_verify)
    print("ok.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
