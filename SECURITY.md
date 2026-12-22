# Security policy

woys is maintained on a best-effort basis. This file explains how to report
a security issue without making it public first.

## Supported versions

Only the latest release tag is supported. Older tags receive no
backports; upgrade to latest before reporting.

## Reporting a vulnerability

Use GitHub's private report form: open the
[Security tab](https://github.com/alirexha/woys/security) and choose
**Report a vulnerability**. Only the maintainer sees the report. Please do
**not** open a normal issue for a security finding, because that makes it
public before there is a fix.

What helps:

- The affected woys version (`woys --version`).
- A clear repro path or proof-of-concept.
- Your assessment of impact (privilege escalation, audio-capture
  bypass, model-download MITM, sudoers misuse, etc.).

## Response window

Best-effort acknowledgement within **7 days**. This is a single-
maintainer alpha; longer turnaround during busy stretches or
hardware-gated investigations is possible. If you don't hear back in
14 days, a polite follow-up in the same report is welcome.

## What this project doesn't offer

- **No PGP key / signed channel.** The private report form on GitHub is the
  only path.
- **No bug bounty.** Acknowledgement and credit in the relevant
  `CHANGELOG.md` entry is the extent of recognition the project can
  offer.
- **No published embargo timeline.** Coordinated disclosure is
  welcome on a case-by-case basis; the timeline depends on the issue
  and the complexity of the fix.

## Scope

**In scope** — original work under this repo:

- `src/woys/`, `src/audio/`, `src/tui/`
- `bin/`, `pkg/`, `scripts/`
- `install.sh`, `uninstall.sh`
- The systemd user units (`pkg/woys-mic.service`, the generated
  `woys-chain.service`).
- Sudoers config snippets documented in `docs/22-gpu-clock-lock.md`.

**Out of scope** — report upstream instead:

- `src/server/` is vendored from w-okada/voice-changer (MIT) — file
  there: <https://github.com/w-okada/voice-changer>.
- Third-party dependency vulnerabilities (onnxruntime, torch, etc.)
  go to the dep's own tracker; this project will coordinate pin
  updates once upstream patches.
