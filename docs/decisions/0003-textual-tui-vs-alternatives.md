# 0003: Textual for the terminal interface

Status: accepted

## Decision

The interface in `src/tui/` uses [Textual](https://textual.textualize.io/). The
`woys` commands and a Unix socket control the engine without it.

## Why

- It is asyncio-based and pure Python, so it installs with everything else.
- Level meter, live numbers, themes and mouse support need little code.
- It runs in any terminal, also over SSH and in `tmux`.

## Alternatives

- **curses:** all of the above would be custom code.
- **Qt or GTK:** a large dependency, and it needs a display server.
- **No interface:** the commands are enough for some users, but there would be no
  live level meter or numbers.

## Cost

Textual changes its API between releases, so updates sometimes need small fixes.

## What would change this

A rewrite of Textual that costs as much as a change to something else.
