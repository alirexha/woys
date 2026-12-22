# 0005: TOML for config files

Status: accepted

## Decision

`config.toml` and shared voice profiles are TOML. Pickle is only read when
`woys convert` imports a `.pth` file, and unsafe loading needs an explicit flag.

## Why

- Python 3.11 reads TOML without a dependency; `tomli_w` writes it.
- It allows comments and tables.
- woys keeps keys it does not know when it saves the file, so a setting from another
  version is not lost.

## Alternatives

- **JSON:** no comments.
- **YAML:** easy to load unsafely, and one more dependency.
- **INI:** no nested tables.
- **Pickle:** runs code when it loads.

## Cost

Deeply nested data is awkward in TOML, so the config stays flat.

## What would change this

A config that needs more than two levels.
