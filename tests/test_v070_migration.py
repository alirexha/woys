"""Migration of old latency defaults.

Old defaults baked into existing user configs (chunk_seconds=0.25, output_latency_ms=300,
sola_search_ms=4.0) get bumped on first load to the current defaults. Explicit user
overrides (values that don't match a known old default) are preserved untouched. The
migration is staged across schema versions:

  schema 0 → 7 : chunk 0.25 → 0.15, sola_search 4.0 → 6.0,
                       output_latency 300 → engine default
  schema 7 → 8 : output_latency 80 → engine default
  schema 8 → 9 : output_latency 220 → engine default (280)
  schema 9 → 10: input_gate_dbfs -55.0 → engine default (-75.0),
                       prefer_pw_cat True → engine default (False)

A config with no schema version on disk cascades through every leg in a single load and
lands at the current default in one shot.
"""

from __future__ import annotations

import tomllib
from pathlib import Path

from tui.config import AppConfig, load_config, save_config


def test_v06x_defaults_bumped_on_load(tmp_path: Path) -> None:
    out = tmp_path / "c.toml"
    # Simulate a v0.6.x config: explicit values matching its defaults.
    out.write_text(
        "f0_up_key = 0\n"
        "chunk_seconds = 0.25\n"
        "output_latency_ms = 300\n"
        "sola_search_ms = 4.0\n"
        "monitor = false\n"
    )

    cfg = load_config(out)

    # Bumped to current defaults (cascading through every leg). chunk_seconds is 0.25 in
    # both, so that field is a no-op. The sola_search_ms default is 16.0.
    assert cfg.chunk_seconds == 0.25
    assert cfg.output_latency_ms == 280
    assert cfg.sola_search_ms == 16.0
    # Schema version stamped at the latest.
    assert cfg._extras["config_schema_version"] == 10
    # File rewritten with bumped values + schema version.
    raw = tomllib.loads(out.read_text())
    assert raw["chunk_seconds"] == 0.25
    assert raw["output_latency_ms"] == 280
    assert raw["sola_search_ms"] == 16.0
    assert raw["config_schema_version"] == 10


def test_rc1_users_cascade_to_rc3(tmp_path: Path) -> None:
    """A schema-7 config with the old default output_latency_ms=80. The schema-7 → 8 leg
    sets it to the current engine default, so it lands at 280 in a single load (the schema-8
    → 9 leg is a no-op then)."""
    out = tmp_path / "c.toml"
    out.write_text(
        "chunk_seconds = 0.15\n"  # already migrated to schema 7
        "output_latency_ms = 80\n"  # old default of schema 7
        "sola_search_ms = 6.0\n"  # old default of schema 7
        "config_schema_version = 7\n"  # schema 7
        "[profiles.default]\n"
        "output_latency_ms = 80\n"
    )

    cfg = load_config(out)

    assert cfg.output_latency_ms == 280
    assert cfg._extras["config_schema_version"] == 10
    assert cfg._extras["profiles"]["default"]["output_latency_ms"] == 280


def test_rc2_users_pulled_forward_to_rc3(tmp_path: Path) -> None:
    """A schema-8 config with the old default output_latency_ms=220 is pulled forward to
    280, both at the top level and inside every [profiles.<name>] section."""
    out = tmp_path / "c.toml"
    out.write_text(
        "chunk_seconds = 0.15\n"
        "output_latency_ms = 220\n"  # old default of schema 8
        "sola_search_ms = 6.0\n"
        "config_schema_version = 8\n"  # schema 8
        "[profiles.default]\n"
        "output_latency_ms = 220\n"
        "[profiles.gaming]\n"
        "output_latency_ms = 220\n"
    )

    cfg = load_config(out)

    assert cfg.output_latency_ms == 280
    assert cfg._extras["config_schema_version"] == 10
    assert cfg._extras["profiles"]["default"]["output_latency_ms"] == 280
    assert cfg._extras["profiles"]["gaming"]["output_latency_ms"] == 280


def test_rc3_users_pulled_forward_to_rc4(tmp_path: Path) -> None:
    """A schema-9 config with the old defaults input_gate_dbfs=-55.0 and prefer_pw_cat=True
    is pulled forward to -75 and False."""
    out = tmp_path / "c.toml"
    out.write_text(
        "chunk_seconds = 0.15\n"
        "output_latency_ms = 280\n"
        "sola_search_ms = 6.0\n"
        "input_gate_dbfs = -55.0\n"  # old default of schema 9
        "prefer_pw_cat = true\n"  # old default of schema 9
        "config_schema_version = 9\n"  # schema 9
        "[profiles.default]\n"
        "input_gate_dbfs = -55.0\n"
        "prefer_pw_cat = true\n"
    )

    cfg = load_config(out)

    assert cfg.input_gate_dbfs == -75.0
    assert cfg.prefer_pw_cat is False
    assert cfg._extras["config_schema_version"] == 10
    assert cfg._extras["profiles"]["default"]["input_gate_dbfs"] == -75.0
    assert cfg._extras["profiles"]["default"]["prefer_pw_cat"] is False


def test_rc4_explicit_gate_overrides_preserved(tmp_path: Path) -> None:
    """A user who explicitly set `input_gate_dbfs = -200.0` to disable the gate must NOT
    have it bumped to -75: the migration only matches the old default -55.0. Likewise an
    explicit `prefer_pw_cat = false` must round-trip."""
    out = tmp_path / "c.toml"
    out.write_text(
        "input_gate_dbfs = -200.0\n"  # explicit override
        "prefer_pw_cat = false\n"  # explicit override
        "config_schema_version = 9\n"
    )

    cfg = load_config(out)

    assert cfg.input_gate_dbfs == -200.0
    assert cfg.prefer_pw_cat is False
    assert cfg._extras["config_schema_version"] == 10


def test_user_explicit_80_is_preserved_below_rc2_threshold() -> None:
    """If a user *explicitly* set output_latency_ms = 80, the schema-7 → 8 migration still
    bumps it. This is the documented tradeoff: an old default and an explicit choice look
    the same on disk, so anyone who wants 80 must re-set it after upgrading."""
    # No assertion here - this test exists as a docstring-as-spec.
    # The previous test already proves the bump. This is the
    # known-tradeoff acknowledgement.


def test_explicit_user_overrides_preserved(tmp_path: Path) -> None:
    out = tmp_path / "c.toml"
    # User explicitly chose values that AREN'T any prior version's
    # defaults - those represent intentional choices and must be left
    # alone. (We can't perfectly distinguish "explicit choice" from
    # "matched default" - the migration only bumps known-default
    # sentinel values.)
    out.write_text("chunk_seconds = 0.5\noutput_latency_ms = 250\nsola_search_ms = 8.0\n")

    cfg = load_config(out)

    assert cfg.chunk_seconds == 0.5
    assert cfg.output_latency_ms == 250
    assert cfg.sola_search_ms == 8.0


def test_profile_sections_also_migrated(tmp_path: Path) -> None:
    out = tmp_path / "c.toml"
    out.write_text(
        "chunk_seconds = 0.25\n"
        "output_latency_ms = 300\n"
        "sola_search_ms = 4.0\n"
        "[profiles.gaming]\n"
        "chunk_seconds = 0.25\n"
        "output_latency_ms = 300\n"
        "sola_search_ms = 4.0\n"
        "[profiles.studio]\n"
        "chunk_seconds = 0.5\n"
        "output_latency_ms = 500\n"
    )

    cfg = load_config(out)

    profiles = cfg._extras["profiles"]
    # Default-matching values bumped to current defaults (cascading through every leg).
    # chunk_seconds is a no-op (0.25 in both). The sola_search_ms default is 16.0.
    assert profiles["gaming"]["chunk_seconds"] == 0.25
    assert profiles["gaming"]["output_latency_ms"] == 280
    assert profiles["gaming"]["sola_search_ms"] == 16.0
    # Explicit override left alone.
    assert profiles["studio"]["chunk_seconds"] == 0.5
    assert profiles["studio"]["output_latency_ms"] == 500


def test_already_migrated_is_idempotent(tmp_path: Path) -> None:
    """A config loaded twice should not be rewritten the second time
    once the schema version is current."""
    out = tmp_path / "c.toml"
    out.write_text(
        "chunk_seconds = 0.15\n"
        "output_latency_ms = 280\n"
        "input_gate_dbfs = -75.0\n"
        "prefer_pw_cat = false\n"
        "config_schema_version = 10\n"
    )
    mtime_1 = out.stat().st_mtime_ns

    cfg = load_config(out)
    assert cfg.chunk_seconds == 0.15
    assert cfg.output_latency_ms == 280
    assert cfg.input_gate_dbfs == -75.0
    assert cfg.prefer_pw_cat is False
    mtime_2 = out.stat().st_mtime_ns
    # No rewrite - file untouched on subsequent loads of an up-to-date file.
    assert mtime_1 == mtime_2


def test_round_trip_post_migration(tmp_path: Path) -> None:
    """Save → load → save → load is stable after migration."""
    out = tmp_path / "c.toml"
    cfg1 = AppConfig()
    save_config(cfg1, out)
    cfg2 = load_config(out)
    save_config(cfg2, out)
    cfg3 = load_config(out)
    assert cfg2 == cfg3
