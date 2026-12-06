"""Tests for the append-only bi-temporal SQLite ledger and read-only isolation."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import numpy as np
import pytest

from veriworld.ledger import PACKED_GRID_BYTES, Ledger, pack_grid, unpack_grid


def test_pack_unpack_lossless_roundtrip() -> None:
    """Every 64x64 uint8 (0-15) grid packs into 2,048 bytes and unpacks losslessly."""
    rng = np.random.default_rng(42)
    grid = rng.integers(0, 16, size=(64, 64), dtype=np.uint8)

    blob = pack_grid(grid)
    assert isinstance(blob, bytes)
    assert len(blob) == PACKED_GRID_BYTES == 2048

    restored = unpack_grid(blob)
    assert restored.shape == (64, 64)
    assert restored.dtype == np.uint8
    assert np.array_equal(grid, restored)


def test_ledger_readonly_rejects_writes(tmp_path: Path) -> None:
    """A mode=ro + query_only connection must reject any write with OperationalError."""
    db_path = tmp_path / "events.sqlite"
    with Ledger(db_path) as ledger:
        regime_id = ledger.create_regime(valid_from_step=0, sprite_signature="sig_0")
        grid = np.zeros((64, 64), dtype=np.uint8)
        ledger.append_event(
            step_idx=1,
            regime_id=regime_id,
            level_idx=0,
            action_id=1,
            prev_grid=grid,
            pred_grid=grid,
            next_grid=grid,
            animation_count=1,
            is_first_seen=True,
            done_flag=False,
        )

    ro_conn = Ledger.connect_readonly(db_path)
    try:
        rows = ro_conn.execute("SELECT step_idx, exact_match FROM events").fetchall()
        assert len(rows) == 1
        assert rows[0]["step_idx"] == 1
        assert rows[0]["exact_match"] == 1

        with pytest.raises(sqlite3.OperationalError):
            ro_conn.execute(
                "INSERT INTO regimes (valid_from_step, sprite_signature, created_at_utc) "
                "VALUES (99, 'tamper', '2026-01-01T00:00:00Z')"
            )

        with pytest.raises(sqlite3.OperationalError):
            ro_conn.execute("DELETE FROM events WHERE step_idx = 1")
    finally:
        ro_conn.close()


def test_ledger_append_only_and_constraints(tmp_path: Path) -> None:
    """Ledger enforces WAL mode, append-only events, and exact_replay_acc = 1.0."""
    db_path = tmp_path / "events.sqlite"
    with Ledger(db_path) as ledger:
        mode = ledger.connection.execute("PRAGMA journal_mode;").fetchone()[0]
        assert str(mode).lower() == "wal"

        regime_id = ledger.create_regime(valid_from_step=0, sprite_signature="sig_a")
        grid_a = np.full((64, 64), 3, dtype=np.uint8)
        grid_b = np.full((64, 64), 7, dtype=np.uint8)

        ledger.append_event(
            step_idx=1,
            regime_id=regime_id,
            level_idx=0,
            action_id=2,
            prev_grid=grid_a,
            pred_grid=grid_a,
            next_grid=grid_b,
            animation_count=2,
            is_first_seen=True,
            done_flag=False,
        )

        # Append-only triggers block UPDATE and DELETE even on the writer connection.
        with pytest.raises(sqlite3.DatabaseError, match="append-only"):
            ledger.connection.execute("UPDATE events SET exact_match = 1 WHERE step_idx = 1")
        with pytest.raises(sqlite3.DatabaseError, match="append-only"):
            ledger.connection.execute("DELETE FROM events WHERE step_idx = 1")

        # rule_versions constrains exact_replay_acc to 1.0.
        with pytest.raises(sqlite3.IntegrityError):
            ledger.record_rule_version(
                regime_id=regime_id,
                source_code="def step(g, a): return g",
                ast_nodes=10,
                exact_replay_acc=0.95,
                off_log_acc=0.80,
                created_step=1,
            )

        version_id = ledger.record_rule_version(
            regime_id=regime_id,
            source_code="def step(g, a): return g",
            ast_nodes=10,
            exact_replay_acc=1.0,
            off_log_acc=0.80,
            created_step=1,
        )
        assert version_id >= 1


def test_ledger_schema_matches_manual(tmp_path: Path) -> None:
    """Verify regimes, rule_versions, and events tables contain all manual-required columns."""
    db_path = tmp_path / "schema.sqlite"
    with Ledger(db_path) as ledger:
        conn = ledger.connection

        def cols(table: str) -> set[str]:
            return {row["name"] for row in conn.execute(f"PRAGMA table_info({table})").fetchall()}

        assert {
            "regime_id",
            "parent_regime_id",
            "valid_from_step",
            "valid_to_step",
            "sprite_signature",
            "drift_llr",
            "created_at_utc",
        }.issubset(cols("regimes"))

        assert {
            "version_id",
            "regime_id",
            "code_sha256",
            "source_code",
            "ast_nodes",
            "exact_replay_acc",
            "off_log_acc",
            "created_step",
        }.issubset(cols("rule_versions"))

        events_info = {
            row["name"]: row for row in conn.execute("PRAGMA table_info(events)").fetchall()
        }
        assert {
            "step_idx",
            "regime_id",
            "level_idx",
            "action_id",
            "click_x",
            "click_y",
            "prev_grid_4bit",
            "pred_grid_4bit",
            "next_grid_4bit",
            "anim_frame_count",
            "pred_sha256",
            "actual_sha256",
            "exact_match",
            "is_first_seen",
            "done_flag",
        } == set(events_info.keys())
        assert events_info["step_idx"]["pk"] == 1
        assert events_info["step_idx"]["type"].upper() == "INTEGER"
