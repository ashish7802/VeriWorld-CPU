"""Adversarial and property-based tests for the SQLite bi-temporal ledger."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import numpy as np
import pytest

from veriworld.integrity import ZeroEvasionError
from veriworld.ledger import Ledger, pack_grid, unpack_grid


def test_randomized_2000_grids_lossless_roundtrip() -> None:
    """Property check: 2,000 random 64x64 uint8 (0-15) grids round-trip in 2,048 bytes."""
    rng = np.random.default_rng(20261206)
    for _ in range(2000):
        grid = rng.integers(0, 16, size=(64, 64), dtype=np.uint8)
        blob = pack_grid(grid)
        assert len(blob) == 2048
        assert np.array_equal(grid, unpack_grid(blob))


def test_blob_and_grid_corruption_rejected(tmp_path: Path) -> None:
    """Truncated/oversized blobs, invalid palette/shape/dtype, duplicate step, and bad FK fail."""
    with pytest.raises(ValueError, match="2048"):
        unpack_grid(b"\x00" * 2047)
    with pytest.raises(ValueError, match="2048"):
        unpack_grid(b"\x00" * 2049)

    with pytest.raises(ZeroEvasionError):
        pack_grid(np.full((64, 64), 16, dtype=np.uint8))
    with pytest.raises(ZeroEvasionError):
        pack_grid(np.zeros((64, 64), dtype=np.int32))
    with pytest.raises(ZeroEvasionError):
        pack_grid(np.zeros((64, 60), dtype=np.uint8))

    db_path = tmp_path / "events.sqlite"
    with Ledger(db_path) as ledger:
        rid = ledger.create_regime(valid_from_step=0, sprite_signature="sig")
        g0 = np.zeros((64, 64), dtype=np.uint8)
        g1 = np.ones((64, 64), dtype=np.uint8)

        # Mismatching prediction -> exact_match=0 and pred_sha256 != actual_sha256.
        ledger.append_event(
            step_idx=1,
            regime_id=rid,
            level_idx=0,
            action_id=1,
            prev_grid=g0,
            pred_grid=g0,
            next_grid=g1,
            animation_count=1,
            is_first_seen=True,
            done_flag=False,
        )
        row = ledger.connection.execute(
            "SELECT pred_sha256, actual_sha256, exact_match FROM events WHERE step_idx = 1"
        ).fetchone()
        assert row["pred_sha256"] != row["actual_sha256"]
        assert row["exact_match"] == 0

        # Duplicate step_idx must be rejected by PRIMARY KEY.
        with pytest.raises(sqlite3.IntegrityError):
            ledger.append_event(
                step_idx=1,
                regime_id=rid,
                level_idx=0,
                action_id=1,
                prev_grid=g0,
                pred_grid=g0,
                next_grid=g1,
                animation_count=1,
                is_first_seen=False,
                done_flag=False,
            )

        # Invalid foreign key regime_id must be rejected.
        with pytest.raises(sqlite3.IntegrityError):
            ledger.append_event(
                step_idx=2,
                regime_id=9999,
                level_idx=0,
                action_id=1,
                prev_grid=g0,
                pred_grid=g0,
                next_grid=g0,
                animation_count=1,
                is_first_seen=True,
                done_flag=False,
            )

        # Direct SQL blob length CHECK constraint rejects 2047-byte blobs.
        with pytest.raises(sqlite3.IntegrityError):
            ledger.connection.execute(
                """
                INSERT INTO events (
                    step_idx, regime_id, level_idx, action_id,
                    prev_grid_4bit, pred_grid_4bit, next_grid_4bit,
                    anim_frame_count, pred_sha256, actual_sha256,
                    exact_match, is_first_seen, done_flag
                ) VALUES (3, ?, 0, 1, ?, ?, ?, 1, 'a', 'b', 0, 1, 0)
                """,
                (rid, b"\x00" * 2047, b"\x00" * 2048, b"\x00" * 2048),
            )


def test_concurrent_wal_reader_and_writer(tmp_path: Path) -> None:
    """Trusted writer appends under WAL while separate read-only connection reads safely."""
    db_path = tmp_path / "wal.sqlite"
    with Ledger(db_path) as writer:
        rid = writer.create_regime(valid_from_step=0, sprite_signature="wal_test")
        g = np.zeros((64, 64), dtype=np.uint8)
        writer.append_event(
            step_idx=1,
            regime_id=rid,
            level_idx=0,
            action_id=1,
            prev_grid=g,
            pred_grid=g,
            next_grid=g,
            animation_count=1,
            is_first_seen=True,
            done_flag=False,
        )

        reader = Ledger.connect_readonly(db_path)
        try:
            assert reader.execute("SELECT COUNT(*) FROM events").fetchone()[0] == 1
            writer.append_event(
                step_idx=2,
                regime_id=rid,
                level_idx=0,
                action_id=2,
                prev_grid=g,
                pred_grid=g,
                next_grid=g,
                animation_count=1,
                is_first_seen=True,
                done_flag=False,
            )
            assert reader.execute("SELECT COUNT(*) FROM events").fetchone()[0] == 2
            with pytest.raises(sqlite3.OperationalError):
                reader.execute("DELETE FROM events")
        finally:
            reader.close()
