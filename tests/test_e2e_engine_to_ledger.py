"""End-to-end Engine-to-Ledger integration test (WP8)."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import numpy as np
import pytest

from veriworld.env_bridge import EngineBridge
from veriworld.ledger import Ledger, hash_grid, unpack_grid


def test_e2e_headless_engine_to_readonly_ledger(tmp_path: Path) -> None:
    """Prove the complete 15-step data path from real headless ls20 to append-only RO SQLite."""
    if not Path("environment_files/ls20").exists():
        pytest.skip("ls20 not cached in environment_files/ (expected in CI).")

    db_path = tmp_path / "e2e_events.sqlite"

    # 1-11. Initialize headless env, reset, create ledger, validate pred, step, persist, close.
    with Ledger(db_path) as ledger:
        regime_id = ledger.create_regime(valid_from_step=0, sprite_signature="e2e:ls20")
        bridge = EngineBridge("ls20", offline=True, ledger=ledger, regime_id=regime_id)
        init_rec = bridge.reset()
        assert init_rec.settled_grid.shape == (64, 64)
        assert init_rec.settled_grid.dtype == np.uint8
        assert len(init_rec.available_actions) > 0

        legal_action = init_rec.available_actions[0]
        pred_grid = init_rec.settled_grid.copy()
        step_rec = bridge.step(legal_action, pred_grid)

        assert step_rec.step_idx == 1
        assert len(step_rec.animation_frames) >= 1
        assert step_rec.settled_grid.shape == (64, 64)
        assert step_rec.settled_grid.dtype == np.uint8
        assert step_rec.pred_hash == hash_grid(pred_grid)
        assert step_rec.actual_hash == hash_grid(step_rec.settled_grid)
        assert step_rec.exact_match == (step_rec.pred_hash == step_rec.actual_hash)

    # 12-15. Open read-only connection, verify grids/hashes, confirm write/update/delete fail.
    ro = Ledger.connect_readonly(db_path)
    try:
        rows = ro.execute("SELECT * FROM events ORDER BY step_idx").fetchall()
        assert len(rows) == 1
        row = rows[0]
        assert row["step_idx"] == 1
        assert len(row["prev_grid_4bit"]) == 2048
        assert len(row["pred_grid_4bit"]) == 2048
        assert len(row["next_grid_4bit"]) == 2048
        assert np.array_equal(unpack_grid(row["prev_grid_4bit"]), init_rec.settled_grid)
        assert np.array_equal(unpack_grid(row["pred_grid_4bit"]), pred_grid)
        assert np.array_equal(unpack_grid(row["next_grid_4bit"]), step_rec.settled_grid)
        assert row["pred_sha256"] == step_rec.pred_hash
        assert row["actual_sha256"] == step_rec.actual_hash

        with pytest.raises(sqlite3.OperationalError):
            ro.execute(
                "INSERT INTO regimes (valid_from_step, sprite_signature, created_at_utc) "
                "VALUES (1, 'x', 'y')"
            )
        with pytest.raises(sqlite3.OperationalError):
            ro.execute("UPDATE events SET exact_match = 1 WHERE step_idx = 1")
        with pytest.raises(sqlite3.OperationalError):
            ro.execute("DELETE FROM events WHERE step_idx = 1")
    finally:
        ro.close()

    # Also verify append-only triggers reject UPDATE/DELETE even on trusted writer connection.
    with Ledger(db_path) as writer:
        with pytest.raises(sqlite3.DatabaseError, match="append-only"):
            writer.connection.execute("UPDATE events SET exact_match = 1 WHERE step_idx = 1")
        with pytest.raises(sqlite3.DatabaseError, match="append-only"):
            writer.connection.execute("DELETE FROM events WHERE step_idx = 1")
