"""End-to-end 15-step Engine-to-Ledger integration test (WP8 / Defect Closure Task 1)."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import numpy as np
import pytest
from arcengine import GameAction

from veriworld.env_bridge import EngineBridge, StepRecord
from veriworld.ledger import Ledger, hash_grid, unpack_grid


def test_e2e_headless_engine_to_readonly_ledger(tmp_path: Path) -> None:
    """Execute 15 real ls20 transitions and verify complete Engine-to-Ledger persistence."""
    if not Path("environment_files/ls20").exists():
        pytest.fail(
            "Real offline environment environment_files/ls20 is missing; "
            "cannot run E2E integration test."
        )

    db_path = tmp_path / "e2e_events.sqlite"
    expected_steps: list[tuple[int, np.ndarray, np.ndarray, StepRecord]] = []

    with Ledger(db_path) as ledger:
        regime_id = ledger.create_regime(valid_from_step=0, sprite_signature="e2e:ls20")
        bridge = EngineBridge("ls20", offline=True, ledger=ledger, regime_id=regime_id)
        current_rec = bridge.reset()
        assert current_rec.settled_grid.shape == (64, 64)
        assert current_rec.settled_grid.dtype == np.uint8
        assert len(current_rec.available_actions) > 0

        for expected_idx in range(1, 16):
            prev_grid = current_rec.settled_grid.copy()
            # Refresh legal actions after every transition; use RESET on terminal states.
            if current_rec.state_name in {"WIN", "GAME_OVER"} or not current_rec.available_actions:
                action: int | GameAction = GameAction.RESET
                click_rc = None
            else:
                action = current_rec.available_actions[
                    (expected_idx - 1) % len(current_rec.available_actions)
                ]
                click_rc = (10, 10) if action == int(GameAction.ACTION6.value) else None

            pred_grid = prev_grid.copy()
            step_rec = bridge.step(action, pred_grid, click_rc=click_rc)

            assert step_rec.step_idx == expected_idx
            assert len(step_rec.animation_frames) >= 1
            assert np.array_equal(step_rec.settled_grid, step_rec.animation_frames[-1])
            assert step_rec.settled_grid.shape == (64, 64)
            assert step_rec.settled_grid.dtype == np.uint8
            assert step_rec.pred_hash == hash_grid(pred_grid)
            assert step_rec.actual_hash == hash_grid(step_rec.settled_grid)
            assert step_rec.exact_match == (step_rec.pred_hash == step_rec.actual_hash)

            expected_steps.append((expected_idx, prev_grid, pred_grid, step_rec))
            current_rec = step_rec

    # Reopen via separate read-only connection and verify all 15 persisted events.
    ro = Ledger.connect_readonly(db_path)
    try:
        rows = ro.execute("SELECT * FROM events ORDER BY step_idx").fetchall()
        assert len(rows) == 15
        assert [row["step_idx"] for row in rows] == list(range(1, 16))

        for row, (expected_idx, prev_grid, pred_grid, step_rec) in zip(
            rows, expected_steps, strict=True
        ):
            assert row["step_idx"] == expected_idx
            assert row["anim_frame_count"] == len(step_rec.animation_frames)
            assert len(row["prev_grid_4bit"]) == 2048
            assert len(row["pred_grid_4bit"]) == 2048
            assert len(row["next_grid_4bit"]) == 2048
            assert np.array_equal(unpack_grid(row["prev_grid_4bit"]), prev_grid)
            assert np.array_equal(unpack_grid(row["pred_grid_4bit"]), pred_grid)
            assert np.array_equal(unpack_grid(row["next_grid_4bit"]), step_rec.settled_grid)
            assert row["pred_sha256"] == step_rec.pred_hash
            assert row["actual_sha256"] == step_rec.actual_hash
            assert row["exact_match"] == (1 if step_rec.exact_match else 0)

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

    # Verify append-only triggers reject UPDATE and DELETE even on trusted writer connection.
    with Ledger(db_path) as writer:
        with pytest.raises(sqlite3.DatabaseError, match="append-only"):
            writer.connection.execute("UPDATE events SET exact_match = 1 WHERE step_idx = 1")
        with pytest.raises(sqlite3.DatabaseError, match="append-only"):
            writer.connection.execute("DELETE FROM events WHERE step_idx = 1")
