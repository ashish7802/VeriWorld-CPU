"""Ledger trust-boundary adversarial tests (Task 2)."""

from __future__ import annotations

import hashlib
import sqlite3
from pathlib import Path

import numpy as np
import pytest

from veriworld.integrity import ZeroEvasionError
from veriworld.ledger import Ledger, pack_grid


def test_ledger_append_event_validates_all_three_grids(tmp_path: Path) -> None:
    """Direct Ledger.append_event calls cannot bypass Zero-Evasion validation."""
    with Ledger(tmp_path / "tb.sqlite") as ledger:
        rid = ledger.create_regime(valid_from_step=0, sprite_signature="tb")
        valid = np.zeros((64, 64), dtype=np.uint8)
        bad_shape = np.zeros((64, 60), dtype=np.uint8)
        bad_palette = np.full((64, 64), 20, dtype=np.uint8)
        bad_dtype = np.zeros((64, 64), dtype=np.int32)

        for prev_g, pred_g, next_g in [
            (bad_shape, valid, valid),
            (valid, bad_palette, valid),
            (valid, valid, bad_dtype),
        ]:
            with pytest.raises(ZeroEvasionError):
                ledger.append_event(
                    step_idx=1,
                    regime_id=rid,
                    level_idx=0,
                    action_id=1,
                    prev_grid=prev_g,
                    pred_grid=pred_g,
                    next_grid=next_g,
                    animation_count=1,
                    is_first_seen=True,
                    done_flag=False,
                )


def test_ledger_enforces_hashes_exact_match_anim_count_clicks_and_fk(tmp_path: Path) -> None:
    """Ledger computes exact_match/hashes from blobs and enforces CHECK/FK/PK/triggers."""
    with Ledger(tmp_path / "tb2.sqlite") as ledger:
        rid = ledger.create_regime(valid_from_step=0, sprite_signature="tb2")
        g0 = np.zeros((64, 64), dtype=np.uint8)
        g1 = np.full((64, 64), 7, dtype=np.uint8)

        # animation_count <= 0 must be rejected by CHECK (anim_frame_count >= 1).
        with pytest.raises(sqlite3.IntegrityError):
            ledger.append_event(
                step_idx=1,
                regime_id=rid,
                level_idx=0,
                action_id=1,
                prev_grid=g0,
                pred_grid=g0,
                next_grid=g1,
                animation_count=0,
                is_first_seen=True,
                done_flag=False,
            )

        # Invalid regime_id rejected by FK.
        with pytest.raises(sqlite3.IntegrityError):
            ledger.append_event(
                step_idx=1,
                regime_id=999,
                level_idx=0,
                action_id=1,
                prev_grid=g0,
                pred_grid=g0,
                next_grid=g1,
                animation_count=1,
                is_first_seen=True,
                done_flag=False,
            )

        # Valid event with click_xy and mismatching pred_grid vs next_grid.
        ledger.append_event(
            step_idx=1,
            regime_id=rid,
            level_idx=0,
            action_id=6,
            prev_grid=g0,
            pred_grid=g0,
            next_grid=g1,
            animation_count=2,
            is_first_seen=True,
            done_flag=False,
            click_xy=(42, 5),
        )

        row = ledger.connection.execute("SELECT * FROM events WHERE step_idx = 1").fetchone()
        assert row["click_x"] == 42 and row["click_y"] == 5
        assert row["exact_match"] == 0
        assert row["pred_sha256"] == hashlib.sha256(pack_grid(g0)).hexdigest()
        assert row["actual_sha256"] == hashlib.sha256(pack_grid(g1)).hexdigest()
        assert row["pred_sha256"] == hashlib.sha256(row["pred_grid_4bit"]).hexdigest()
        assert row["actual_sha256"] == hashlib.sha256(row["next_grid_4bit"]).hexdigest()

        # Duplicate step_idx rejected.
        with pytest.raises(sqlite3.IntegrityError):
            ledger.append_event(
                step_idx=1,
                regime_id=rid,
                level_idx=0,
                action_id=1,
                prev_grid=g0,
                pred_grid=g1,
                next_grid=g1,
                animation_count=1,
                is_first_seen=False,
                done_flag=False,
            )

        # Append-only triggers reject UPDATE and DELETE.
        with pytest.raises(sqlite3.DatabaseError, match="append-only"):
            ledger.connection.execute("UPDATE events SET exact_match = 1 WHERE step_idx = 1")
        with pytest.raises(sqlite3.DatabaseError, match="append-only"):
            ledger.connection.execute("DELETE FROM events WHERE step_idx = 1")
