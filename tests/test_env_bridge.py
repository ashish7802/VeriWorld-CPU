"""Tests for EngineBridge invariants and offline ls20 smoke test."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from arcengine import GameAction, GameState

from veriworld.env_bridge import EngineBridge
from veriworld.integrity import ZeroEvasionError
from veriworld.ledger import Ledger


@dataclass
class _FakeObs:
    frame: list[np.ndarray]
    levels_completed: int
    win_levels: int
    state: GameState
    available_actions: list[int]


class _FakeEnv:
    """Deterministic fake ARC-AGI-3 environment to verify all four bridge invariants."""

    def __init__(self) -> None:
        self.calls: list[tuple[GameAction, dict[str, int] | None]] = []
        self._step = 0

    def reset(self) -> _FakeObs:
        self._step = 0
        grid = np.zeros((64, 64), dtype=np.int8)
        return _FakeObs(
            frame=[grid],
            levels_completed=0,
            win_levels=3,
            state=GameState.NOT_FINISHED,
            available_actions=[1, 6],
        )

    def step(
        self, action: GameAction, data: dict[str, int] | None = None, reasoning: Any = None
    ) -> _FakeObs:
        del reasoning
        self._step += 1
        self.calls.append((action, data))

        # Emit 3 animation frames so we can prove intermediate frames are preserved.
        f1 = np.full((64, 64), 1, dtype=np.int8)
        f2 = np.full((64, 64), 2, dtype=np.int8)
        f3 = np.full((64, 64), 3, dtype=np.int8)

        # Dynamically change available_actions and level metadata on step 1 vs step 2.
        if self._step == 1:
            return _FakeObs(
                frame=[f1, f2, f3],
                levels_completed=1,
                win_levels=3,
                state=GameState.NOT_FINISHED,
                available_actions=[2],
            )
        return _FakeObs(
            frame=[f3],
            levels_completed=3,
            win_levels=3,
            state=GameState.WIN,
            available_actions=[],
        )


def test_bridge_preserves_animation_frames_and_converts_click_coords(tmp_path: Path) -> None:
    """Bridge preserves all animation frames, converts (row, col)->(x, y), and refreshes actions."""
    fake_env = _FakeEnv()
    db_path = tmp_path / "events.sqlite"
    with Ledger(db_path) as ledger:
        bridge = EngineBridge("fake", env=fake_env, ledger=ledger)
        init_rec = bridge.reset()
        assert init_rec.step_idx == 0
        assert init_rec.available_actions == [1, 6]
        assert init_rec.settled_grid.dtype == np.uint8

        # Invalid prediction must be rejected BEFORE calling the live environment.
        with pytest.raises(ZeroEvasionError):
            bridge.step(GameAction.ACTION6, np.zeros((64, 60), dtype=np.uint8), click_rc=(12, 34))
        assert fake_env.calls == []

        # Valid ACTION6 with internal (row=12, col=34) -> engine {x: 34, y: 12}.
        pred = np.full((64, 64), 3, dtype=np.uint8)
        rec1 = bridge.step(GameAction.ACTION6, pred, click_rc=(12, 34))
        assert fake_env.calls[-1] == (GameAction.ACTION6, {"x": 34, "y": 12})
        assert rec1.click_xy == (34, 12)
        assert len(rec1.animation_frames) == 3
        assert int(rec1.animation_frames[0][0, 0]) == 1
        assert int(rec1.animation_frames[1][0, 0]) == 2
        assert int(rec1.settled_grid[0, 0]) == 3
        assert rec1.exact_match is True
        assert rec1.levels_completed == 1
        assert rec1.win_levels == 3
        assert rec1.available_actions == [2]

        # Stale action (1) must now be rejected because available_actions refreshed to [2].
        with pytest.raises(ValueError, match="Illegal action"):
            bridge.step(GameAction.ACTION1, pred)

        # Documented RESET exception is still allowed even when not in available_actions.
        reset_rec = bridge.step(GameAction.RESET, pred)
        assert reset_rec.action_id == int(GameAction.RESET.value)

        # Verify event was recorded in SQLite ledger.
        rows = ledger.connection.execute(
            "SELECT click_x, click_y, anim_frame_count, exact_match FROM events ORDER BY step_idx"
        ).fetchall()
        assert len(rows) == 2
        assert (rows[0]["click_x"], rows[0]["click_y"]) == (34, 12)
        assert rows[0]["anim_frame_count"] == 3
        assert rows[0]["exact_match"] == 1


def test_offline_ls20_smoke_when_cached(tmp_path: Path) -> None:
    """Run an offline headless smoke test on ls20 when cached locally."""
    env_dir = Path("environment_files/ls20")
    if not env_dir.exists():
        pytest.skip("ls20 not cached in environment_files/ (expected in CI).")

    with Ledger(tmp_path / "ls20.sqlite") as ledger:
        bridge = EngineBridge("ls20", offline=True, ledger=ledger)
        init_rec = bridge.reset()
        assert init_rec.settled_grid.shape == (64, 64)
        assert init_rec.settled_grid.dtype == np.uint8
        assert len(init_rec.available_actions) > 0

        pred = init_rec.settled_grid.copy()
        step_rec = bridge.step(init_rec.available_actions[0], pred)
        assert step_rec.step_idx == 1
        assert len(step_rec.animation_frames) >= 1
        assert step_rec.settled_grid.shape == (64, 64)
