"""Adversarial reset and multi-episode step-lifecycle tests (Priority 2)."""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from arcengine import GameAction, GameState

from veriworld.env_bridge import EngineBridge
from veriworld.integrity import ZeroEvasionError
from veriworld.ledger import Ledger, unpack_grid


@dataclass
class _MockObs:
    frame: list[np.ndarray]
    levels_completed: int
    win_levels: int
    state: GameState
    available_actions: list[int]


class _LifecycleMockEnv:
    """Mock environment simulating WIN, GAME_OVER, RESET, and multi-episode transitions."""

    def __init__(self) -> None:
        self.episode = 0
        self.step_in_ep = 0

    def _obs(self, color: int, state: GameState, avail: list[int], levels: int = 0) -> _MockObs:
        return _MockObs(
            frame=[np.full((64, 64), color, dtype=np.int8)],
            levels_completed=levels,
            win_levels=2,
            state=state,
            available_actions=avail,
        )

    def reset(self) -> _MockObs:
        self.episode += 1
        self.step_in_ep = 0
        # Distinct initial grid color per episode so prev_grid provenance is provable.
        return self._obs(self.episode, GameState.NOT_FINISHED, [1, 2])

    def step(
        self, action: GameAction, data: dict[str, int] | None = None, reasoning: Any = None
    ) -> _MockObs:
        del data, reasoning
        if action is GameAction.RESET:
            return self.reset()
        self.step_in_ep += 1
        if self.episode == 1 and self.step_in_ep == 1:
            return self._obs(10, GameState.WIN, [], levels=2)
        if self.episode == 2 and self.step_in_ep == 1:
            return self._obs(11, GameState.GAME_OVER, [], levels=0)
        return self._obs(12, GameState.NOT_FINISHED, [1, 2], levels=0)


def test_win_and_game_over_reset_and_multi_episode_ledger(tmp_path: Path) -> None:
    """Verify WIN -> RESET -> next action, GAME_OVER -> RESET -> next action, and new episode."""
    db_path = tmp_path / "lifecycle.sqlite"
    pred = np.zeros((64, 64), dtype=np.uint8)

    with Ledger(db_path) as ledger:
        bridge = EngineBridge("mock", env=_LifecycleMockEnv(), ledger=ledger)

        # Episode 1: initial reset does NOT write an event; step_idx starts at 0.
        r0 = bridge.reset()
        assert r0.step_idx == 0
        assert int(r0.settled_grid[0, 0]) == 1
        assert ledger.connection.execute("SELECT COUNT(*) FROM events").fetchone()[0] == 0

        # Step 1 -> WIN (terminal).
        r1 = bridge.step(GameAction.ACTION1, pred)
        assert r1.step_idx == 1
        assert r1.state_name == "WIN"
        assert r1.available_actions == []

        # Step 2: RESET after WIN -> Episode 2 initial grid (color=2), legal actions restored.
        r2 = bridge.step(GameAction.RESET, pred)
        assert r2.step_idx == 2
        assert r2.action_id == int(GameAction.RESET.value)
        assert r2.state_name == "NOT_FINISHED"
        assert int(r2.settled_grid[0, 0]) == 2
        assert r2.available_actions == [1, 2]

        # Step 3: Next legal action after RESET -> GAME_OVER, prev_grid must be color=2.
        r3 = bridge.step(GameAction.ACTION1, pred)
        assert r3.step_idx == 3
        assert r3.state_name == "GAME_OVER"

        # Step 4: Repeated RESETs -> Episode 3 then Episode 4.
        r4 = bridge.step(GameAction.RESET, pred)
        r5 = bridge.step(GameAction.RESET, pred)
        assert (r4.step_idx, r5.step_idx) == (4, 5)
        assert int(r5.settled_grid[0, 0]) == 4

        # New episode via bridge.reset() preserves monotonic step_idx and prior history.
        r_ep5 = bridge.reset()
        assert r_ep5.step_idx == 5
        assert int(r_ep5.settled_grid[0, 0]) == 5
        r6 = bridge.step(GameAction.ACTION2, pred)
        assert r6.step_idx == 6

        rows = ledger.connection.execute(
            "SELECT step_idx, action_id, prev_grid_4bit, next_grid_4bit "
            "FROM events ORDER BY step_idx"
        ).fetchall()
        assert [row["step_idx"] for row in rows] == [1, 2, 3, 4, 5, 6]
        # Step 3's prev_grid must be Episode 2's initial grid (color=2).
        assert int(unpack_grid(rows[2]["prev_grid_4bit"])[0, 0]) == 2
        # Step 6's prev_grid must be Episode 5's initial grid (color=5) from bridge.reset().
        assert int(unpack_grid(rows[5]["prev_grid_4bit"])[0, 0]) == 5


def test_reset_with_invalid_prediction_and_duplicate_step_idx(tmp_path: Path) -> None:
    """RESET with missing/invalid prediction fails Zero-Evasion; duplicate step_idx fails PK."""
    bridge = EngineBridge("mock", env=_LifecycleMockEnv())
    bridge.reset()
    with pytest.raises(ZeroEvasionError):
        bridge.step(GameAction.RESET, None)  # type: ignore[arg-type]
    with pytest.raises(ZeroEvasionError):
        bridge.step(GameAction.RESET, np.zeros((64, 60), dtype=np.uint8))

    with Ledger(tmp_path / "dup.sqlite") as ledger:
        rid = ledger.create_regime(valid_from_step=0, sprite_signature="dup")
        g = np.zeros((64, 64), dtype=np.uint8)
        ledger.append_event(
            step_idx=1,
            regime_id=rid,
            level_idx=0,
            action_id=0,
            prev_grid=g,
            pred_grid=g,
            next_grid=g,
            animation_count=1,
            is_first_seen=True,
            done_flag=False,
        )
        with pytest.raises(sqlite3.IntegrityError):
            ledger.append_event(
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
