"""Adversarial unit tests for EngineBridge (clearly labeled mock environments)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from arcengine import GameAction, GameState

from veriworld.env_bridge import EngineBridge
from veriworld.ledger import Ledger


@dataclass
class _MockObs:
    frame: Any
    levels_completed: int
    win_levels: int
    state: GameState
    available_actions: list[int]


class _MockEnvConfigurable:
    """Isolated mock environment for adversarial EngineBridge edge-case testing."""

    def __init__(self, *, reset_obs: Any = None, step_obs: Any = None) -> None:
        self.reset_obs = reset_obs
        self.step_obs = step_obs
        self.last_call: tuple[GameAction, dict[str, int] | None] | None = None

    def reset(self) -> Any:
        if isinstance(self.reset_obs, Exception):
            raise self.reset_obs
        return self.reset_obs

    def step(
        self, action: GameAction, data: dict[str, int] | None = None, reasoning: Any = None
    ) -> Any:
        del reasoning
        self.last_call = (action, data)
        if isinstance(self.step_obs, Exception):
            raise self.step_obs
        return self.step_obs


def _ok_reset_obs(actions: list[int] | None = None) -> _MockObs:
    return _MockObs(
        frame=[np.zeros((64, 64), dtype=np.int8)],
        levels_completed=0,
        win_levels=2,
        state=GameState.NOT_FINISHED,
        available_actions=actions if actions is not None else [1, 6],
    )


def test_rejects_missing_and_malformed_frames() -> None:
    """Bridge rejects empty frames, None observations, and wrong-shaped/out-of-palette frames."""
    bridge_none = EngineBridge("mock", env=_MockEnvConfigurable(reset_obs=None))
    with pytest.raises(RuntimeError, match="None"):
        bridge_none.reset()

    bridge_empty = EngineBridge(
        "mock",
        env=_MockEnvConfigurable(
            reset_obs=_MockObs([], 0, 1, GameState.NOT_FINISHED, [1]),
        ),
    )
    with pytest.raises(ValueError, match="no frames"):
        bridge_empty.reset()

    bridge_bad_shape = EngineBridge(
        "mock",
        env=_MockEnvConfigurable(
            reset_obs=_MockObs(
                [np.zeros((64, 60), dtype=np.int8)], 0, 1, GameState.NOT_FINISHED, [1]
            ),
        ),
    )
    with pytest.raises(ValueError, match="shape"):
        bridge_bad_shape.reset()

    bad_settled = _MockObs(
        frame=[np.zeros((64, 64), dtype=np.int8), np.full((64, 64), 16, dtype=np.int8)],
        levels_completed=0,
        win_levels=1,
        state=GameState.NOT_FINISHED,
        available_actions=[1],
    )
    bridge_bad_palette = EngineBridge(
        "mock", env=_MockEnvConfigurable(reset_obs=_ok_reset_obs([1]), step_obs=bad_settled)
    )
    bridge_bad_palette.reset()
    with pytest.raises(ValueError, match="palette"):
        bridge_bad_palette.step(GameAction.ACTION1, np.zeros((64, 64), dtype=np.uint8))


def test_action6_coordinate_boundaries_and_row_col_inversion() -> None:
    """Bridge enforces [0, 63] bounds and maps internal (row, col) -> {x: col, y: row}."""
    step_obs = _MockObs(
        frame=[np.ones((64, 64), dtype=np.int8)],
        levels_completed=0,
        win_levels=2,
        state=GameState.NOT_FINISHED,
        available_actions=[6],
    )
    mock_env = _MockEnvConfigurable(reset_obs=_ok_reset_obs([6]), step_obs=step_obs)
    bridge = EngineBridge("mock", env=mock_env)
    bridge.reset()
    pred = np.zeros((64, 64), dtype=np.uint8)

    for bad_rc in [(-1, 0), (0, -1), (64, 0), (0, 64)]:
        with pytest.raises(ValueError, match="out of bounds"):
            bridge.step(GameAction.ACTION6, pred, click_rc=bad_rc)

    rec = bridge.step(GameAction.ACTION6, pred, click_rc=(5, 42))
    assert mock_env.last_call == (GameAction.ACTION6, {"x": 42, "y": 5})
    assert rec.click_xy == (42, 5)
    assert rec.exact_match is False


def test_terminal_states_and_env_exceptions(tmp_path: Path) -> None:
    """Bridge records terminal states (WIN/GAME_OVER) with done_flag=1 and propagates env errors."""
    for term_state in (GameState.WIN, GameState.GAME_OVER):
        term_obs = _MockObs(
            frame=[np.zeros((64, 64), dtype=np.int8)],
            levels_completed=2,
            win_levels=2,
            state=term_state,
            available_actions=[],
        )
        mock_env = _MockEnvConfigurable(reset_obs=_ok_reset_obs([1]), step_obs=term_obs)
        with Ledger(tmp_path / f"{term_state.name}.sqlite") as ledger:
            bridge = EngineBridge("mock", env=mock_env, ledger=ledger)
            bridge.reset()
            rec = bridge.step(GameAction.ACTION1, np.zeros((64, 64), dtype=np.uint8))
            assert rec.state_name == term_state.name
            assert rec.available_actions == []
            row = ledger.connection.execute(
                "SELECT done_flag FROM events WHERE step_idx = 1"
            ).fetchone()
            assert row["done_flag"] == 1

    err_env = _MockEnvConfigurable(
        reset_obs=_ok_reset_obs([1]), step_obs=RuntimeError("engine crash")
    )
    bridge_err = EngineBridge("mock", env=err_env)
    bridge_err.reset()
    with pytest.raises(RuntimeError, match="engine crash"):
        bridge_err.step(GameAction.ACTION1, np.zeros((64, 64), dtype=np.uint8))
