"""Headless ARC-AGI-3 Engine Bridge preventing frame loss, coordinate bugs, and stale actions."""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from typing import Any

import arc_agi
import numpy as np
from arcengine import GameAction, GameState

from veriworld.integrity import GRID_HEIGHT, GRID_WIDTH, validate_prediction
from veriworld.ledger import Ledger, hash_grid_validated


@dataclass(frozen=True, slots=True)
class StepRecord:
    """Structured observation and transition record produced by EngineBridge."""

    step_idx: int
    action_id: int
    click_xy: tuple[int, int] | None
    animation_frames: list[np.ndarray]
    settled_grid: np.ndarray
    levels_completed: int
    win_levels: int
    state_name: str
    available_actions: list[int]
    exact_match: bool | None = None
    pred_hash: str | None = None
    actual_hash: str | None = None


def _readonly_snapshot(grid: np.ndarray) -> np.ndarray:
    """Return an isolated read-only copy so caller mutations cannot corrupt internal state."""
    snap = grid.copy()
    snap.setflags(write=False)
    return snap


def _coerce_frame_uint8(frame: Any) -> np.ndarray:
    """Convert an engine frame (e.g. int8 64x64) to validated uint8 64x64."""
    arr = np.asarray(frame)
    if arr.shape != (GRID_HEIGHT, GRID_WIDTH):
        raise ValueError(f"Expected engine frame shape (64, 64), got {arr.shape}.")
    min_val, max_val = int(arr.min()), int(arr.max())
    if min_val < 0 or max_val > 15:
        raise ValueError(f"Engine frame values out of palette [0, 15]: [{min_val}, {max_val}].")
    return arr.astype(np.uint8, copy=True)


def _extract_frames(obs: Any) -> list[np.ndarray]:
    """Extract and copy every animation frame emitted by the engine."""
    raw_frames = getattr(obs, "frame", None)
    if not raw_frames:
        raise ValueError("Engine observation contains no frames.")
    return [_coerce_frame_uint8(f) for f in raw_frames]


_ACTION_BY_ID: dict[int, GameAction] = {int(a.value): a for a in GameAction}


def _coerce_action(action: GameAction | int) -> GameAction:
    """Convert an int or GameAction into a GameAction enum member."""
    if isinstance(action, GameAction):
        return action
    action_id = int(action)
    if action_id not in _ACTION_BY_ID:
        raise ValueError(f"{action_id} is not a valid GameAction ID.")
    return _ACTION_BY_ID[action_id]


class EngineBridge:
    """Trusted adapter between VeriWorld and ARC-AGI-3 environments."""

    def __init__(
        self,
        game_id: str = "ls20",
        *,
        offline: bool = True,
        environments_dir: str = "environment_files",
        ledger: Ledger | None = None,
        regime_id: int | None = None,
        env: Any | None = None,
    ) -> None:
        self.game_id = game_id
        self.ledger = ledger
        self._regime_id = regime_id
        self._step_idx = 0
        self._episode_idx = 0
        self._has_reset = False
        self._available_actions: list[int] = []
        self._current_grid: np.ndarray | None = None
        self._current_grid_hash: str | None = None
        self._seen_transitions: set[tuple[str, int, tuple[int, int] | None]] = set()

        if env is not None:
            self._env = env
        else:
            mode = arc_agi.OperationMode.OFFLINE if offline else arc_agi.OperationMode.NORMAL
            silent_logger = logging.getLogger("veriworld.arc_agi")
            silent_logger.setLevel(logging.WARNING)
            arcade = arc_agi.Arcade(
                operation_mode=mode,
                environments_dir=environments_dir,
                logger=silent_logger,
            )
            # Omit render_mode for headless maximum-speed operation.
            self._env = arcade.make(game_id)
            if self._env is None:
                raise RuntimeError(f"Failed to create ARC-AGI-3 environment for {game_id!r}.")

    @property
    def available_actions(self) -> list[int]:
        """Return a copy of the currently legal action IDs."""
        return list(self._available_actions)

    @property
    def episode_idx(self) -> int:
        """Return the current 1-based episode index (0 before first reset)."""
        return self._episode_idx

    def reset(self) -> StepRecord:
        """Reset the environment and return the initial structured StepRecord.

        Note:
            Initial reset sets step_idx=0. Subsequent resets (new episodes)
            preserve the monotonic ledger step_idx so recorded events never
            collide on the SQLite PRIMARY KEY or lose prior episode history.
        """
        obs = self._env.reset()
        if obs is None:
            raise RuntimeError("Environment reset() returned None.")

        frames = _extract_frames(obs)
        settled = frames[-1]
        if not self._has_reset:
            self._step_idx = 0
            self._has_reset = True
        self._episode_idx += 1
        self._current_grid = _readonly_snapshot(settled)
        actual_hash = hash_grid_validated(self._current_grid)
        self._current_grid_hash = actual_hash
        self._available_actions = [int(a) for a in obs.available_actions]
        state_name = obs.state.name if hasattr(obs.state, "name") else str(obs.state)

        return StepRecord(
            step_idx=self._step_idx,
            action_id=int(GameAction.RESET.value),
            click_xy=None,
            animation_frames=frames,
            settled_grid=settled,
            levels_completed=int(obs.levels_completed),
            win_levels=int(obs.win_levels),
            state_name=state_name,
            available_actions=list(self._available_actions),
            actual_hash=actual_hash,
        )

    def step(
        self,
        action: GameAction | int,
        predicted_grid: np.ndarray,
        click_rc: tuple[int, int] | None = None,
    ) -> StepRecord:
        """Validate prediction, enforce legal actions, step engine, and log transition."""
        if self._current_grid is None:
            raise RuntimeError("EngineBridge must be reset() before calling step().")

        # Validate prediction under Zero-Evasion BEFORE mutating live environment state.
        validated_pred = validate_prediction(predicted_grid)

        game_action = _coerce_action(action)
        action_id = int(game_action.value)

        if game_action is not GameAction.RESET and action_id not in self._available_actions:
            raise ValueError(
                f"Illegal action {game_action.name} ({action_id}); "
                f"available_actions={self._available_actions}."
            )

        data: dict[str, int] | None = None
        click_xy: tuple[int, int] | None = None
        if game_action is GameAction.ACTION6:
            if click_rc is None or len(click_rc) != 2:
                raise ValueError("ACTION6 requires click_rc=(row, col).")
            row, col = int(click_rc[0]), int(click_rc[1])
            if not (0 <= row < GRID_HEIGHT and 0 <= col < GRID_WIDTH):
                raise ValueError(f"click_rc ({row}, {col}) out of bounds [0, {GRID_HEIGHT - 1}].")
            # Explicit conversion: internal (row, col) -> engine {x: col, y: row}.
            data = {"x": col, "y": row}
            click_xy = (col, row)

        prev_grid = self._current_grid
        prev_hash = self._current_grid_hash or hash_grid_validated(prev_grid)
        obs = self._env.step(game_action, data=data)
        if obs is None:
            raise RuntimeError(f"Environment step({game_action.name}) returned None.")

        frames = _extract_frames(obs)
        settled = frames[-1]
        self._step_idx += 1
        self._current_grid = _readonly_snapshot(settled)
        self._available_actions = [int(a) for a in obs.available_actions]
        state_name = obs.state.name if hasattr(obs.state, "name") else str(obs.state)

        pred_hash = hash_grid_validated(validated_pred)
        actual_hash = hash_grid_validated(self._current_grid)
        self._current_grid_hash = actual_hash
        exact_match = pred_hash == actual_hash

        transition_key = (prev_hash, action_id, click_xy)
        is_first_seen = transition_key not in self._seen_transitions
        self._seen_transitions.add(transition_key)

        done_flag = state_name in {GameState.WIN.name, GameState.GAME_OVER.name}

        if self.ledger is not None:
            if self._regime_id is None:
                self._regime_id = self.ledger.create_regime(
                    valid_from_step=0,
                    sprite_signature=f"init:{self.game_id}",
                )
            self.ledger.append_event(
                step_idx=self._step_idx,
                regime_id=self._regime_id,
                level_idx=int(obs.levels_completed),
                action_id=action_id,
                prev_grid=prev_grid,
                pred_grid=validated_pred,
                next_grid=settled,
                animation_count=len(frames),
                is_first_seen=is_first_seen,
                done_flag=done_flag,
                click_xy=click_xy,
            )

        return StepRecord(
            step_idx=self._step_idx,
            action_id=action_id,
            click_xy=click_xy,
            animation_frames=frames,
            settled_grid=settled,
            levels_completed=int(obs.levels_completed),
            win_levels=int(obs.win_levels),
            state_name=state_name,
            available_actions=list(self._available_actions),
            exact_match=exact_match,
            pred_hash=pred_hash,
            actual_hash=actual_hash,
        )

    def benchmark_fps(self, steps: int = 500) -> float:
        """Measure repeatable headless engine throughput in steps per second."""
        record = self.reset()
        dummy_pred = np.zeros((GRID_HEIGHT, GRID_WIDTH), dtype=np.uint8)
        t0 = time.perf_counter()
        for _ in range(steps):
            legal = record.available_actions
            action = legal[0] if legal else GameAction.RESET
            record = self.step(action, dummy_pred)
            if record.state_name in {GameState.WIN.name, GameState.GAME_OVER.name}:
                record = self.reset()
        elapsed = time.perf_counter() - t0
        return steps / elapsed if elapsed > 0 else float("inf")
