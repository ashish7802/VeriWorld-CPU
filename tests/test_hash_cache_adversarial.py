"""Adversarial hash-cache and snapshot isolation tests (Task 1, 20+ deterministic cases)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from arcengine import GameAction, GameState

from veriworld.env_bridge import EngineBridge
from veriworld.ledger import Ledger, hash_grid, hash_grid_validated, pack_grid


@pytest.mark.parametrize("val", list(range(16)))
def test_hash_grid_validated_matches_canonical_all_palette_values(val: int) -> None:
    """Every palette value 0..15 produces identical SHA-256 via fast and canonical paths."""
    grid = np.full((64, 64), val, dtype=np.uint8)
    assert hash_grid_validated(grid) == hash_grid(grid)
    assert pack_grid(grid) == pack_grid(grid.copy())


def test_hash_grid_validated_matches_canonical_array_layouts() -> None:
    """Random, C-contiguous, non-contiguous, sliced, transposed, and read-only arrays match."""
    rng = np.random.default_rng(777)

    # 1. C-contiguous random
    c_arr = rng.integers(0, 16, size=(64, 64), dtype=np.uint8)
    assert c_arr.flags["C_CONTIGUOUS"]
    assert hash_grid_validated(c_arr) == hash_grid(c_arr)

    # 2. Non-contiguous transposed view
    t_view = c_arr.T
    assert not t_view.flags["C_CONTIGUOUS"]
    assert hash_grid_validated(t_view) == hash_grid(t_view)

    # 3. Strided slice view from larger array
    big = rng.integers(0, 16, size=(130, 130), dtype=np.uint8)
    strided = big[1:129:2, 2:130:2]
    assert strided.shape == (64, 64)
    assert not strided.flags["C_CONTIGUOUS"]
    assert hash_grid_validated(strided) == hash_grid(strided)

    # 4. Contiguous slice from larger array
    window = big[10:74, 20:84]
    assert window.shape == (64, 64)
    assert hash_grid_validated(window) == hash_grid(window)

    # 5. Read-only array
    ro = c_arr.copy()
    ro.setflags(write=False)
    assert hash_grid_validated(ro) == hash_grid(ro)

    # 6. Mutation after hash generation does not retroactively alter earlier digest
    mut = c_arr.copy()
    h_before = hash_grid_validated(mut)
    mut[0, 0] = (mut[0, 0] + 1) % 16
    h_after = hash_grid_validated(mut)
    assert h_before != h_after


@dataclass
class _MockObs:
    frame: list[np.ndarray]
    levels_completed: int
    win_levels: int
    state: GameState
    available_actions: list[int]


class _HashInvariantMockEnv:
    def __init__(self) -> None:
        self.counter = 0

    def reset(self) -> _MockObs:
        self.counter += 1
        f0 = np.full((64, 64), self.counter % 16, dtype=np.int8)
        return _MockObs([f0], 0, 2, GameState.NOT_FINISHED, [1, 2])

    def step(
        self, action: GameAction, data: dict[str, int] | None = None, reasoning: Any = None
    ) -> _MockObs:
        del action, data, reasoning
        self.counter += 1
        f1 = np.full((64, 64), (self.counter + 1) % 16, dtype=np.int8)
        f2 = np.full((64, 64), self.counter % 16, dtype=np.int8)
        return _MockObs([f1, f2], 0, 2, GameState.NOT_FINISHED, [1, 2])


def test_bridge_hash_cache_invariant_under_caller_mutations_and_resets(tmp_path: Path) -> None:
    """Mutating settled_grid, animation_frames, or aliases cannot stale _current_grid_hash."""
    db_path = tmp_path / "cache_inv.sqlite"
    with Ledger(db_path) as ledger:
        bridge = EngineBridge("mock", env=_HashInvariantMockEnv(), ledger=ledger)

        r0 = bridge.reset()
        assert bridge._current_grid is not None
        assert bridge._current_grid_hash == hash_grid(bridge._current_grid)

        # Mutate returned settled_grid and animation_frames[0] in place!
        r0.settled_grid[0, 0] = 15
        r0.animation_frames[-1][1, 1] = 14
        assert bridge._current_grid_hash == hash_grid(bridge._current_grid)
        assert int(bridge._current_grid[0, 0]) == 1

        # Step with matching prediction (via alias that is later mutated)
        pred_eq = np.full((64, 64), 2, dtype=np.uint8)
        alias = pred_eq
        r1 = bridge.step(GameAction.ACTION1, pred_eq)
        alias[0, 0] = 9  # Mutate caller alias after step
        assert r1.exact_match is True
        assert bridge._current_grid is not None
        assert bridge._current_grid_hash == hash_grid(bridge._current_grid)

        # Mutate r1's settled_grid & animation_frames before next step
        r1.settled_grid[5, 5] = 13
        r1.animation_frames[0][0, 0] = 12
        r1.animation_frames[1][2, 2] = 11
        assert bridge._current_grid_hash == hash_grid(bridge._current_grid)

        # Step with mismatching prediction
        pred_diff = np.zeros((64, 64), dtype=np.uint8)
        r2 = bridge.step(GameAction.ACTION2, pred_diff)
        assert r2.exact_match is False
        assert bridge._current_grid_hash == hash_grid(bridge._current_grid)

        # Multiple resets & multiple episodes
        r_res1 = bridge.reset()
        assert bridge._current_grid_hash == hash_grid(bridge._current_grid)
        r_res1.settled_grid[0, 0] = 0
        r_res2 = bridge.reset()
        assert bridge._current_grid_hash == hash_grid(bridge._current_grid)
        assert r_res2.step_idx == r2.step_idx

        r3 = bridge.step(GameAction.ACTION1, pred_diff)
        assert bridge._current_grid_hash == hash_grid(bridge._current_grid)
        assert r3.step_idx == r2.step_idx + 1
