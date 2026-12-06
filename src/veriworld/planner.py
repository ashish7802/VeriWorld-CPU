"""Zobrist-hashed bounded A*/BFS planner and unsolvability certification."""

from __future__ import annotations

import time
from collections import deque
from collections.abc import Callable

import numpy as np

MAX_NODES = 50_000
MAX_CPU_SECONDS = 2.0


class Zobrist:
    def __init__(self, seed: int = 0) -> None:
        rng = np.random.default_rng(seed)
        self.table = rng.integers(0, 1 << 63, size=(64, 64, 16), dtype=np.uint64)

    def hash_grid(self, grid: np.ndarray) -> int:
        h = np.uint64(0)
        for row, col in np.argwhere(grid >= 0):
            h ^= self.table[row, col, int(grid[row, col])]
        return int(h)


def search(
    initial_grid: np.ndarray,
    initial_registers: dict[str, int],
    actions: tuple[int, ...],
    step: Callable[[np.ndarray, int, dict[str, int]], tuple[np.ndarray, dict[str, int]]],
    goal_reached: Callable[[np.ndarray, dict[str, int]], bool],
    *,
    max_nodes: int = MAX_NODES,
) -> tuple[list[int] | None, bool]:
    """Return a shortest action plan, or (None, certified_unsolvable)."""
    zobrist = Zobrist()
    start_hash = zobrist.hash_grid(initial_grid)
    start_registers = tuple(sorted(initial_registers.items()))
    queue: deque[tuple[np.ndarray, dict[str, int], list[int], int]] = deque(
        [(initial_grid.copy(), dict(initial_registers), [], start_hash)]
    )
    visited: set[tuple[int, tuple[tuple[str, int], ...]]] = {(start_hash, start_registers)}
    deadline = time.perf_counter() + MAX_CPU_SECONDS
    expansions = 0
    while queue and expansions < max_nodes:
        if time.perf_counter() >= deadline:
            return None, False
        grid, registers, path, _ = queue.popleft()
        if goal_reached(grid, registers):
            return path, False
        for action in actions:
            try:
                next_grid, next_registers = step(grid, action, dict(registers))
            except Exception:
                return None, False
            key = (
                zobrist.hash_grid(next_grid),
                tuple(sorted(next_registers.items())),
            )
            if key in visited:
                continue
            visited.add(key)
            queue.append((next_grid, dict(next_registers), path + [action], key[0]))
        expansions += 1
    return None, len(visited) <= max_nodes
