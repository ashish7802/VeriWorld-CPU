"""Tests for candidate AST replay and bounded Zobrist planning."""

from __future__ import annotations

import numpy as np

from veriworld.gate import ast_gate, replay_candidate
from veriworld.ledger import Ledger
from veriworld.planner import Zobrist, search


def test_ast_gate_accepts_numpy_alias_and_rejects_lookup() -> None:
    passed, violations, _ = ast_gate("import numpy as np\n")
    assert passed
    assert violations == []

    lookup = """
def step(grid, action, registers, click_rc=None):
    if step == 14:
        return grid, registers
"""
    passed, violations, _ = ast_gate(lookup)
    assert passed is False
    assert any("Step-index" in violation for violation in violations)


def test_zobrist_and_bounded_search() -> None:
    grid = np.zeros((64, 64), dtype=np.uint8)
    hasher = Zobrist(seed=42)
    first = hasher.hash_grid(grid)
    grid[1, 1] = 2
    second = hasher.hash_grid(grid)
    assert first != second

    def step(
        state: np.ndarray,
        action: int,
        registers: dict[str, int],
    ) -> tuple[np.ndarray, dict[str, int]]:
        del action
        result = state.copy()
        next_registers = dict(registers)
        return result, next_registers

    def goal(state: np.ndarray, registers: dict[str, int]) -> bool:
        del registers
        return bool(state[0, 0] == 1)

    plan, certified = search(
        np.zeros((64, 64), dtype=np.uint8),
        {},
        (1, 2, 3, 4),
        step,
        goal,
    )
    assert plan is None
    assert certified is True


def test_search_does_not_certify_unsolvable_when_transition_fails() -> None:
    grid = np.zeros((64, 64), dtype=np.uint8)

    def failing_step(
        state: np.ndarray,
        action: int,
        registers: dict[str, int],
    ) -> tuple[np.ndarray, dict[str, int]]:
        del state, action, registers
        raise RuntimeError("transition unavailable")

    plan, certified = search(
        grid,
        {},
        (1,),
        failing_step,
        lambda state, registers: False,
    )
    assert plan is None
    assert certified is False


def test_replay_rejects_empty_ledger(tmp_path) -> None:
    db_path = tmp_path / "events.sqlite"
    candidate_path = tmp_path / "candidate.py"
    candidate_path.write_text(
        "def step(grid, action, registers):\n    return grid, registers\n",
        encoding="utf-8",
    )
    with Ledger(db_path) as ledger:
        regime_id = ledger.create_regime(valid_from_step=0, sprite_signature="empty")

    passed, accuracy, violations = replay_candidate(candidate_path, db_path, regime_id)
    assert passed is False
    assert accuracy == 0.0
    assert violations == ["No recorded transitions available for exact replay"]


def test_replay_supplies_click_as_row_column(tmp_path) -> None:
    db_path = tmp_path / "events.sqlite"
    candidate_path = tmp_path / "candidate.py"
    candidate_path.write_text(
        "import numpy as np\n"
        "def step(grid, action, registers, click_rc=None):\n"
        "    result = grid.copy()\n"
        "    if click_rc is not None:\n"
        "        result[click_rc[0], click_rc[1]] = 3\n"
        "    return result, registers\n",
        encoding="utf-8",
    )
    previous = np.zeros((64, 64), dtype=np.uint8)
    next_grid = previous.copy()
    next_grid[12, 34] = 3
    with Ledger(db_path) as ledger:
        regime_id = ledger.create_regime(valid_from_step=0, sprite_signature="click")
        ledger.append_event(
            step_idx=1,
            regime_id=regime_id,
            level_idx=0,
            action_id=6,
            prev_grid=previous,
            pred_grid=next_grid,
            next_grid=next_grid,
            animation_count=1,
            is_first_seen=True,
            done_flag=False,
            click_xy=(34, 12),
        )

    passed, accuracy, violations = replay_candidate(candidate_path, db_path, regime_id)
    assert passed is True
    assert accuracy == 1.0
    assert violations == []
