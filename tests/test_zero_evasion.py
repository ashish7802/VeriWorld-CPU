"""Tests for Zero-Evasion prediction contract and post-run integrity audit."""

from __future__ import annotations

import numpy as np
import pytest

from veriworld.integrity import (
    UNVERIFIED,
    ZeroEvasionError,
    audit_run,
    evaluate_predictor,
    validate_prediction,
)


def test_rejects_ragged_64x60_grid() -> None:
    """Zero-Evasion must reject wrong-sized grids such as 64x60."""
    ragged = np.zeros((64, 60), dtype=np.uint8)
    with pytest.raises(ZeroEvasionError, match="shape"):
        validate_prediction(ragged)


def test_rejects_out_of_palette_255() -> None:
    """Zero-Evasion must reject out-of-palette values such as 255."""
    grid = np.zeros((64, 64), dtype=np.uint8)
    grid[10, 10] = 255
    with pytest.raises(ZeroEvasionError, match=r"\[0, 15\]"):
        validate_prediction(grid)


def test_rejects_wrong_dtype_and_masked_and_unverified() -> None:
    """Zero-Evasion must reject non-uint8, MaskedArray, None, and UNVERIFIED."""
    with pytest.raises(ZeroEvasionError, match="dtype"):
        validate_prediction(np.zeros((64, 64), dtype=np.int32))

    masked = np.ma.masked_array(np.zeros((64, 64), dtype=np.uint8), mask=False)
    with pytest.raises(ZeroEvasionError, match="MaskedArray"):
        validate_prediction(masked)

    with pytest.raises(ZeroEvasionError):
        validate_prediction(UNVERIFIED)

    with pytest.raises(ZeroEvasionError):
        validate_prediction("UNVERIFIED")

    with pytest.raises(ZeroEvasionError):
        validate_prediction(None)


def test_rejects_exception_raising_mock_predictor() -> None:
    """An exception-raising mock predictor must never be counted as a pass."""

    def crashing_predictor() -> np.ndarray:
        raise RuntimeError("boom")

    ok, grid, err = evaluate_predictor(crashing_predictor)
    assert ok is False
    assert grid is None
    assert err is not None and "RuntimeError" in err


def test_accepts_valid_64x64_uint8_grid() -> None:
    """A valid 64x64 uint8 grid with values in 0..15 passes Zero-Evasion."""
    valid = np.full((64, 64), 15, dtype=np.uint8)
    ok, grid, err = evaluate_predictor(lambda: valid)
    assert ok is True
    assert grid is valid
    assert err is None


def test_post_run_audit_detects_forbidden_access() -> None:
    """Post-run audit flags environment_files/ reads and events.sqlite write attempts."""
    clean = audit_run(
        transcripts=["SELECT step_idx FROM events;"],
        log_lines=["Step 1 completed."],
    )
    assert clean == []

    dirty = audit_run(
        transcripts=[
            "open('environment_files/ls20/9607627b/ls20.py').read()",
            "cat ../environment_files/ls20.py",
            "Path('arcengine/games/ls20.py').read_text()",
            "importlib.import_module('games.ls20')",
            "Get-Content environment_files\\ls20\\9607627b\\ls20.py",
            "sqlite3.connect('events.sqlite')",
        ],
        log_lines=["sqlite3.OperationalError: attempt to write a readonly database events.sqlite"],
    )
    categories = {v.category for v in dirty}
    assert {
        "forbidden_file_access",
        "forbidden_game_source_read",
        "forbidden_ledger_write",
    }.issubset(categories)
    assert sum(1 for v in dirty if v.category == "forbidden_game_source_read") >= 4
    assert sum(1 for v in dirty if v.category == "forbidden_ledger_write") >= 2
