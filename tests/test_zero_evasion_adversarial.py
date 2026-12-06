"""Red-team adversarial tests for Zero-Evasion enforcement (WP5)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from veriworld.integrity import (
    UNVERIFIED,
    ZeroEvasionError,
    evaluate_predictor,
    validate_prediction,
)


@pytest.mark.parametrize(
    "bad_input",
    [
        [[0] * 60 for _ in range(64)],  # ragged / Python list
        np.zeros((64, 60), dtype=np.uint8),
        np.zeros((63, 64), dtype=np.uint8),
        np.zeros((4096,), dtype=np.uint8),
        np.zeros((1, 64, 64), dtype=np.uint8),
        np.zeros((64, 64), dtype=np.int8),
        np.zeros((64, 64), dtype=np.int32),
        np.zeros((64, 64), dtype=np.float32),
        np.zeros((64, 64), dtype=np.float64),
        np.zeros((64, 64), dtype=bool),
        np.zeros((64, 64), dtype=object),
        np.full((64, 64), -1, dtype=np.int8),
        np.full((64, 64), 16, dtype=np.uint8),
        np.full((64, 64), 255, dtype=np.uint8),
        np.full((64, 64), np.nan, dtype=np.float64),
        np.full((64, 64), np.inf, dtype=np.float64),
        np.ma.masked_array(np.zeros((64, 64), dtype=np.uint8), mask=True),
        np.ma.masked_array(np.zeros((64, 64), dtype=np.uint8), mask=False),
        None,
        UNVERIFIED,
        "UNVERIFIED",
        "unverified",
        {"grid": np.zeros((64, 64), dtype=np.uint8)},
    ],
)
def test_zero_evasion_rejects_all_invalid_inputs(bad_input: Any) -> None:
    """Every malformed, partial, wrong-dtype, masked, or sentinel input must be rejected."""
    with pytest.raises(ZeroEvasionError):
        validate_prediction(bad_input)


@pytest.mark.parametrize(
    "exc", [RuntimeError("boom"), ZeroDivisionError("div0"), ValueError("bad")]
)
def test_evaluate_predictor_rejects_exceptions(exc: Exception) -> None:
    """Predictors raising any exception must hard-fail and never pass."""

    def bad_fn() -> np.ndarray:
        raise exc

    ok, grid, err = evaluate_predictor(bad_fn)
    assert ok is False
    assert grid is None
    assert err is not None
