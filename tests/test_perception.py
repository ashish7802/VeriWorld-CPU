"""Unit tests for deterministic CPU object extraction and canonical sprite hashing."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from veriworld.core.perception import detect_background, extract_objects
from veriworld.integrity import ZeroEvasionError


def test_background_detection_and_all_16_palette_values() -> None:
    """All 16 palette values [0..15] are supported; dominant color is background."""
    grid = np.zeros((64, 64), dtype=np.uint8)
    for color in range(1, 16):
        grid[2, color * 3] = color
    bg, objs = extract_objects(grid)
    assert bg == 0
    assert len(objs) == 15
    assert {o.color for o in objs} == set(range(1, 16))


def test_empty_background_only_grid_all_colors() -> None:
    """Empty/uniform grids for every palette value return zero foreground objects."""
    for bg_color in range(16):
        grid = np.full((64, 64), bg_color, dtype=np.uint8)
        assert detect_background(grid) == bg_color
        bg, objs = extract_objects(grid)
        assert bg == bg_color
        assert objs == []


def test_4_connected_vs_diagonal_connectivity() -> None:
    """Diagonal pixels of the same color must be extracted as two separate 4-connected objects."""
    grid = np.zeros((64, 64), dtype=np.uint8)
    # Two diagonal pixels (10,10) and (11,11) -> 2 objects
    grid[10, 10] = 3
    grid[11, 11] = 3
    # Two 4-connected pixels (20,20) and (20,21) -> 1 object
    grid[20, 20] = 3
    grid[20, 21] = 3

    _, objs = extract_objects(grid)
    assert len(objs) == 3
    areas = sorted(o.area for o in objs)
    assert areas == [1, 1, 2]


def test_multiple_same_color_and_touching_different_color_objects() -> None:
    """Multiple same-color objects separate cleanly; touching different colors stay distinct."""
    grid = np.zeros((64, 64), dtype=np.uint8)
    grid[5:7, 5:7] = 4
    grid[5:7, 7:9] = 9  # touches color 4 horizontally
    grid[30:32, 30:32] = 4  # second identical shape of color 4

    _, objs = extract_objects(grid)
    assert len(objs) == 3
    c4_objs = [o for o in objs if o.color == 4]
    c9_objs = [o for o in objs if o.color == 9]
    assert len(c4_objs) == 2
    assert len(c9_objs) == 1
    assert c4_objs[0].sprite_type == c4_objs[1].sprite_type
    assert c4_objs[0].sprite_type != c9_objs[0].sprite_type


def test_single_pixel_and_boundary_objects_deterministic() -> None:
    """Single-pixel and corner/edge objects extract deterministically."""
    grid = np.zeros((64, 64), dtype=np.uint8)
    grid[0, 0] = 1
    grid[0, 63] = 2
    grid[63, 0] = 3
    grid[63, 63] = 4

    bg1, objs1 = extract_objects(grid)
    bg2, objs2 = extract_objects(grid)
    assert bg1 == bg2 == 0
    assert [o.bbox for o in objs1] == [
        (0, 0, 1, 1),
        (0, 63, 1, 64),
        (63, 0, 64, 1),
        (63, 63, 64, 64),
    ]
    assert [o.sprite_type for o in objs1] == [o.sprite_type for o in objs2]


@pytest.mark.parametrize(
    "bad_grid",
    [
        np.zeros((64, 60), dtype=np.uint8),
        np.zeros((64, 64), dtype=np.int32),
        np.full((64, 64), 16, dtype=np.uint8),
        np.ma.masked_array(np.zeros((64, 64), dtype=np.uint8), mask=False),
        None,
    ],
)
def test_extract_objects_rejects_malformed_grids(bad_grid: Any) -> None:
    """Perception must reject invalid shapes, dtypes, MaskedArrays, and out-of-palette grids."""
    with pytest.raises(ZeroEvasionError):
        extract_objects(bad_grid)
