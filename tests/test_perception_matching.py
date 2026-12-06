"""Tests for Hungarian frame matching, 7-effect classification, and compact delta JSON."""

from __future__ import annotations

import json

import numpy as np

from veriworld.core.perception import (
    EFFECT_ALPHABET,
    diff_animation_sequence,
    diff_frames,
    estimate_token_count,
    serialize_delta_json,
)


def test_move_with_neighbors_and_compact_token_budget() -> None:
    """Movement emits 'move' with dr/dc, captures nbrs_r2, and stays well under 200 tokens."""
    prev_grid = np.zeros((64, 64), dtype=np.uint8)
    prev_grid[12:14, 18:20] = 3  # moving sprite
    prev_grid[12:14, 22:24] = 5  # nearby wall within Chebyshev distance 2

    next_grid = np.zeros((64, 64), dtype=np.uint8)
    next_grid[12:14, 20:22] = 3  # moved dc = +2
    next_grid[12:14, 22:24] = 5  # unchanged wall

    delta = diff_frames(prev_grid, next_grid, step_idx=14, action_name="ACTION4", level_idx=0)
    assert len(delta.deltas) == 1
    assert delta.born == ()
    assert delta.gone == ()
    d = delta.deltas[0]
    assert d.effect == "move"
    assert d.from_pos == (12, 18)
    assert d.to_pos == (12, 20)
    assert (d.dr, d.dc) == (0, 2)
    assert len(d.nbrs_r2) == 1

    js = serialize_delta_json(delta)
    parsed = json.loads(js)
    assert parsed["step"] == 14
    assert parsed["action"] == "ACTION4"
    assert len(parsed["deltas"]) == 1

    tok = estimate_token_count(js)
    assert tok["byte_length"] == len(js.encode("utf-8"))
    assert tok["char4_tokens"] < 200
    assert tok["regex_tokens"] < 200


def test_born_and_gone_classification() -> None:
    """Unmatched objects in next/prev frames classify as 'born' and 'gone'."""
    g0 = np.zeros((64, 64), dtype=np.uint8)
    g1 = np.zeros((64, 64), dtype=np.uint8)
    g1[10:12, 10:12] = 7

    d_born = diff_frames(g0, g1)
    assert len(d_born.born) == 1
    assert d_born.born[0].effect == "born"
    assert d_born.gone == ()

    d_gone = diff_frames(g1, g0)
    assert len(d_gone.gone) == 1
    assert d_gone.gone[0].effect == "gone"
    assert d_gone.born == ()


def test_recolor_rotate_and_pixel_delta() -> None:
    """Verify 'recolor', 'rotate', and 'pixel_delta' classifications."""
    # Recolor: same 2x3 L-shape, color 2 -> 6
    g_a = np.zeros((64, 64), dtype=np.uint8)
    g_a[10, 10:13] = 2
    g_a[11, 10] = 2

    g_recolor = np.zeros((64, 64), dtype=np.uint8)
    g_recolor[10, 10:13] = 6
    g_recolor[11, 10] = 6
    assert diff_frames(g_a, g_recolor).deltas[0].effect == "recolor"

    # Rotate: same color 2, rotated 90 degrees clockwise
    g_rot = np.zeros((64, 64), dtype=np.uint8)
    g_rot[10:13, 11] = 2
    g_rot[10, 10] = 2
    assert diff_frames(g_a, g_rot).deltas[0].effect == "rotate"

    # Pixel delta: same color 2, different non-rotation shape
    g_pix = np.zeros((64, 64), dtype=np.uint8)
    g_pix[10:13, 10:13] = 2
    assert diff_frames(g_a, g_pix).deltas[0].effect == "pixel_delta"


def test_animation_sequence_ordering_and_determinism() -> None:
    """diff_animation_sequence preserves exact frame order and produces deterministic output."""
    f0 = np.zeros((64, 64), dtype=np.uint8)
    f0[10, 10] = 1
    f1 = np.zeros((64, 64), dtype=np.uint8)
    f1[10, 11] = 1
    f2 = np.zeros((64, 64), dtype=np.uint8)
    f2[10, 12] = 1

    seq1 = diff_animation_sequence(f0, [f1, f2], step_idx=3, action_name="ACTION4")
    seq2 = diff_animation_sequence(f0, [f1, f2], step_idx=3, action_name="ACTION4")
    assert len(seq1) == 2
    assert seq1[0].deltas[0].to_pos == (10, 11)
    assert seq1[1].deltas[0].to_pos == (10, 12)
    assert seq1[0].anim_frames == 2
    assert [serialize_delta_json(x) for x in seq1] == [serialize_delta_json(x) for x in seq2]
    assert len(EFFECT_ALPHABET) == 7
