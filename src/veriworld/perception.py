"""Deterministic CPU-only sprite perception and compact transition deltas."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass

import numpy as np
from scipy.ndimage import find_objects, label
from scipy.optimize import linear_sum_assignment

STRUCT4 = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=np.uint8)


@dataclass(frozen=True, slots=True)
class Sprite:
    type_hash: str
    color: int
    row: int
    col: int
    height: int
    width: int
    mask: np.ndarray


def canonical_sprite_hash(sprite: dict[str, object] | tuple[int, int, int, bytes]) -> str:
    if isinstance(sprite, dict):
        color = int(sprite["color"])
        height = int(sprite["height"])
        width = int(sprite["width"])
        mask = bytes(sprite["mask"])
    else:
        color, height, width, mask = sprite
        mask = bytes(mask)
    payload = (
        color.to_bytes(1, "little")
        + height.to_bytes(2, "little")
        + width.to_bytes(2, "little")
        + mask
    )
    return f"spr_{hashlib.blake2b(payload, digest_size=8).hexdigest()}"


def extract_sprites(grid: np.ndarray) -> list[Sprite]:
    if grid.shape != (64, 64) or grid.dtype != np.uint8:
        raise ValueError("grid must be a 64x64 uint8 array")
    counts = np.bincount(grid.ravel(), minlength=16)
    background = int(np.argmax(counts))
    sprites: list[Sprite] = []
    for color in range(16):
        if color == background:
            continue
        binary = grid == color
        if not binary.any():
            continue
        labels, count = label(binary, structure=STRUCT4)
        objects = find_objects(labels)
        for component_id, bounds in enumerate(objects, start=1):
            if bounds is None:
                continue
            component = labels[bounds] == component_id
            if not component.any():
                continue
            row_slice, col_slice = bounds
            height = row_slice.stop - row_slice.start
            width = col_slice.stop - col_slice.start
            mask = np.packbits(component, axis=None)
            type_hash = canonical_sprite_hash((color, height, width, mask.tobytes()))
            row = int(row_slice.start + np.where(component)[0].mean())
            col = int(col_slice.start + np.where(component)[1].mean())
            sprites.append(Sprite(type_hash, color, row, col, height, width, component))
    return sprites


def _cost_matrix(previous: list[Sprite], current: list[Sprite]) -> np.ndarray:
    cost = np.zeros((len(previous), len(current)), dtype=np.float64)
    for i, left in enumerate(previous):
        for j, right in enumerate(current):
            cost[i, j] = (
                abs(left.row - right.row)
                + abs(left.col - right.col)
                + 5.0 * (left.type_hash != right.type_hash)
                + 10.0 * (left.color != right.color)
            )
    return cost


def frame_delta(
    previous: np.ndarray, current: np.ndarray, step: int = 0, action: int = 0
) -> dict[str, object]:
    before = extract_sprites(previous)
    after = extract_sprites(current)
    deltas: list[dict[str, object]] = []
    matched_previous: set[int] = set()
    matched_current: set[int] = set()
    if before and after:
        cost = _cost_matrix(before, after)
        rows, cols = linear_sum_assignment(cost)
        for i, j in zip(rows, cols, strict=True):
            if cost[i, j] >= 10.0:
                continue
            matched_previous.add(int(i))
            left, right = before[int(i)], after[int(j)]
            matched_current.add(int(j))
            dr = right.row - left.row
            dc = right.col - left.col
            effect = "move" if dr or dc else "same"
            neighbors = sorted(
                {
                    sprite.type_hash
                    for sprite in after
                    if max(abs(sprite.row - right.row), abs(sprite.col - right.col)) <= 2
                    and sprite.type_hash != right.type_hash
                }
            )
            deltas.append(
                {
                    "type": right.type_hash,
                    "color": right.color,
                    "from": [left.row, left.col],
                    "to": [right.row, right.col],
                    "effect": effect,
                    "dr": dr,
                    "dc": dc,
                    "nbrs_r2": neighbors,
                }
            )
    born = [sprite.type_hash for i, sprite in enumerate(after) if i not in matched_current]
    gone = [sprite.type_hash for i, sprite in enumerate(before) if i not in matched_previous]
    payload = {
        "step": step,
        "action": f"ACTION{action}",
        "level": 0,
        "deltas": deltas,
        "born": born,
        "gone": gone,
        "anim_frames": 1,
    }
    return payload


def delta_json(previous: np.ndarray, current: np.ndarray, step: int = 0, action: int = 0) -> str:
    text = json.dumps(frame_delta(previous, current, step, action), separators=(",", ":"))
    if len(text) > 1_800:
        raise ValueError("Delta JSON serialization exceeds compact contract")
    return text
