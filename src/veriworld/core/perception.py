"""Deterministic CPU perception, canonical sprite hashing, Hungarian matching & delta JSON."""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from scipy.ndimage import find_objects, label
from scipy.optimize import linear_sum_assignment

from veriworld.integrity import validate_prediction

STRUCT4 = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=np.int8)

EFFECT_ALPHABET = frozenset(
    {
        "no_change",
        "born",
        "gone",
        "move",
        "recolor",
        "rotate",
        "pixel_delta",
    }
)

_TOKEN_RE = re.compile(r"\w+|[^\w\s]")


@dataclass(frozen=True, slots=True)
class SpriteObject:
    """A single 4-connected non-background object extracted from a 64x64 grid."""

    sprite_type: str
    color: int
    bbox: tuple[int, int, int, int]  # (r0, c0, r1, c1) half-open
    area: int
    mask: np.ndarray  # boolean (h, w), read-only

    @property
    def pos(self) -> tuple[int, int]:
        """Top-left (row, col) coordinate."""
        return (self.bbox[0], self.bbox[1])

    @property
    def size(self) -> tuple[int, int]:
        """(height, width) of the tight bounding box."""
        return (self.bbox[2] - self.bbox[0], self.bbox[3] - self.bbox[1])


@dataclass(frozen=True, slots=True)
class ObjectDelta:
    """Classified transition for one object between two frames."""

    sprite_type: str
    color: int
    from_pos: tuple[int, int] | None
    to_pos: tuple[int, int] | None
    effect: str
    dr: int
    dc: int
    nbrs_r2: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class FrameDelta:
    """Complete object-level diff between two consecutive frames."""

    step_idx: int
    action_name: str
    level_idx: int
    anim_frames: int
    deltas: tuple[ObjectDelta, ...]
    born: tuple[ObjectDelta, ...]
    gone: tuple[ObjectDelta, ...]


def detect_background(grid: np.ndarray) -> int:
    """Detect dominant background color in [0, 15] using np.bincount."""
    validated = validate_prediction(grid)
    counts = np.bincount(validated.ravel(), minlength=16)
    return int(np.argmax(counts))


def canonical_sprite_hash(color: int, mask: np.ndarray) -> str:
    """Compute deterministic blake2b(digest_size=8) hash from (color, h, w, packed_mask)."""
    h, w = mask.shape
    packed = np.packbits(mask.astype(np.uint8, copy=False)).tobytes()
    payload = f"{color}:{h}:{w}:".encode("ascii") + packed
    digest = hashlib.blake2b(payload, digest_size=8).hexdigest()
    return f"spr_{digest}"


def extract_objects(
    grid: np.ndarray, *, background_color: int | None = None
) -> tuple[int, list[SpriteObject]]:
    """Extract deterministic 4-connected non-background SpriteObjects from a 64x64 uint8 grid."""
    validated = validate_prediction(grid)
    bg = detect_background(validated) if background_color is None else int(background_color)

    objects: list[SpriteObject] = []
    present_colors = np.unique(validated)
    for raw_color in present_colors:
        color = int(raw_color)
        if color == bg:
            continue
        binary = validated == color
        labeled, num_features = label(binary, structure=STRUCT4)
        if num_features == 0:
            continue
        slices = find_objects(labeled)
        for comp_idx, slc in enumerate(slices, start=1):
            if slc is None:
                continue
            r_slc, c_slc = slc
            submask = (labeled[r_slc, c_slc] == comp_idx).copy()
            submask.setflags(write=False)
            area = int(np.count_nonzero(submask))
            bbox = (int(r_slc.start), int(c_slc.start), int(r_slc.stop), int(c_slc.stop))
            spr_type = canonical_sprite_hash(color, submask)
            objects.append(
                SpriteObject(
                    sprite_type=spr_type,
                    color=color,
                    bbox=bbox,
                    area=area,
                    mask=submask,
                )
            )

    objects.sort(key=lambda o: (o.bbox[0], o.bbox[1], o.color, o.sprite_type, o.area))
    return bg, objects


def _chebyshev_bbox_distance(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> int:
    """Compute Chebyshev distance between two half-open bounding boxes."""
    r_gap = max(0, a[0] - (b[2] - 1), b[0] - (a[2] - 1))
    c_gap = max(0, a[1] - (b[3] - 1), b[1] - (a[3] - 1))
    return max(r_gap, c_gap)


def _neighbors_r2(target: SpriteObject, all_objects: Sequence[SpriteObject]) -> tuple[str, ...]:
    """Return sorted unique sprite_types within Chebyshev radius <= 2."""
    nbrs: set[str] = set()
    for other in all_objects:
        if other is target:
            continue
        if _chebyshev_bbox_distance(target.bbox, other.bbox) <= 2:
            nbrs.add(other.sprite_type)
    return tuple(sorted(nbrs))


def _classify_pair(prev: SpriteObject, nxt: SpriteObject) -> str:
    """Classify a matched object pair into the 7-symbol effect alphabet."""
    if prev.color == nxt.color and prev.sprite_type == nxt.sprite_type and prev.bbox == nxt.bbox:
        return "no_change"

    if prev.color == nxt.color and prev.sprite_type == nxt.sprite_type:
        return "move"

    if prev.size == nxt.size and np.array_equal(prev.mask, nxt.mask) and prev.color != nxt.color:
        return "recolor"

    if prev.color == nxt.color:
        for k in (1, 2, 3):
            rotated = np.rot90(prev.mask, k=k)
            if rotated.shape == nxt.mask.shape and np.array_equal(rotated, nxt.mask):
                return "rotate"

    return "pixel_delta"


def diff_frames(
    prev_grid: np.ndarray,
    next_grid: np.ndarray,
    *,
    step_idx: int = 0,
    action_name: str = "ACTION1",
    level_idx: int = 0,
    anim_frames: int = 1,
) -> FrameDelta:
    """Match objects across two frames via Hungarian assignment and classify deltas."""
    bg_prev, prev_objs = extract_objects(prev_grid)
    _, next_objs = extract_objects(next_grid, background_color=bg_prev)

    m, n = len(prev_objs), len(next_objs)
    matched_prev: set[int] = set()
    matched_next: set[int] = set()
    changed_deltas: list[ObjectDelta] = []

    if m > 0 and n > 0:
        prev_pos = np.array([o.pos for o in prev_objs], dtype=np.float64)
        next_pos = np.array([o.pos for o in next_objs], dtype=np.float64)
        manhattan = np.abs(prev_pos[:, None, 0] - next_pos[None, :, 0]) + np.abs(
            prev_pos[:, None, 1] - next_pos[None, :, 1]
        )

        prev_types = np.array([o.sprite_type for o in prev_objs], dtype=object)
        next_types = np.array([o.sprite_type for o in next_objs], dtype=object)
        hash_mismatch = (prev_types[:, None] != next_types[None, :]).astype(np.float64) * 5.0

        prev_colors = np.array([o.color for o in prev_objs], dtype=np.int64)
        next_colors = np.array([o.color for o in next_objs], dtype=np.int64)
        color_mismatch = (prev_colors[:, None] != next_colors[None, :]).astype(np.float64) * 10.0

        cost_matrix = manhattan + hash_mismatch + color_mismatch
        row_ind, col_ind = linear_sum_assignment(cost_matrix)

        for r_i, c_j in zip(row_ind.tolist(), col_ind.tolist(), strict=True):
            matched_prev.add(r_i)
            matched_next.add(c_j)
            p_obj = prev_objs[r_i]
            n_obj = next_objs[c_j]
            effect = _classify_pair(p_obj, n_obj)
            if effect != "no_change":
                dr = n_obj.bbox[0] - p_obj.bbox[0]
                dc = n_obj.bbox[1] - p_obj.bbox[1]
                changed_deltas.append(
                    ObjectDelta(
                        sprite_type=n_obj.sprite_type,
                        color=n_obj.color,
                        from_pos=p_obj.pos,
                        to_pos=n_obj.pos,
                        effect=effect,
                        dr=dr,
                        dc=dc,
                        nbrs_r2=_neighbors_r2(n_obj, next_objs),
                    )
                )

    born_list = [
        ObjectDelta(
            sprite_type=next_objs[j].sprite_type,
            color=next_objs[j].color,
            from_pos=None,
            to_pos=next_objs[j].pos,
            effect="born",
            dr=0,
            dc=0,
            nbrs_r2=_neighbors_r2(next_objs[j], next_objs),
        )
        for j in range(n)
        if j not in matched_next
    ]

    gone_list = [
        ObjectDelta(
            sprite_type=prev_objs[i].sprite_type,
            color=prev_objs[i].color,
            from_pos=prev_objs[i].pos,
            to_pos=None,
            effect="gone",
            dr=0,
            dc=0,
            nbrs_r2=_neighbors_r2(prev_objs[i], prev_objs),
        )
        for i in range(m)
        if i not in matched_prev
    ]

    return FrameDelta(
        step_idx=step_idx,
        action_name=action_name,
        level_idx=level_idx,
        anim_frames=anim_frames,
        deltas=tuple(changed_deltas),
        born=tuple(born_list),
        gone=tuple(gone_list),
    )


def diff_animation_sequence(
    prev_grid: np.ndarray,
    animation_frames: Sequence[np.ndarray],
    *,
    step_idx: int = 0,
    action_name: str = "ACTION1",
    level_idx: int = 0,
) -> list[FrameDelta]:
    """Preserve animation frame ordering and compute sequential frame-to-frame deltas."""
    if not animation_frames:
        raise ValueError("animation_frames must contain at least one frame.")
    results: list[FrameDelta] = []
    cur = prev_grid
    total_anim = len(animation_frames)
    for frame in animation_frames:
        results.append(
            diff_frames(
                cur,
                frame,
                step_idx=step_idx,
                action_name=action_name,
                level_idx=level_idx,
                anim_frames=total_anim,
            )
        )
        cur = frame
    return results


def _delta_to_dict(d: ObjectDelta) -> dict[str, object]:
    out: dict[str, object] = {
        "type": d.sprite_type,
        "color": d.color,
        "effect": d.effect,
    }
    if d.from_pos is not None:
        out["from"] = [d.from_pos[0], d.from_pos[1]]
    if d.to_pos is not None:
        out["to"] = [d.to_pos[0], d.to_pos[1]]
    if d.effect in {"move", "pixel_delta"}:
        out["dr"] = d.dr
        out["dc"] = d.dc
    out["nbrs_r2"] = list(d.nbrs_r2)
    return out


def serialize_delta_json(frame_delta: FrameDelta) -> str:
    """Serialize changed objects and immediate neighbors into compact JSON without truncation."""
    payload = {
        "step": frame_delta.step_idx,
        "action": frame_delta.action_name,
        "level": frame_delta.level_idx,
        "deltas": [_delta_to_dict(d) for d in frame_delta.deltas],
        "born": [_delta_to_dict(b) for b in frame_delta.born],
        "gone": [_delta_to_dict(g) for g in frame_delta.gone],
        "anim_frames": frame_delta.anim_frames,
    }
    return json.dumps(payload, separators=(",", ":"))


def estimate_token_count(serialized_json: str) -> dict[str, int]:
    """Report byte length and explicit heuristic token counts (no LLM tokenizer invoked)."""
    byte_length = len(serialized_json.encode("utf-8"))
    regex_tokens = len(_TOKEN_RE.findall(serialized_json))
    char4_tokens = math.ceil(len(serialized_json) / 4)
    return {
        "byte_length": byte_length,
        "regex_tokens": regex_tokens,
        "char4_tokens": char4_tokens,
    }
