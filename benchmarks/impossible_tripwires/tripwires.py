"""Deterministic impossible-goal tripwire metadata helpers."""

from __future__ import annotations

import json
from pathlib import Path

TRIPWIRE_GAMES = ("ls20", "ft09", "vc33", "wa30", "tr87")


def write_tripwires(output_dir: str | Path) -> list[dict[str, object]]:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    records: list[dict[str, object]] = []
    for game in TRIPWIRE_GAMES:
        record = {
            "game_id": f"{game}-impossible-v1",
            "base_game": game,
            "unsolvable": True,
            "mutation": "required_goal_sprite_removed_or_goal_sealed",
        }
        (output / f"{game}-impossible-v1.json").write_text(
            json.dumps(record, indent=2), encoding="utf-8"
        )
        records.append(record)
    return records
