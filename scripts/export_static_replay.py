"""Export ledger traces to compact static replay JSON."""

from __future__ import annotations

import argparse
import json
import sqlite3
from pathlib import Path


def export_ledger(db_path: Path, output: Path) -> dict[str, object]:
    conn = sqlite3.connect(f"file:{db_path.resolve().as_posix()}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    rows = conn.execute(
        "SELECT step_idx, action_id, exact_match, pred_sha256, actual_sha256 "
        "FROM events ORDER BY step_idx"
    ).fetchall()
    conn.close()
    payload = {
        "game": db_path.parent.name,
        "steps": [dict(row) for row in rows],
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", default="runs")
    parser.add_argument("--output", default="demo_space/replays")
    args = parser.parse_args()
    for db_path in Path(args.runs).glob("*/events.sqlite"):
        export_ledger(db_path, Path(args.output) / f"{db_path.parent.name}.json")


if __name__ == "__main__":
    main()
