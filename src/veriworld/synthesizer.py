"""CEGIS counterexample selection and isolated candidate synthesis."""

from __future__ import annotations

import ast
import json
from pathlib import Path
from sqlite3 import Row

from veriworld.gate import replay_candidate, sha256_source
from veriworld.ledger import Ledger
from veriworld.llm_router import propose_patches


def _extract_source(response_text: str) -> str:
    text = response_text.strip()
    if "```python" in text:
        text = text.split("```python", 1)[1].split("```", 1)[0]
    elif "```" in text:
        text = text.split("```", 1)[1].split("```", 1)[0]
    return text.strip()


def select_contrasting_pairs(
    db_path: str | Path, regime_id: int, limit: int = 3
) -> list[dict[str, object]]:
    conn = Ledger.connect_readonly(db_path)
    try:
        rows = conn.execute(
            "SELECT step_idx, action_id, prev_grid_4bit, next_grid_4bit "
            "FROM events WHERE regime_id=? AND is_first_seen=1 "
            "ORDER BY step_idx",
            (regime_id,),
        ).fetchall()
    finally:
        conn.close()
    pairs: list[dict[str, object]] = []
    grouped: dict[int, list[Row]] = {}
    for row in rows:
        grouped.setdefault(int(row["action_id"]), []).append(row)
    for action_id, action_rows in grouped.items():
        if len(action_rows) < 2:
            continue
        first, second = action_rows[0], action_rows[-1]
        pairs.append(
            {
                "action": action_id,
                "before": first["prev_grid_4bit"].hex()[:32],
                "outcome_a": first["next_grid_4bit"].hex()[:32],
                "contrast_before": second["prev_grid_4bit"].hex()[:32],
                "outcome_b": second["next_grid_4bit"].hex()[:32],
            }
        )
        if len(pairs) >= limit:
            break
    return pairs


def cegis_repair(
    db_path: str | Path,
    regime_id: int,
    workspace: str | Path,
    mode: str = "free_api",
    rounds: int = 3,
) -> dict[str, object]:
    workspace = Path(workspace)
    workspace.mkdir(parents=True, exist_ok=True)
    candidate_path = workspace / "candidate_model.py"
    pairs = select_contrasting_pairs(db_path, regime_id)
    prompt = (
        "Generate a deterministic candidate_model.py. Use only numpy and math. "
        "Implement init_registers(), step(grid, action, registers, click_rc=None), "
        "and goal_reached(...). Keep under 350 AST nodes. "
        "Use these contrasting transitions:\n" + json.dumps(pairs, separators=(",", ":"))
    )
    for _ in range(rounds):
        responses = propose_patches(prompt, n=4, mode=mode)
        for response in responses:
            source = _extract_source(response.text)
            candidate_path.write_text(source, encoding="utf-8")
            passed, accuracy, violations = replay_candidate(candidate_path, db_path, regime_id)
            if passed:
                ledger = Ledger(db_path)
                try:
                    ro = Ledger.connect_readonly(db_path)
                    try:
                        created_step = max(
                            (
                                int(row["step_idx"])
                                for row in ro.execute("SELECT step_idx FROM events").fetchall()
                            ),
                            default=0,
                        )
                    finally:
                        ro.close()
                    ledger.record_rule_version(
                        regime_id=regime_id,
                        source_code=source,
                        ast_nodes=sum(1 for _ in ast.walk(ast.parse(source))),
                        exact_replay_acc=1.0,
                        off_log_acc=accuracy,
                        created_step=created_step,
                    )
                finally:
                    ledger.close()
                return {
                    "passed": True,
                    "source_sha256": sha256_source(source),
                    "provider": response.provider,
                    "candidate": str(candidate_path),
                    "replay_accuracy": accuracy,
                }
    return {
        "passed": False,
        "candidate": str(candidate_path),
        "violations": ["No exact replay candidate after repair rounds"],
    }
