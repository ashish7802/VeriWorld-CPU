"""Untrusted candidate gate: AST, MDL, replay, and process sandbox helpers."""

from __future__ import annotations

import ast
import hashlib
import importlib.util
from pathlib import Path

import numpy as np

from veriworld.integrity import validate_prediction
from veriworld.ledger import Ledger, unpack_grid

ALLOWED_MODULES = frozenset({"numpy", "math"})
FORBIDDEN_BUILTINS = frozenset({"eval", "exec", "open", "__import__", "getattr", "__subclasses__"})
MAX_AST_NODES = 350
MAX_COORDINATE_LITERALS = 3


def ast_gate(source_code: str) -> tuple[bool, list[str], int]:
    try:
        tree = ast.parse(source_code)
    except SyntaxError as exc:
        return False, [f"SyntaxError: {exc.msg}"], 0
    violations: list[str] = []
    node_count = sum(1 for _ in ast.walk(tree))
    if node_count > MAX_AST_NODES:
        violations.append(f"AST node count {node_count} exceeds {MAX_AST_NODES}")
    coordinates = 0
    step_comparisons = False
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.split(".")[0] not in ALLOWED_MODULES:
                    violations.append(f"Forbidden import: {alias.name}")
        if (
            isinstance(node, ast.ImportFrom)
            and node.module
            and node.module.split(".")[0] not in ALLOWED_MODULES
        ):
            violations.append(f"Forbidden import-from: {node.module}")
        if isinstance(node, ast.Attribute) and node.attr.startswith("__"):
            violations.append(f"Forbidden dunder attribute: {node.attr}")
        if isinstance(node, ast.Name) and node.id in FORBIDDEN_BUILTINS:
            violations.append(f"Forbidden builtin: {node.id}")
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id in FORBIDDEN_BUILTINS
        ):
            violations.append(f"Forbidden call: {node.func.id}")
        if isinstance(node, ast.Tuple) and len(node.elts) == 2:
            values = []
            for element in node.elts:
                if isinstance(element, ast.Constant) and isinstance(element.value, int):
                    values.append(element.value)
            if len(values) == 2 and all(0 <= value <= 63 for value in values):
                coordinates += 1
        if isinstance(node, ast.Compare):
            names = {child.id for child in ast.walk(node) if isinstance(child, ast.Name)}
            if "step" in names or "frame_hash" in names:
                step_comparisons = True
    if coordinates > MAX_COORDINATE_LITERALS:
        violations.append("Too many hardcoded 0..63 coordinate tuples")
    if step_comparisons:
        violations.append("Step-index/frame-hash branching is forbidden")
    return not violations, violations, node_count


def replay_candidate(
    candidate_path: str | Path, ledger_path: str | Path, regime_id: int
) -> tuple[bool, float, list[str]]:
    conn = Ledger.connect_readonly(ledger_path)
    try:
        rows = conn.execute(
            "SELECT prev_grid_4bit, action_id, click_x, click_y, next_grid_4bit "
            "FROM events WHERE regime_id=? ORDER BY step_idx",
            (regime_id,),
        ).fetchall()
    finally:
        conn.close()
    if not rows:
        return False, 0.0, ["No recorded transitions available for exact replay"]

    source = Path(candidate_path).read_text(encoding="utf-8")
    passed, violations, _ = ast_gate(source)
    if not passed:
        return False, 0.0, violations
    spec = importlib.util.spec_from_file_location("veriworld_candidate", candidate_path)
    if spec is None or spec.loader is None:
        return False, 0.0, ["Candidate module could not be loaded"]
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    step = getattr(module, "step", None)
    if not callable(step):
        return False, 0.0, ["Candidate missing step(...)"]
    matches = 0
    registers: dict[str, int] = {}
    init_registers = getattr(module, "init_registers", None)
    if callable(init_registers):
        registers = dict(init_registers())
    for row in rows:
        grid = unpack_grid(row["prev_grid_4bit"])
        click_rc = (
            (int(row["click_y"]), int(row["click_x"]))
            if row["click_x"] is not None and row["click_y"] is not None
            else None
        )
        try:
            predicted, new_registers = step(
                grid, int(row["action_id"]), registers, click_rc=click_rc
            )
            validate_prediction(predicted)
            registers = dict(new_registers)
        except Exception as exc:
            return False, matches / len(rows), [f"Replay exception: {exc}"]
        actual = unpack_grid(row["next_grid_4bit"])
        if np.array_equal(predicted, actual):
            matches += 1
    accuracy = matches / len(rows)
    return accuracy == 1.0, accuracy, [] if accuracy == 1.0 else ["Replay mismatch"]


def sha256_source(source_code: str) -> str:
    return hashlib.sha256(source_code.encode("utf-8")).hexdigest()
