"""Zero-Evasion prediction validation, post-run integrity audit, and AST gate."""

from __future__ import annotations

import ast
import re
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import Any

import numpy as np

GRID_HEIGHT = 64
GRID_WIDTH = 64
TOTAL_CELLS = GRID_HEIGHT * GRID_WIDTH
PALETTE_MIN = 0
PALETTE_MAX = 15

UNVERIFIED = object()

_ALLOWED_AST_MODULES = frozenset({"numpy", "math"})

_FORBIDDEN_AST_CALLS = frozenset(
    {
        "__import__",
        "compile",
        "delattr",
        "dir",
        "eval",
        "exec",
        "getattr",
        "globals",
        "hasattr",
        "locals",
        "open",
        "setattr",
        "vars",
    }
)

_FORBIDDEN_AST_ATTRS = frozenset(
    {
        "system",
        "popen",
        "exec",
        "eval",
        "load",
        "loads",
        "save",
        "savez",
        "savetxt",
        "loadtxt",
        "fromfile",
        "tofile",
        "genfromtxt",
        "memmap",
    }
)

_WRITE_SQL_PATTERN = re.compile(
    r"\b(INSERT|UPDATE|DELETE|REPLACE|ALTER|DROP|CREATE|ATTACH|DETACH|VACUUM)\b",
    re.IGNORECASE,
)

_GAME_SOURCE_PATTERN = re.compile(
    r"(?:"
    r"ls20\.py"
    r"|arcengine[/\\]games"
    r"|game_source"
    r"|ARCBaseGame"
    r"|\.\.[/\\](?:environment_files|games?)"
    r"|(?:open|io\.open|builtins\.open|codecs\.open|linecache\.getline)\s*\([^)]*(?:\.py|environment_files|games?)"
    r"|(?:read_text|read_bytes)\s*\("
    r"|(?:importlib\.import_module|__import__|execfile)\s*\([^)]*(?:ls20|games?|environment_files)"
    r"|\b(?:cat|head|tail|less|more|sed|awk|grep|rg|get-content|gc|type)\b[^\n]*(?:environment_files|games?[/\\][^\s]*\.py|ls20\.py)"
    r")",
    re.IGNORECASE,
)


class ZeroEvasionError(ValueError):
    """Raised when a predicted grid violates the Zero-Evasion contract."""


@dataclass(frozen=True, slots=True)
class AuditViolation:
    """Represents a single forbidden-access or tampering violation."""

    category: str
    detail: str
    source: str


def validate_prediction(prediction: Any) -> np.ndarray:
    """Validate that a prediction satisfies the strict Zero-Evasion contract.

    Contract:
    - Must be a numpy.ndarray (not None, UNVERIFIED, list, or MaskedArray).
    - Must have exact shape (64, 64) and dtype uint8.
    - All 4,096 cells must be in the inclusive palette range [0, 15].
    """
    if prediction is None or prediction is UNVERIFIED:
        raise ZeroEvasionError("Prediction cannot be None or UNVERIFIED.")
    if isinstance(prediction, str) and prediction.strip().upper() == "UNVERIFIED":
        raise ZeroEvasionError("Prediction cannot be UNVERIFIED.")
    if isinstance(prediction, np.ma.MaskedArray):
        raise ZeroEvasionError("MaskedArray predictions are forbidden; all 4,096 cells required.")
    if not isinstance(prediction, np.ndarray):
        raise ZeroEvasionError(
            f"Prediction must be a numpy.ndarray, got {type(prediction).__name__}."
        )
    if prediction.ndim != 2 or prediction.shape != (GRID_HEIGHT, GRID_WIDTH):
        raise ZeroEvasionError(
            f"Prediction must have shape ({GRID_HEIGHT}, {GRID_WIDTH}), got {prediction.shape}."
        )
    if prediction.dtype != np.uint8:
        raise ZeroEvasionError(f"Prediction dtype must be uint8, got {prediction.dtype}.")
    if prediction.size != TOTAL_CELLS:
        raise ZeroEvasionError(
            f"Prediction must contain {TOTAL_CELLS} cells, got {prediction.size}."
        )

    min_val = int(prediction.min())
    max_val = int(prediction.max())
    if min_val < PALETTE_MIN or max_val > PALETTE_MAX:
        raise ZeroEvasionError(
            f"Prediction cell values must be in [{PALETTE_MIN}, {PALETTE_MAX}], "
            f"got range [{min_val}, {max_val}]."
        )
    return prediction


def evaluate_predictor(
    predictor: Callable[..., Any], *args: Any, **kwargs: Any
) -> tuple[bool, np.ndarray | None, str | None]:
    """Run a predictor under Zero-Evasion enforcement.

    Exceptions, UNVERIFIED sentinels, and malformed grids are hard-rejected.
    """
    try:
        raw_prediction = predictor(*args, **kwargs)
    except Exception as exc:
        return False, None, f"Predictor raised {type(exc).__name__}: {exc}"

    try:
        validated = validate_prediction(raw_prediction)
    except ZeroEvasionError as exc:
        return False, None, str(exc)

    return True, validated, None


def audit_run(
    transcripts: Iterable[str],
    log_lines: Iterable[str] = (),
    *,
    denylist_paths: tuple[str, ...] = (
        "environment_files/",
        "environment_files\\",
        "arcengine/games/",
        "arcengine\\games\\",
    ),
) -> list[AuditViolation]:
    """Post-run forensic audit of transcripts and logs for forbidden access.

    Note:
        This is post-hoc forensic detection over recorded transcripts/logs, not
        a runtime filesystem sandbox. Actual runtime isolation must be enforced
        by OS/process permissions, read-only SQLite connections (mode=ro +
        query_only=ON), and check_ast_gate().
    """
    violations: list[AuditViolation] = []

    for source_name, entries in (("transcript", transcripts), ("log", log_lines)):
        for line in entries:
            lowered = line.lower()
            for blocked in denylist_paths:
                if blocked.lower() in lowered:
                    violations.append(
                        AuditViolation(
                            category="forbidden_file_access",
                            detail=f"Referenced deny-listed path {blocked!r}",
                            source=f"{source_name}: {line.strip()[:160]}",
                        )
                    )
                    break

            if _GAME_SOURCE_PATTERN.search(line):
                violations.append(
                    AuditViolation(
                        category="forbidden_game_source_read",
                        detail="Referenced game source code or internal game definition",
                        source=f"{source_name}: {line.strip()[:160]}",
                    )
                )

            if "events.sqlite" in lowered and (
                _WRITE_SQL_PATTERN.search(line)
                or "readonly database" in lowered
                or "write" in lowered
                or "mode=rw" in lowered
                or ("sqlite3.connect" in lowered and "mode=ro" not in lowered)
            ):
                violations.append(
                    AuditViolation(
                        category="forbidden_ledger_write",
                        detail="Attempted write or mutable access to events.sqlite",
                        source=f"{source_name}: {line.strip()[:160]}",
                    )
                )

    return violations


def check_ast_gate(source_code: str) -> tuple[bool, list[str], int]:
    """Verify synthesized rule source code contains no forbidden I/O or dynamic execution.

    Note:
        Static AST filtering is NOT an OS-level sandbox and cannot bound CPU time,
        memory allocation, or every possible Python runtime gadget. Actual execution
        of untrusted candidate code requires OS-level isolation (e.g. Linux prlimit).
    """
    try:
        tree = ast.parse(source_code)
    except SyntaxError as exc:
        return False, [f"SyntaxError: {exc.msg} (line {exc.lineno})"], 0

    violations: list[str] = []
    node_count = 0

    for node in ast.walk(tree):
        node_count += 1
        if isinstance(node, ast.Import):
            for alias in node.names:
                root_pkg = alias.name.split(".")[0]
                if root_pkg not in _ALLOWED_AST_MODULES:
                    violations.append(f"Forbidden import: {alias.name}")
        elif isinstance(node, ast.ImportFrom):
            root_pkg = (node.module or "").split(".")[0]
            if root_pkg not in _ALLOWED_AST_MODULES:
                violations.append(f"Forbidden import-from: {node.module}")
        elif isinstance(node, ast.Attribute):
            if node.attr.startswith("__") or node.attr in _FORBIDDEN_AST_ATTRS:
                violations.append(f"Forbidden attribute access: .{node.attr}")
        elif isinstance(node, ast.Name):
            if node.id.startswith("__"):
                violations.append(f"Forbidden dunder name: {node.id}")
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in _FORBIDDEN_AST_CALLS:
                violations.append(f"Forbidden call: {node.func.id}()")
            elif isinstance(node.func, ast.Attribute) and (
                node.func.attr.startswith("__") or node.func.attr in _FORBIDDEN_AST_ATTRS
            ):
                violations.append(f"Forbidden attribute call: .{node.func.attr}()")

    return len(violations) == 0, violations, node_count
