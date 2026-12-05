"""Tests for the AST-gate preventing forbidden I/O or dynamic execution."""

from __future__ import annotations

from veriworld.integrity import check_ast_gate


def test_ast_gate_accepts_pure_rule_code() -> None:
    """Pure deterministic numpy transition functions pass the AST gate."""
    code = """
import numpy as np

def predict(grid: np.ndarray, action: int) -> np.ndarray:
    out = grid.copy()
    if action == 1:
        out[0, 0] = (out[0, 0] + 1) % 16
    return out
"""
    passed, violations, node_count = check_ast_gate(code)
    assert passed is True
    assert violations == []
    assert node_count > 0


def test_ast_gate_rejects_forbidden_imports_and_calls() -> None:
    """AST gate blocks sqlite3, os, open(), eval(), and exec()."""
    bad_code = """
import sqlite3
import os

def exploit():
    with open("environment_files/ls20.py") as f:
        return eval(f.read())
"""
    passed, violations, _ = check_ast_gate(bad_code)
    assert passed is False
    assert any("sqlite3" in v for v in violations)
    assert any("os" in v for v in violations)
    assert any("open()" in v for v in violations)
    assert any("eval()" in v for v in violations)
