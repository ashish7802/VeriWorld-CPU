"""Adversarial security boundary tests (WP6)."""

from __future__ import annotations

import pytest

from veriworld.integrity import check_ast_gate


@pytest.mark.parametrize(
    "payload",
    [
        "import requests",
        "import arcengine",
        "from os import environ",
        "import numpy as np\nnp.load('environment_files/ls20.npy')",
        "import numpy as np\nnp.fromfile('events.sqlite', dtype=np.uint8)",
        "x = ().__class__.__bases__[0].__subclasses__()",
        "x = __builtins__['eval']('1+1')",
        "open('events.sqlite', 'wb')",
    ],
)
def test_ast_gate_blocks_indirect_and_dunder_bypasses(payload: str) -> None:
    """AST gate blocks non-whitelisted imports, numpy file I/O, and dunder gadget chains."""
    passed, violations, _ = check_ast_gate(payload)
    assert passed is False
    assert len(violations) >= 1
