# Testing Guide (Phase 1)

## Test Suites
- `tests/test_env_bridge.py` & `tests/test_env_bridge_adversarial.py`: EngineBridge invariants, animation frame preservation, `(row, col) -> (x, y)` conversion, terminal states, and malformed/exception mocks (explicitly labeled as mocks).
- `tests/test_e2e_engine_to_ledger.py`: Full 15-step integration test using real headless `ls20` and real on-disk SQLite WAL + `mode=ro` isolation.
- `tests/test_ledger_ro.py` & `tests/test_ledger_adversarial.py`: Exact schema verification, 2,000-grid randomized lossless 4-bit packing, corruption/FK/duplicate rejections, WAL concurrency, and `OperationalError` on read-only writes.
- `tests/test_zero_evasion.py` & `tests/test_zero_evasion_adversarial.py`: Parametrized red-team suite for ragged shapes, invalid dtypes, out-of-palette values, `NaN`/`inf`, `MaskedArray`, `UNVERIFIED`, and exception-raising predictors.
- `tests/test_ast_gate.py` & `tests/test_security_boundary.py`: Static AST whitelist and dunder/`numpy` file-I/O bypass tests.
- `tests/test_scorer.py`: Level-weighted squared RHAE ($1.15$ cap, $5\times$ budget), off-log vs replay separation, `UNDEFINED`/`INVALID`/`VALID` states, and zero-LLM accounting.

## Commands
```bash
uv run ruff check .
uv run ruff format --check .
uv run pytest -q tests/test_ledger_ro.py tests/test_zero_evasion.py tests/test_ast_gate.py
uv run pytest -v
```
