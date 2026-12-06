# VeriWorld-CPU — Phase 1: Trusted Core Foundation

> **Status:** Phase 1 Verification & Compliance Audit (`audit/phase1-full-verification`)  
> **Acceptance Gate:** **NOT ACCEPTED** (see [docs/PHASE1_ACCEPTANCE_REPORT.md](docs/PHASE1_ACCEPTANCE_REPORT.md) — headless FPS on Windows is `96.22–102.53 FPS`, below the `> 1,500 FPS` Linux target, and Phase 0 Linux/ZRAM prerequisites are not present on this Windows host).

## What Is Implemented (Phase 1 Scope Only)
- **Engine Bridge** (`src/veriworld/env_bridge.py`): Headless offline ARC-AGI-3 adapter (`EngineBridge`, `StepRecord`) preserving all animation frames, extracting `64×64` `uint8` (`0–15`) settled grids, converting internal `(row, col)` to engine `{"x": col, "y": row}` for `ACTION6`, refreshing `available_actions` dynamically, and validating predictions under Zero-Evasion before stepping.
- **Bi-Temporal SQLite Ledger** (`src/veriworld/ledger.py`): Append-only WAL SQLite ledger (`regimes`, `rule_versions`, `events`) with lossless 4-bit `2,048`-byte grid packing (`pack_grid`, `unpack_grid`), SHA-256 hashes, `BEFORE UPDATE`/`DELETE` triggers, and strict `mode=ro` + `PRAGMA query_only=ON` read-only connections.
- **Zero-Evasion, AST Gate & Integrity Audit** (`src/veriworld/integrity.py`): Strict `(64, 64)` `uint8` `[0, 15]` validation (`validate_prediction`, `evaluate_predictor`), forensic transcript/log auditing (`audit_run`), and static AST whitelist (`check_ast_gate`).
- **Six-Metric Scorer** (`src/veriworld/scorer.py`): Computes level-weighted RHAE ($E_e$ with `1.15` cap and `5×` budget cutoff), off-log exact transition accuracy (separated from historical replay accuracy), first-goal hypothesis accuracy, Zero-Evasion coverage rate, drift retention ratio, and token/cost + CPU wall-clock seconds, with explicit `UNDEFINED` / `INVALID` / `VALID` states.
- **Benchmark & CI** (`scripts/benchmark_engine.py`, `.github/workflows/ci.yml`): Reproducible FPS benchmark and GitHub Actions CI (`ubuntu-latest`, Python 3.12, `astral-sh/setup-uv@v10.4.0`, `ruff`, `pytest`).

**Zero LLM calls** are made in Phase 1, and **no untrusted candidate code is executed**. Phases 2–6 are intentionally excluded from this branch.

## Local Reproduction
```bash
uv sync --locked
uv run ruff check .
uv run ruff format --check .
uv run pytest -q tests/test_ledger_ro.py tests/test_zero_evasion.py tests/test_ast_gate.py
uv run pytest -v
uv run python scripts/benchmark_engine.py --warmup 100 --windows 5 --steps-per-window 300
```

## Documentation
- [Phase 1 Traceability Matrix](docs/PHASE1_TRACEABILITY_MATRIX.md)
- [Security Threat Model](docs/SECURITY_THREAT_MODEL.md)
- [Testing Guide](docs/TESTING.md)
- [Benchmarking Guide](docs/BENCHMARKING.md)
- [Phase 1 Acceptance Report](docs/PHASE1_ACCEPTANCE_REPORT.md)
