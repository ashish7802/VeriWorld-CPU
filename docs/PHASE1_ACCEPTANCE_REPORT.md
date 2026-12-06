# VeriWorld-CPU Phase 1 — Acceptance Report

**Branch:** `audit/phase1-full-verification`  
**Phase 1 Acceptance Decision:** **NOT ACCEPTED**

## Summary
All Phase 1 software modules (`env_bridge.py`, `ledger.py`, `integrity.py`, `scorer.py`), schema constraints, adversarial tests, end-to-end `ls20` → SQLite integration, and static checks pass locally with **zero LLM calls** and **zero Phase 2–6 expansion**.

However, Phase 1 **cannot be accepted** because mandatory exit gates remain unmet:
1. **Headless Engine Performance (`> 1,500 FPS`):** **FAIL** on this Windows 11 host (`96.22 FPS` raw `arcengine` median, `102.53 FPS` `EngineBridge` wrapper median in `artifacts/benchmarks/engine_benchmark.json`).
2. **Phase 0 Linux / ZRAM Prerequisites:** Not present on this Windows 11 development machine.
3. **Remote GitHub Actions CI on `audit/phase1-full-verification`:** Pending PR creation and remote execution.

## Exit Gate Checklist
- [x] Engine Bridge integration works (`test_e2e_headless_engine_to_readonly_ledger`)
- [x] Every animation frame preserved & settled grid extracted (`64×64`, `uint8`, `0–15`)
- [x] `(row, col)` → `{"x": col, "y": row}` coordinates verified
- [x] Legal actions refresh dynamically & terminal metadata captured
- [x] SQLite schema matches manual (`regimes`, `rule_versions`, `events` with `step_idx INTEGER PRIMARY KEY`, `*_4bit`, `anim_frame_count`, `*_sha256`)
- [x] WAL, foreign keys, append-only triggers, `2,048`-byte lossless packing, `mode=ro` `OperationalError`
- [x] Zero-Evasion rejects all invalid shapes/dtypes/palette/`MaskedArray`/`UNVERIFIED`/exceptions
- [x] Post-run audit & six-metric scorer validated (with explicit `UNDEFINED`/`INVALID`/`VALID` states)
- [x] Zero LLM calls made in Phase 1
- [x] Local Ruff lint, Ruff format, and full pytest suite green
- [ ] Headless engine exceeds `1,500 FPS` (**FAIL**: `96.22–102.53 FPS` on Windows)
- [ ] GitHub Actions CI green on `audit/phase1-full-verification` (pending PR run)
