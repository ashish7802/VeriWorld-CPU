# VeriWorld-CPU Phase 1 — Acceptance Report

**Branch:** `audit/phase1-full-verification`  
**PR:** https://github.com/ashish7802/VeriWorld-CPU/pull/2  
**Phase 1 Acceptance Decision:** **NOT ACCEPTED**

## Summary
All Phase 1 core modules (`env_bridge.py`, `ledger.py`, `integrity.py`, `scorer.py`), schema constraints, RHAE formula verification, adversarial tests, 15-step real `ls20` → SQLite E2E integration, and static checks pass locally with **zero LLM calls** and **zero Phase 2–6 expansion**.

However, Phase 1 **remains NOT ACCEPTED** because mandatory exit gates are unmet:
1. **Headless Engine Performance (`> 1,500 FPS`):** **FAIL** on Windows 11 under controlled equivalent-action benchmarking (`786.38 FPS` raw `arcengine`, `887.44 FPS` `Arcade` wrapper, `842.96 FPS` `EngineBridge` median in `artifacts/benchmarks/engine_benchmark.json`).
2. **Phase 0 Linux / ZRAM Prerequisites:** Not met on this Windows 11 host (`scripts/check_phase0_environment.sh`).
3. **CI vs. Cached `ls20` Integration:** In PR #2 Run `47614149076` (commit `0863058`), `quality-and-tests` passed (`12` core tests + `60` total collected tests), but `environment_files/ls20` is gitignored so the real-engine tests were skipped on the GitHub runner. In this defect-closure update, `test_e2e_headless_engine_to_readonly_ledger` was changed to **fail explicitly** (`pytest.fail`) when `environment_files/ls20` is absent so missing real-environment coverage is never masked as a silent skip.

## PR #2 GitHub Actions Evidence (Prior Commit `0863058`)
- **Workflow Run:** https://github.com/ashish7802/VeriWorld-CPU/actions/runs/47614149076 (`completed` / `success`)
- **Job:** `quality-and-tests` (`145970343351`, `completed` / `success`)
- **Tests Executed on `0863058`:** 12 manual core tests + 60 total suite items (with `test_offline_ls20_smoke_when_cached` and `test_e2e_headless_engine_to_readonly_ledger` skipped on CI due to gitignored `environment_files/ls20`).
- **Note:** Passing CI with skipped real-engine tests is **not** treated as full Phase 1 acceptance.

## Exit Gate Checklist
- [x] Engine Bridge 15-step real `ls20` → SQLite E2E integration passes locally (`test_e2e_headless_engine_to_readonly_ledger`)
- [x] Every animation frame preserved & settled grid extracted (`64×64`, `uint8`, `0–15`)
- [x] `(row, col)` → `{"x": col, "y": row}` coordinates verified
- [x] Legal actions refresh dynamically & terminal metadata captured
- [x] SQLite schema matches manual (`regimes`, `rule_versions`, `events` with `step_idx INTEGER PRIMARY KEY`, `*_4bit`, `anim_frame_count`, `*_sha256`)
- [x] WAL, foreign keys, append-only triggers, `2,048`-byte lossless packing, `mode=ro` `OperationalError`
- [x] Zero-Evasion rejects all invalid shapes/dtypes/palette/`MaskedArray`/`UNVERIFIED`/exceptions
- [x] Post-run audit & six-metric scorer validated (RHAE formula verified in `docs/RHAE_FORMULA_VERIFICATION.md`)
- [x] Zero LLM calls made in Phase 1
- [x] Local Ruff lint, Ruff format, and full pytest suite green
- [ ] Headless engine exceeds `1,500 FPS` (**FAIL**: `786.38–887.44 FPS` median on Windows 11)
- [ ] Phase 0 Linux XFCE + 4 GB ZRAM prerequisites satisfied on target Linux machine
