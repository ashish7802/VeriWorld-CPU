# Final Phase 1 Scientific Acceptance Audit (Task 7)

Authoritative specification: *VeriWorld-CPU Master Execution Plan: 8 GB RAM CPU-Only Solo Builder Engineering Manual (Day 0–Day 90)*.

| Requirement | Source Section | Implementation Reference | Test Reference | Evidence | Status |
| :--- | :--- | :--- | :--- | :--- | :--- |
| SQLite exact schema (`regimes`, `rule_versions`, `events` w/ `step_idx INTEGER PRIMARY KEY`, `*_4bit`, `anim_frame_count`, `*_sha256`) | Sec 3, Task 1.2 | `src/veriworld/ledger.py::_SCHEMA_SQL` | `tests/test_ledger_ro.py::test_ledger_schema_matches_manual` | Local pytest + CI | **PASS** |
| WAL mode & foreign-key enforcement | Sec 3, Task 1.2 | `ledger.py::Ledger.__init__` | `test_ledger_append_only_and_constraints`, `test_concurrent_wal_reader_and_writer` | Local pytest + CI | **PASS** |
| Lossless 4-bit `2,048`-byte grid packing | Sec 3, Task 1.2 | `ledger.py::pack_grid`, `unpack_grid` | `test_pack_unpack_lossless_roundtrip`, `test_randomized_2000_grids_lossless_roundtrip` | 2,000 random grids passed | **PASS** |
| Read-only URI (`mode=ro`, `query_only=ON`) raises `OperationalError` | Sec 3, Task 1.2 | `ledger.py::Ledger.connect_readonly` | `test_ledger_readonly_rejects_writes` | Local pytest + CI | **PASS** |
| Append-only `events` (`UPDATE`/`DELETE` blocked) | Sec 3, Task 1.2 | `ledger.py::_SCHEMA_SQL` triggers | `test_ledger_append_only_and_constraints`, `test_e2e_headless_engine_to_readonly_ledger` | Local pytest + CI | **PASS** |
| `EngineBridge` reset lifecycle, multi-episode indexing & `RESET` handling | Sec 3, Task 1.1 | `src/veriworld/env_bridge.py::EngineBridge` | `tests/test_reset_lifecycle.py` | Local pytest + CI | **PASS** |
| Animation frame preservation & `64×64` `uint8` `[0, 15]` settled grid | Sec 3, Task 1.1 | `env_bridge.py::_extract_frames` | `test_bridge_preserves_animation_frames_and_converts_click_coords`, `test_rejects_missing_and_malformed_frames` | Local pytest + CI | **PASS** |
| `(row, col)` → `{"x": col, "y": row}` `ACTION6` conversion | Sec 3, Task 1.1 | `env_bridge.py::EngineBridge.step` | `test_action6_coordinate_boundaries_and_row_col_inversion` | Local pytest + CI | **PASS** |
| Zero-Evasion enforcement (`64×64`, `uint8`, `0–15`, no `MaskedArray`/exceptions/`UNVERIFIED`) | Sec 3, Task 1.3 | `src/veriworld/integrity.py::validate_prediction`, `evaluate_predictor` | `tests/test_zero_evasion.py`, `tests/test_zero_evasion_adversarial.py` | 26 parametrized cases passed | **PASS** |
| Security limitations & threat model (AST/audit vs OS sandbox) | Sec 1 & Sec 3, Task 1.3 | `integrity.py::check_ast_gate`, `audit_run` | `tests/test_security_boundary.py`, `docs/SECURITY_THREAT_MODEL.md` | Limitations explicitly documented | **PASS** |
| RHAE formula (`1.15` cap, `5×` budget, level-weighted `E_e`) | Sec 3, Task 1.3 | `src/veriworld/scorer.py::compute_level_rhae`, `_compute_rhae` | `tests/test_scorer_validity_and_rhae.py`, `docs/RHAE_FORMULA_VERIFICATION.md` | 20+ deterministic tests passed | **PASS** |
| Six metrics & separated validity (`UNDEFINED`/`INCOMPLETE`/`INVALID`/`VALID`) | Sec 3, Task 1.3 | `scorer.py::Scorer.compute` | `tests/test_rhae_and_metrics_completeness.py`, `tests/test_scorer_validity_and_rhae.py` | Local pytest + CI | **PASS** |
| Phase 1 zero-LLM requirement | Sec 3 intro | `scorer.py::Scorer(phase1_disallow_llm=True)` | `test_validity_model_separates_undefined_incomplete_invalid_valid` | `input_tokens == 0`, `api_cost_usd == 0.0` | **PASS** |
| GitHub Actions CI (`core-and-unit-tests` + `real-engine-e2e`) | Sec 3, Task 1.4 | `.github/workflows/ci.yml` | PR #2 CI runs | Verified on `ebaf62c` (Run `47617851057`) | **PASS** |
| Headless `arcengine` `> 1,500 FPS` | Sec 2 & Sec 3 Exit Gate | `scripts/benchmark_engine.py` | 10-window equivalent-action benchmark | `artifacts/benchmarks/engine_benchmark.json` | **FAIL** (Windows) / **NOT TESTED** (Linux) |
| Phase 0 Linux XFCE + 4 GB ZRAM + `> 6.5 GB` RAM | Sec 2, Task 0.1 | `scripts/check_phase0_environment.sh` | Windows Git Bash check | `docs/LINUX_BENCHMARK_PROTOCOL.md` | **FAIL** (Windows host) / **NOT TESTED** (Linux) |
