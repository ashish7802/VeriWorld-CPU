# VeriWorld-CPU Phase 1 — Security Threat Model

## 1. Scope & Boundary Statement
Phase 1 (`audit/phase1-full-verification`) implements the **Trusted Core Foundation** (`env_bridge.py`, `ledger.py`, `integrity.py`, `scorer.py`). **No untrusted candidate code is executed in Phase 1**, and **no LLM calls are made**.

> **Critical Rule:** `check_ast_gate()` and `audit_run()` are **static/forensic controls**, NOT operating-system sandboxes. On Windows, OS-level `prlimit` candidate sandboxing is **NOT IMPLEMENTED / NOT SAFE**. Candidate execution must remain disabled until Phase 3 on Linux with OS-level process/resource/filesystem isolation (`prlimit` + read-only mounts).

## 2. Trusted vs. Untrusted Components
- **Trusted Components:**
  - `src/veriworld/env_bridge.py` (headlessly steps `arcengine`, validates predictions before stepping)
  - `src/veriworld/ledger.py` (append-only SQLite WAL writer + `mode=ro` reader factory)
  - `src/veriworld/integrity.py` (Zero-Evasion contract, AST whitelist, post-run transcript/log audit)
  - `src/veriworld/scorer.py` (six-metric calculation and validity gating)
- **Untrusted Components (Future Phases 3+):**
  - Synthesized `candidate_model.py`
  - External/local LLM outputs and synthesizer transcripts

## 3. Assets to Protect
1. **`events.sqlite` Ledger Integrity:** Append-only experiment history (`regimes`, `rule_versions`, `events`).
2. **Game Definitions (`environment_files/`):** Ground-truth game source code (`ls20.py`, etc.) that an untrusted synthesizer must never read.
3. **Host System & Credentials (`.env`, network, filesystem):** Must not be readable/writable/exfiltratable by candidate code.
4. **Scientific Validity (Zero-Evasion):** No partial, masked, ragged, out-of-palette, or exception-producing prediction may be scored as valid.

## 4. Attack Surfaces, Mitigations, Known Bypasses & Residual Risks

| Attack Surface | Threat Scenario | Current Phase 1 Mitigation | Known Bypasses / Limitations | Required Control (Phase 3+) |
| :--- | :--- | :--- | :--- | :--- |
| **SQLite Ledger** | Untrusted reader attempts `INSERT`/`UPDATE`/`DELETE` or tampers with history | `Ledger.connect_readonly()` opens URI `?mode=ro` + `PRAGMA query_only=ON`; `events` has `BEFORE UPDATE`/`DELETE` triggers | A process with OS write permissions to the `.sqlite` file could open a *new* `sqlite3.connect()` bypassing `connect_readonly()` | OS-level read-only filesystem permissions (`chmod 0444` / separate OS user) for untrusted processes |
| **Candidate Python AST** | Candidate imports `os`/`sqlite3`, uses `np.load`/`np.fromfile`, or traverses `__class__.__subclasses__()` | `check_ast_gate()` enforces module whitelist (`numpy`, `math` only), blocks dunder names/attrs (`__*`), blocks `eval`/`exec`/`open`, and blocks `numpy` file I/O attrs | Static AST cannot bound CPU time (`while True: pass`), memory (`np.zeros(...)`), or C-extension side effects | OS-level `prlimit` (`--as`, `--cpu`, `--nproc`, `--nofile`) + unprivileged subprocess |
| **Transcript / Log Audit** | Synthesizer reads `environment_files/` or `ls20.py` via shell or Python aliases | `audit_run()` scans transcripts/logs for `environment_files/`, `ls20.py`, `read_text`, shell readers, and `events.sqlite` writes | Regex scanning is **forensic only** — obfuscated strings (`base64`, string concat) or unlogged syscalls evade regex | OS-level filesystem isolation (mount namespace / `chmod` / chroot) so `environment_files/` is unreachable at kernel level |
| **Prediction Contract** | Partial `(64, 60)` grid, `MaskedArray`, `NaN`, `255`, `UNVERIFIED`, or exception counted as pass | `validate_prediction()` + `evaluate_predictor()` hard-fail before `env.step()` and mark `Scorer.integrity_valid=False` | None observed within `EngineBridge` when all steps go through `EngineBridge.step()` | Keep all live steps gated through `EngineBridge.step()` |
| **Windows Host Sandbox** | Running untrusted `sandbox_worker.py` on Windows without `prlimit` | Candidate execution is **not included / disabled** in Phase 1 | Windows lacks POSIX `prlimit`; running `sandbox_worker.py` in another Python process is NOT a sandbox | Require Linux `prlimit` / container / OS sandbox before enabling Phase 3 candidate execution |
