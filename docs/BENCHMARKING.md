# Benchmarking Guide (Phase 1)

## Purpose
Measures steady-state headless `arcengine` throughput under an identical controlled legal-action cycle (`[1, 2, 3, 4]` with terminal `RESET` handling) across:
- **Mode A (`raw_arcengine`):** Direct `Ls20.perform_action`
- **Mode B (`arcade_wrapper`):** `arc_agi.Arcade(OFFLINE).make("ls20")`
- **Mode C (`engine_bridge`):** `EngineBridge` (Zero-Evasion pre-validation, no ledger)
- **Mode D (`equivalent_action`):** Runs Modes A, B, and C sequentially on the identical action cycle

## Reproducible Command
```bash
uv run python scripts/benchmark_engine.py --mode equivalent_action --game ls20 --warmup 100 --windows 5 --steps-per-window 300
```

## Latest Observed Result (Windows 11 Host)
Saved at `artifacts/benchmarks/engine_benchmark.json` (identical workload: `1,500` measured steps, `12` terminal states, `12` resets across all 3 modes):
- **Mandatory Gate Target:** `> 1,500.0 FPS`
- **`raw_arcengine`:** median **`786.38 FPS`** (mean `816.73`, min `744.98`, max `974.83`)
- **`arcade_wrapper`:** median **`887.44 FPS`** (mean `880.18`, min `803.47`, max `953.65`)
- **`engine_bridge`:** median **`842.96 FPS`** (mean `840.69`, min `817.71`, max `864.63`)
- **Gate Status:** **FAIL** on Windows 11.

## Safe Linux Environment Provisioning (Manual Reference)
To test the `> 1,500 FPS` target on the intended Linux environment without risking data loss:
1. Back up all important files before resizing partitions.
2. Install **Linux Mint XFCE** or **Xubuntu 24.04 LTS** on a separate 80–100 GB SSD partition.
3. Configure 4 GB `zstd` ZRAM via `systemd-zram-generator` and disable disk swapfile.
4. Run `bash scripts/check_phase0_environment.sh` and `uv run python scripts/benchmark_engine.py --mode equivalent_action`.
