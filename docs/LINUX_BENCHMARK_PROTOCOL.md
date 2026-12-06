# Linux Benchmark Protocol (Phase 0 & Phase 1 >1,500 FPS Gate)

> **Status:** `NOT TESTED` on native Linux. Windows 11 measurements must never be substituted for Linux validation.

## 1. Target Hardware & OS Requirements
- **OS:** Linux Mint XFCE or Xubuntu 24.04 LTS (native partition, 80–100 GB SSD; never auto-partition without backups)
- **Memory Management:** 4 GB `zstd` ZRAM (`/dev/zram0`), disk swapfile disabled, idle available RAM `> 6.5 GB`
- **Toolchain:** Python `3.12`, `uv`, `git`, `sqlite3`, `zstd`

## 2. Exact Reproducible Protocol
1. Check out the branch and sync locked dependencies:
   ```bash
   git checkout perf/phase1-investigation
   uv sync --locked
   ```
2. Verify Phase 0 prerequisites:
   ```bash
   bash scripts/check_phase0_environment.sh
   ```
3. Cache `ls20` locally (if not already present):
   ```bash
   uv run python -c "import arc_agi; arc_agi.Arcade().make('ls20')"
   ```
4. Record branch, commit SHA, and run the 10-window equivalent-action benchmark:
   ```bash
   git rev-parse HEAD
   uv run python -m scripts.benchmark_engine \
     --mode equivalent_action \
     --game ls20 \
     --warmup 100 \
     --windows 10 \
     --steps-per-window 300 \
     --output artifacts/benchmarks/linux_benchmark_results.json
   ```
5. Update `artifacts/benchmarks/linux_benchmark_template.json` only with actual observed Linux outputs (`PASS` if `median_fps > 1500.0` across all modes and `complete == true`, otherwise `FAIL`).
