# Linux Validation Plan (Phase 0 & Phase 1 FPS Gate)

> **Status:** Not yet executed on native Linux. Windows 11 does **not** satisfy Linux prerequisites.

## 1. Safe Provisioning Steps (Manual — Never Auto-Partition)
1. Back up all important files before modifying disk partitions.
2. Install **Linux Mint XFCE** or **Xubuntu 24.04 LTS** on a separate 80–100 GB SSD partition.
3. Configure 4 GB `zstd` ZRAM (`systemd-zram-generator`) and disable disk swapfile so idle available RAM exceeds **6.5 GB**.
4. Install Python `3.12`, `uv`, `git`, `sqlite3`, and `zstd`.
5. Clone the repository and sync locked dependencies:
   ```bash
   git clone https://github.com/ashish7802/VeriWorld-CPU.git
   cd VeriWorld-CPU
   git checkout audit/phase1-full-verification
   uv sync --locked
   ```
6. Provision `ls20` offline cache (without committing `environment_files/`):
   ```bash
   uv run python -c "import arc_agi; arc_agi.Arcade().make('ls20')"
   ```

## 2. Verification Commands on Linux
1. Run the non-destructive Phase 0 prerequisite checker:
   ```bash
   bash scripts/check_phase0_environment.sh
   ```
   Confirm `[PASS]` for Linux OS, Python 3.12, `uv`, active `/dev/zram0` (`4G`), available idle RAM (`> 6.5 GB`), `arc-agi`, `arcengine`, `environment_files/ls20`, and all core paths.
2. Run the equivalent-action headless FPS benchmark:
   ```bash
   uv run python scripts/benchmark_engine.py --mode equivalent_action --game ls20 --warmup 100 --windows 5 --steps-per-window 300
   ```
   Confirm `gate_status == "PASS"` (`median_fps > 1500.0`).
3. Run the full local test suite and Ruff checks:
   ```bash
   uv run ruff check .
   uv run ruff format --check .
   uv run pytest -v
   ```
