#!/usr/bin/env bash
# Non-destructive Phase 0 prerequisite checker for VeriWorld-CPU (Linux target).
# Outputs explicit PASS / FAIL / NOT TESTED per requirement. Never modifies OS/disks.

set -u

echo "=== VeriWorld-CPU Phase 0 Environment Check ==="

OS_NAME="$(uname -s 2>/dev/null || echo unknown)"
KERNEL_VER="$(uname -r 2>/dev/null || echo unknown)"

if [ "$OS_NAME" = "Linux" ]; then
  if [ -r /etc/os-release ]; then
    DISTRO="$(grep -E '^PRETTY_NAME=' /etc/os-release | cut -d= -f2- | tr -d '"')"
  else
    DISTRO="Linux (unknown /etc/os-release)"
  fi
  echo "[PASS] Linux OS detected: $DISTRO"
  echo "[PASS] Kernel version: $KERNEL_VER"
else
  echo "[FAIL] Linux OS required (detected: $OS_NAME). Windows does NOT satisfy Linux prerequisites."
  echo "[NOT TESTED] Kernel version (non-Linux host: $KERNEL_VER)"
fi

if command -v uv >/dev/null 2>&1; then
  echo "[PASS] uv installed: $(uv --version)"
else
  echo "[FAIL] uv not found in PATH"
fi

if command -v python3.12 >/dev/null 2>&1; then
  echo "[PASS] Python 3.12 available: $(python3.12 --version)"
elif command -v uv >/dev/null 2>&1 && uv run python --version 2>/dev/null | grep -q "3.12"; then
  echo "[PASS] Python 3.12 via uv: $(uv run python --version)"
else
  echo "[FAIL] Python 3.12 not detected"
fi

if [ "$OS_NAME" = "Linux" ]; then
  if command -v zramctl >/dev/null 2>&1 && zramctl --noheadings 2>/dev/null | grep -q "zram0"; then
    ZRAM_SIZE="$(zramctl --noheadings --output DISKSIZE /dev/zram0 2>/dev/null | xargs)"
    echo "[PASS] Active ZRAM (/dev/zram0): $ZRAM_SIZE"
  else
    echo "[FAIL] Active ZRAM (/dev/zram0) not detected (expected 4G zstd)"
  fi

  if [ -r /proc/meminfo ]; then
    AVAIL_KB="$(awk '/MemAvailable:/ {print $2}' /proc/meminfo)"
    AVAIL_GB="$(awk -v kb="$AVAIL_KB" 'BEGIN {printf "%.2f", kb/1024/1024}')"
    if awk -v kb="$AVAIL_KB" 'BEGIN {exit !(kb >= 6500000)}'; then
      echo "[PASS] Available idle RAM: ${AVAIL_GB} GB (> 6.5 GB target)"
    else
      echo "[FAIL] Available idle RAM: ${AVAIL_GB} GB (below 6.5 GB target)"
    fi
  else
    echo "[NOT TESTED] /proc/meminfo unreadable"
  fi
else
  echo "[NOT TESTED] ZRAM active/size (requires native Linux)"
  echo "[NOT TESTED] Linux available RAM > 6.5 GB (requires native Linux)"
fi

if command -v uv >/dev/null 2>&1; then
  if uv run python -c "import arc_agi" 2>/dev/null; then
    echo "[PASS] arc-agi package importable"
  else
    echo "[FAIL] arc-agi package import failed"
  fi

  if uv run python -c "import arcengine" 2>/dev/null; then
    echo "[PASS] arcengine package importable"
  else
    echo "[FAIL] arcengine package import failed"
  fi
else
  echo "[NOT TESTED] arc-agi / arcengine (uv missing)"
fi

if [ -d "environment_files/ls20" ]; then
  echo "[PASS] Locally cached ls20 environment found: environment_files/ls20"
else
  echo "[FAIL] Locally cached ls20 environment missing: environment_files/ls20"
fi

for req_path in "src/veriworld/env_bridge.py" "src/veriworld/ledger.py" "src/veriworld/integrity.py" "src/veriworld/scorer.py" ".github/workflows/ci.yml"; do
  if [ -f "$req_path" ]; then
    echo "[PASS] Required path exists: $req_path"
  else
    echo "[FAIL] Required path missing: $req_path"
  fi
done
