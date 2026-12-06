"""Reproducible headless ARC-AGI-3 engine performance benchmark (Phase 1 WP3)."""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import os
import platform
import statistics
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

import arc_agi
import numpy as np
from arcengine import ActionInput, GameAction

from veriworld.env_bridge import EngineBridge

TARGET_FPS = 1500.0


def _pkg_version(name: str) -> str:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return "not-installed"


def _summarize_windows(
    fps_values: list[float], total_steps: int, total_sec: float
) -> dict[str, object]:
    return {
        "windows": len(fps_values),
        "total_steps": total_steps,
        "total_elapsed_seconds": round(total_sec, 6),
        "median_fps": round(statistics.median(fps_values), 2),
        "mean_fps": round(statistics.mean(fps_values), 2),
        "min_fps": round(min(fps_values), 2),
        "max_fps": round(max(fps_values), 2),
        "window_fps": [round(v, 2) for v in fps_values],
    }


def benchmark_raw_arcengine(
    game_id: str, *, warmup_steps: int, windows: int, steps_per_window: int
) -> dict[str, object]:
    """Benchmark raw arcengine game stepping without Arcade wrapper or ledger overhead."""
    env_root = Path("environment_files") / game_id
    version_dirs = sorted(env_root.iterdir())
    if not version_dirs:
        raise FileNotFoundError(f"No cached game directory found under {env_root}")
    game_dir = version_dirs[-1]
    sys.path.insert(0, str(game_dir))
    try:
        mod = __import__(game_id)
        cls = getattr(mod, game_id.capitalize())
    finally:
        sys.path.pop(0)

    t_init0 = time.perf_counter()
    game = cls()
    init_seconds = time.perf_counter() - t_init0

    action = ActionInput(id=GameAction.ACTION1)
    for _ in range(warmup_steps):
        game.perform_action(action)

    fps_values: list[float] = []
    total_steps = 0
    total_elapsed = 0.0
    for _ in range(windows):
        t0 = time.perf_counter()
        for _ in range(steps_per_window):
            game.perform_action(action)
        dt = time.perf_counter() - t0
        total_steps += steps_per_window
        total_elapsed += dt
        fps_values.append(steps_per_window / dt)

    summary = _summarize_windows(fps_values, total_steps, total_elapsed)
    summary["init_seconds"] = round(init_seconds, 6)
    return summary


def benchmark_wrapper(
    game_id: str, *, warmup_steps: int, windows: int, steps_per_window: int
) -> dict[str, object]:
    """Benchmark offline headless Arcade wrapper + EngineBridge (no ledger)."""
    t_init0 = time.perf_counter()
    arcade = arc_agi.Arcade(operation_mode=arc_agi.OperationMode.OFFLINE)
    env = arcade.make(game_id)
    bridge = EngineBridge(game_id, offline=True, env=env)
    rec = bridge.reset()
    init_seconds = time.perf_counter() - t_init0

    dummy_pred = np.zeros((64, 64), dtype=np.uint8)
    for _ in range(warmup_steps):
        act = rec.available_actions[0] if rec.available_actions else GameAction.RESET
        rec = bridge.step(act, dummy_pred)
        if rec.state_name in {"WIN", "GAME_OVER"}:
            rec = bridge.reset()

    fps_values: list[float] = []
    total_steps = 0
    total_elapsed = 0.0
    for _ in range(windows):
        t0 = time.perf_counter()
        for _ in range(steps_per_window):
            act = rec.available_actions[0] if rec.available_actions else GameAction.RESET
            rec = bridge.step(act, dummy_pred)
            if rec.state_name in {"WIN", "GAME_OVER"}:
                rec = bridge.reset()
        dt = time.perf_counter() - t0
        total_steps += steps_per_window
        total_elapsed += dt
        fps_values.append(steps_per_window / dt)

    summary = _summarize_windows(fps_values, total_steps, total_elapsed)
    summary["init_seconds"] = round(init_seconds, 6)
    return summary


def run_benchmark(
    game_id: str = "ls20",
    *,
    warmup_steps: int = 100,
    windows: int = 5,
    steps_per_window: int = 300,
    output_path: Path = Path("artifacts/benchmarks/engine_benchmark.json"),
) -> dict[str, object]:
    """Run both raw and wrapper benchmarks and persist JSON report."""
    raw = benchmark_raw_arcengine(
        game_id, warmup_steps=warmup_steps, windows=windows, steps_per_window=steps_per_window
    )
    wrapper = benchmark_wrapper(
        game_id, warmup_steps=warmup_steps, windows=windows, steps_per_window=steps_per_window
    )

    raw_median = float(raw["median_fps"])
    wrapper_median = float(wrapper["median_fps"])
    gate_passed = raw_median > TARGET_FPS and wrapper_median > TARGET_FPS

    report: dict[str, object] = {
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "game_id": game_id,
        "target_fps": TARGET_FPS,
        "gate_status": "PASS" if gate_passed else "FAIL",
        "environment": {
            "python_version": sys.version.split()[0],
            "os": platform.platform(),
            "machine": platform.machine(),
            "processor": platform.processor(),
            "cpu_count": os.cpu_count(),
            "packages": {
                "arc-agi": _pkg_version("arc-agi"),
                "arcengine": _pkg_version("arcengine"),
                "numpy": _pkg_version("numpy"),
            },
        },
        "raw_arcengine": raw,
        "engine_bridge_wrapper": wrapper,
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Headless ARC-AGI-3 FPS benchmark")
    parser.add_argument("--game", default="ls20")
    parser.add_argument("--warmup", type=int, default=100)
    parser.add_argument("--windows", type=int, default=5)
    parser.add_argument("--steps-per-window", type=int, default=300)
    parser.add_argument("--output", default="artifacts/benchmarks/engine_benchmark.json")
    args = parser.parse_args()

    report = run_benchmark(
        args.game,
        warmup_steps=args.warmup,
        windows=args.windows,
        steps_per_window=args.steps_per_window,
        output_path=Path(args.output),
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
