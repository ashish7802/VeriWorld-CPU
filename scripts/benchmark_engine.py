"""Reproducible headless ARC-AGI-3 engine performance benchmark (Defect Closure Task 2)."""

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
from arcengine import ActionInput, GameAction, GameState

from veriworld.env_bridge import EngineBridge

TARGET_FPS = 1500.0
CONTROLLED_ACTION_CYCLE = (1, 2, 3, 4)


def _pkg_version(name: str) -> str:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return "not-installed"


def _validate_args(warmup_steps: int, windows: int, steps_per_window: int) -> None:
    if warmup_steps < 0:
        raise ValueError(f"warmup_steps must be >= 0, got {warmup_steps}.")
    if windows < 1:
        raise ValueError(f"windows must be >= 1, got {windows}.")
    if steps_per_window < 1:
        raise ValueError(f"steps_per_window must be >= 1, got {steps_per_window}.")


def _pick_controlled_action(available: list[int], step_index: int) -> GameAction:
    """Pick a deterministic legal action from the controlled cycle, or RESET if terminal."""
    if not available:
        return GameAction.RESET
    avail_set = set(available)
    for offset in range(len(CONTROLLED_ACTION_CYCLE)):
        candidate = CONTROLLED_ACTION_CYCLE[(step_index + offset) % len(CONTROLLED_ACTION_CYCLE)]
        if candidate in avail_set:
            return (
                GameAction(candidate)
                if candidate == 0
                else {int(a.value): a for a in GameAction}[candidate]
            )
    first = available[0]
    return {int(a.value): a for a in GameAction}[first]


def _percentile(sorted_vals: list[float], pct: float) -> float:
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    pos = (len(sorted_vals) - 1) * pct
    lo = int(pos)
    hi = min(lo + 1, len(sorted_vals) - 1)
    frac = pos - lo
    return sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac


def _summarize_windows(
    fps_values: list[float],
    *,
    expected_windows: int,
    expected_steps_per_window: int,
    total_steps: int,
    total_sec: float,
    warmup_steps: int,
    init_seconds: float,
    reset_count: int,
    terminal_state_count: int,
) -> dict[str, object]:
    complete = (
        len(fps_values) == expected_windows
        and total_steps == expected_windows * expected_steps_per_window
        and total_sec > 0
    )
    sorted_fps = sorted(fps_values)
    return {
        "complete": complete,
        "warmup_steps": warmup_steps,
        "windows": len(fps_values),
        "total_steps": total_steps,
        "total_elapsed_seconds": round(total_sec, 6),
        "init_seconds": round(init_seconds, 6),
        "reset_count": reset_count,
        "terminal_state_count": terminal_state_count,
        "median_fps": round(statistics.median(fps_values), 2) if fps_values else 0.0,
        "mean_fps": round(statistics.mean(fps_values), 2) if fps_values else 0.0,
        "stdev_fps": round(statistics.stdev(fps_values), 2) if len(fps_values) > 1 else 0.0,
        "p10_fps": round(_percentile(sorted_fps, 0.10), 2),
        "p90_fps": round(_percentile(sorted_fps, 0.90), 2),
        "min_fps": round(min(fps_values), 2) if fps_values else 0.0,
        "max_fps": round(max(fps_values), 2) if fps_values else 0.0,
        "window_fps": [round(v, 2) for v in fps_values],
    }


def benchmark_raw_arcengine(
    game_id: str, *, warmup_steps: int, windows: int, steps_per_window: int
) -> dict[str, object]:
    """Mode A: Raw arcengine stepping with controlled legal-action cycle and reset policy."""
    _validate_args(warmup_steps, windows, steps_per_window)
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
    obs = game.perform_action(ActionInput(id=GameAction.RESET))
    init_seconds = time.perf_counter() - t_init0

    for i in range(warmup_steps):
        state = getattr(obs, "state", GameState.NOT_FINISHED)
        avail = list(getattr(obs, "available_actions", []))
        if state in {GameState.WIN, GameState.GAME_OVER} or not avail:
            obs = game.perform_action(ActionInput(id=GameAction.RESET))
        else:
            act = _pick_controlled_action(avail, i)
            obs = game.perform_action(ActionInput(id=act))

    fps_values: list[float] = []
    total_steps = 0
    total_elapsed = 0.0
    reset_count = 0
    terminal_count = 0

    for _ in range(windows):
        t0 = time.perf_counter()
        for step_i in range(steps_per_window):
            state = getattr(obs, "state", GameState.NOT_FINISHED)
            avail = list(getattr(obs, "available_actions", []))
            if state in {GameState.WIN, GameState.GAME_OVER} or not avail:
                terminal_count += 1
                reset_count += 1
                obs = game.perform_action(ActionInput(id=GameAction.RESET))
            else:
                act = _pick_controlled_action(avail, total_steps + step_i)
                obs = game.perform_action(ActionInput(id=act))
        dt = time.perf_counter() - t0
        total_steps += steps_per_window
        total_elapsed += dt
        fps_values.append(steps_per_window / dt)

    return _summarize_windows(
        fps_values,
        expected_windows=windows,
        expected_steps_per_window=steps_per_window,
        total_steps=total_steps,
        total_sec=total_elapsed,
        warmup_steps=warmup_steps,
        init_seconds=init_seconds,
        reset_count=reset_count,
        terminal_state_count=terminal_count,
    )


def benchmark_arcade_wrapper(
    game_id: str, *, warmup_steps: int, windows: int, steps_per_window: int
) -> dict[str, object]:
    """Mode B: Offline Arcade wrapper (env.step) with controlled legal-action cycle."""
    _validate_args(warmup_steps, windows, steps_per_window)
    t_init0 = time.perf_counter()
    arcade = arc_agi.Arcade(operation_mode=arc_agi.OperationMode.OFFLINE)
    env = arcade.make(game_id)
    obs = env.reset()
    init_seconds = time.perf_counter() - t_init0

    for i in range(warmup_steps):
        if obs.state in {GameState.WIN, GameState.GAME_OVER} or not obs.available_actions:
            obs = env.reset()
        else:
            act = _pick_controlled_action(list(obs.available_actions), i)
            obs = env.step(act)

    fps_values: list[float] = []
    total_steps = 0
    total_elapsed = 0.0
    reset_count = 0
    terminal_count = 0

    for _ in range(windows):
        t0 = time.perf_counter()
        for step_i in range(steps_per_window):
            if obs.state in {GameState.WIN, GameState.GAME_OVER} or not obs.available_actions:
                terminal_count += 1
                reset_count += 1
                obs = env.reset()
            else:
                act = _pick_controlled_action(list(obs.available_actions), total_steps + step_i)
                obs = env.step(act)
        dt = time.perf_counter() - t0
        total_steps += steps_per_window
        total_elapsed += dt
        fps_values.append(steps_per_window / dt)

    return _summarize_windows(
        fps_values,
        expected_windows=windows,
        expected_steps_per_window=steps_per_window,
        total_steps=total_steps,
        total_sec=total_elapsed,
        warmup_steps=warmup_steps,
        init_seconds=init_seconds,
        reset_count=reset_count,
        terminal_state_count=terminal_count,
    )


def benchmark_engine_bridge(
    game_id: str, *, warmup_steps: int, windows: int, steps_per_window: int
) -> dict[str, object]:
    """Mode C: EngineBridge (with Zero-Evasion pre-validation, no ledger)."""
    _validate_args(warmup_steps, windows, steps_per_window)
    t_init0 = time.perf_counter()
    arcade = arc_agi.Arcade(operation_mode=arc_agi.OperationMode.OFFLINE)
    env = arcade.make(game_id)
    bridge = EngineBridge(game_id, offline=True, env=env)
    rec = bridge.reset()
    init_seconds = time.perf_counter() - t_init0

    dummy_pred = np.zeros((64, 64), dtype=np.uint8)
    for i in range(warmup_steps):
        if rec.state_name in {"WIN", "GAME_OVER"} or not rec.available_actions:
            rec = bridge.reset()
        else:
            act = _pick_controlled_action(rec.available_actions, i)
            rec = bridge.step(act, dummy_pred)

    fps_values: list[float] = []
    total_steps = 0
    total_elapsed = 0.0
    reset_count = 0
    terminal_count = 0

    for _ in range(windows):
        t0 = time.perf_counter()
        for step_i in range(steps_per_window):
            if rec.state_name in {"WIN", "GAME_OVER"} or not rec.available_actions:
                terminal_count += 1
                reset_count += 1
                rec = bridge.reset()
            else:
                act = _pick_controlled_action(rec.available_actions, total_steps + step_i)
                rec = bridge.step(act, dummy_pred)
        dt = time.perf_counter() - t0
        total_steps += steps_per_window
        total_elapsed += dt
        fps_values.append(steps_per_window / dt)

    return _summarize_windows(
        fps_values,
        expected_windows=windows,
        expected_steps_per_window=steps_per_window,
        total_steps=total_steps,
        total_sec=total_elapsed,
        warmup_steps=warmup_steps,
        init_seconds=init_seconds,
        reset_count=reset_count,
        terminal_state_count=terminal_count,
    )


def run_benchmark(
    game_id: str = "ls20",
    *,
    mode: str = "equivalent_action",
    warmup_steps: int = 100,
    windows: int = 10,
    steps_per_window: int = 300,
    output_path: Path = Path("artifacts/benchmarks/engine_benchmark.json"),
) -> dict[str, object]:
    """Run selected benchmark mode(s) and persist JSON report."""
    _validate_args(warmup_steps, windows, steps_per_window)
    valid_modes = {"raw_arcengine", "arcade_wrapper", "engine_bridge", "equivalent_action"}
    if mode not in valid_modes:
        raise ValueError(f"Unsupported mode {mode!r}; expected one of {sorted(valid_modes)}.")

    results: dict[str, dict[str, object]] = {}
    if mode in {"raw_arcengine", "equivalent_action"}:
        results["raw_arcengine"] = benchmark_raw_arcengine(
            game_id, warmup_steps=warmup_steps, windows=windows, steps_per_window=steps_per_window
        )
    if mode in {"arcade_wrapper", "equivalent_action"}:
        results["arcade_wrapper"] = benchmark_arcade_wrapper(
            game_id, warmup_steps=warmup_steps, windows=windows, steps_per_window=steps_per_window
        )
    if mode in {"engine_bridge", "equivalent_action"}:
        results["engine_bridge"] = benchmark_engine_bridge(
            game_id, warmup_steps=warmup_steps, windows=windows, steps_per_window=steps_per_window
        )

    all_complete = bool(results) and all(bool(r["complete"]) for r in results.values())
    gate_passed = all_complete and all(
        float(r["median_fps"]) > TARGET_FPS for r in results.values()
    )

    report: dict[str, object] = {
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "game_id": game_id,
        "mode": mode,
        "controlled_action_cycle": list(CONTROLLED_ACTION_CYCLE),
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
        "results": results,
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Headless ARC-AGI-3 FPS benchmark")
    parser.add_argument(
        "--mode",
        choices=["raw_arcengine", "arcade_wrapper", "engine_bridge", "equivalent_action"],
        default="equivalent_action",
    )
    parser.add_argument("--game", default="ls20")
    parser.add_argument("--warmup", type=int, default=100)
    parser.add_argument("--windows", type=int, default=10)
    parser.add_argument("--steps-per-window", type=int, default=300)
    parser.add_argument("--output", default="artifacts/benchmarks/engine_benchmark.json")
    args = parser.parse_args()

    report = run_benchmark(
        args.game,
        mode=args.mode,
        warmup_steps=args.warmup,
        windows=args.windows,
        steps_per_window=args.steps_per_window,
        output_path=Path(args.output),
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
