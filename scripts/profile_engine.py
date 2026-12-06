"""Multi-tool profiling suite (cProfile, pstats, tracemalloc, microbenchmarks) for Phase 1."""

from __future__ import annotations

import cProfile
import io
import json
import pstats
import tempfile
import time
import tracemalloc
from pathlib import Path

import arc_agi
import numpy as np
from arcengine import GameAction

from scripts.benchmark_engine import (
    benchmark_arcade_wrapper,
    benchmark_engine_bridge,
    benchmark_raw_arcengine,
)
from veriworld.env_bridge import EngineBridge, _coerce_frame_uint8
from veriworld.integrity import validate_prediction
from veriworld.ledger import Ledger, hash_grid, pack_grid, unpack_grid


def _profile_cprofile(fn, *args, **kwargs) -> tuple[dict[str, object], str]:
    pr = cProfile.Profile()
    pr.enable()
    result = fn(*args, **kwargs)
    pr.disable()
    buf = io.StringIO()
    stats = pstats.Stats(pr, stream=buf).sort_stats("cumtime")
    stats.print_stats(15)
    return result, buf.getvalue()


def _profile_tracemalloc(fn, *args, **kwargs) -> dict[str, int]:
    tracemalloc.start()
    fn(*args, **kwargs)
    current, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return {"current_bytes": current, "peak_bytes": peak}


def _benchmark_bridge_with_ledger(steps: int = 300) -> float:
    with tempfile.TemporaryDirectory() as tmp:
        db_path = Path(tmp) / "prof_events.sqlite"
        with Ledger(db_path) as ledger:
            arcade = arc_agi.Arcade(operation_mode=arc_agi.OperationMode.OFFLINE)
            env = arcade.make("ls20")
            bridge = EngineBridge("ls20", offline=True, env=env, ledger=ledger)
            rec = bridge.reset()
            pred = np.zeros((64, 64), dtype=np.uint8)
            t0 = time.perf_counter()
            for i in range(steps):
                if rec.state_name in {"WIN", "GAME_OVER"} or not rec.available_actions:
                    rec = bridge.step(GameAction.RESET, pred)
                else:
                    act = rec.available_actions[i % len(rec.available_actions)]
                    rec = bridge.step(act, pred)
            return time.perf_counter() - t0


def _microbench(fn, iterations: int = 2000) -> dict[str, float]:
    # Warmup
    for _ in range(50):
        fn()
    t0 = time.perf_counter()
    for _ in range(iterations):
        fn()
    dt = time.perf_counter() - t0
    return {
        "iterations": iterations,
        "total_seconds": round(dt, 6),
        "us_per_op": round((dt / iterations) * 1e6, 2),
    }


def main() -> None:
    out_dir = Path("artifacts/profiling")
    out_dir.mkdir(parents=True, exist_ok=True)

    raw_res, raw_prof = _profile_cprofile(
        benchmark_raw_arcengine, "ls20", warmup_steps=50, windows=1, steps_per_window=300
    )
    arc_res, arc_prof = _profile_cprofile(
        benchmark_arcade_wrapper, "ls20", warmup_steps=50, windows=1, steps_per_window=300
    )
    br_res, br_prof = _profile_cprofile(
        benchmark_engine_bridge, "ls20", warmup_steps=50, windows=1, steps_per_window=300
    )

    cprofile_txt = (
        "=== RAW ARCENGINE (300 steps) ===\n"
        + raw_prof
        + "\n=== ARCADE WRAPPER (300 steps) ===\n"
        + arc_prof
        + "\n=== ENGINE BRIDGE (300 steps) ===\n"
        + br_prof
    )
    (out_dir / "cprofile_top.txt").write_text(cprofile_txt, encoding="utf-8")

    mem_raw = _profile_tracemalloc(
        benchmark_raw_arcengine, "ls20", warmup_steps=20, windows=1, steps_per_window=100
    )
    mem_bridge = _profile_tracemalloc(
        benchmark_engine_bridge, "ls20", warmup_steps=20, windows=1, steps_per_window=100
    )

    ledger_sec = _benchmark_bridge_with_ledger(steps=300)

    sample_u8 = np.zeros((64, 64), dtype=np.uint8)
    sample_i8 = np.zeros((64, 64), dtype=np.int8)
    sample_blob = pack_grid(sample_u8)

    micro = {
        "validate_prediction": _microbench(lambda: validate_prediction(sample_u8)),
        "coerce_frame_uint8_from_int8": _microbench(lambda: _coerce_frame_uint8(sample_i8)),
        "pack_grid": _microbench(lambda: pack_grid(sample_u8)),
        "unpack_grid": _microbench(lambda: unpack_grid(sample_blob)),
        "hash_grid": _microbench(lambda: hash_grid(sample_u8)),
    }

    summary = {
        "cprofile_runs": {
            "raw_arcengine": raw_res,
            "arcade_wrapper": arc_res,
            "engine_bridge": br_res,
            "engine_bridge_with_ledger_300_steps_sec": round(ledger_sec, 6),
        },
        "tracemalloc_100_steps": {
            "raw_arcengine": mem_raw,
            "engine_bridge": mem_bridge,
        },
        "microbenchmarks": micro,
    }
    (out_dir / "profile_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
