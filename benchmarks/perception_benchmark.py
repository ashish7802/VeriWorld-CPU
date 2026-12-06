"""Reproducible Phase 2 CPU perception benchmark (Tasks 2.1 & 2.2)."""

from __future__ import annotations

import json
import os
import platform
import statistics
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import scipy

from veriworld.core.perception import (
    canonical_sprite_hash,
    diff_frames,
    estimate_token_count,
    extract_objects,
    serialize_delta_json,
)


def _make_12_sprite_pair() -> tuple[np.ndarray, np.ndarray]:
    """Build a synthetic 12-sprite 64x64 pair (11 static + 1 moving)."""
    g0 = np.zeros((64, 64), dtype=np.uint8)
    for idx in range(11):
        r = 4 + (idx // 4) * 14
        c = 4 + (idx % 4) * 14
        g0[r : r + 3, c : c + 3] = (idx % 14) + 1
    g0[50:53, 20:23] = 15

    g1 = g0.copy()
    g1[50:53, 20:23] = 0
    g1[50:53, 22:25] = 15
    return g0, g1


def _sample_ms(fn, *, samples: int = 10, iters: int = 200) -> dict[str, object]:
    for _ in range(20):
        fn()
    per_op_ms: list[float] = []
    for _ in range(samples):
        t0 = time.perf_counter()
        for _ in range(iters):
            fn()
        dt = time.perf_counter() - t0
        per_op_ms.append((dt / iters) * 1000.0)
    return {
        "samples": samples,
        "iters_per_sample": iters,
        "median_ms": round(statistics.median(per_op_ms), 4),
        "mean_ms": round(statistics.mean(per_op_ms), 4),
        "stdev_ms": round(statistics.stdev(per_op_ms), 4),
        "min_ms": round(min(per_op_ms), 4),
        "max_ms": round(max(per_op_ms), 4),
    }


def run_perception_benchmark(
    output_path: Path = Path("artifacts/benchmarks/perception_benchmark.json"),
) -> dict[str, object]:
    """Run all five perception microbenchmarks and write JSON evidence."""
    g0, g1 = _make_12_sprite_pair()
    _, objs0 = extract_objects(g0)
    sample_delta = diff_frames(g0, g1, step_idx=14, action_name="ACTION4")
    sample_json = serialize_delta_json(sample_delta)
    token_stats = estimate_token_count(sample_json)

    report = {
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "workload": "synthetic_12_sprite_64x64_uint8",
        "manual_reference_target_ms": 1.27,
        "environment": {
            "python_version": sys.version.split()[0],
            "os": platform.platform(),
            "processor": platform.processor(),
            "cpu_count": os.cpu_count(),
            "numpy_version": np.__version__,
            "scipy_version": scipy.__version__,
        },
        "benchmarks": {
            "object_extraction": _sample_ms(lambda: extract_objects(g0)),
            "canonical_hashing_12_sprites": _sample_ms(
                lambda: [canonical_sprite_hash(o.color, o.mask) for o in objs0]
            ),
            "frame_matching_and_diff": _sample_ms(lambda: diff_frames(g0, g1)),
            "delta_serialization": _sample_ms(lambda: serialize_delta_json(sample_delta)),
            "complete_pipeline": _sample_ms(lambda: serialize_delta_json(diff_frames(g0, g1))),
        },
        "sample_serialization": {
            "json": sample_json,
            **token_stats,
        },
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    print(json.dumps(run_perception_benchmark(), indent=2))
