# Benchmarking Guide (Phase 1)

## Purpose
Measures steady-state headless `arcengine` throughput separately from `arc_agi.Arcade` + `EngineBridge` wrapper overhead, with warmup and multiple independent windows.

## Reproducible Command
```bash
uv run python scripts/benchmark_engine.py --game ls20 --warmup 100 --windows 5 --steps-per-window 300
```

## Latest Observed Result (Windows 11 Host)
Saved at `artifacts/benchmarks/engine_benchmark.json`:
- **Gate Target:** `> 1,500.0 FPS`
- **Raw `arcengine` (`Ls20.perform_action`):** median `96.22 FPS` (mean `95.11`, min `90.45`, max `99.86`)
- **`EngineBridge` Wrapper (`Arcade(OFFLINE)`):** median `102.53 FPS` (mean `105.15`, min `101.43`, max `110.64`)
- **Gate Status:** **FAIL** on current Windows 11 machine; must be re-run on the target Linux XFCE environment.
