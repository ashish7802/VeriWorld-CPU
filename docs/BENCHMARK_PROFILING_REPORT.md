# Benchmark Scientific Review & Profiling Report (Phase 1, Priority 5)

## 1. Benchmark Methodology & Definitions
- **Script:** `scripts/benchmark_engine.py` (`--mode equivalent_action --game ls20 --warmup 100 --windows 5 --steps-per-window 300`)
- **Evidence File:** `artifacts/benchmarks/engine_benchmark.json`
- **Precise Definition of FPS:** Measured steady-state environment transitions per second (`steps_per_window / wall_clock_seconds`) after excluding `100` warmup steps and excluding environment initialization (`init_seconds`).
- **Identical Workload:** All three modes (`raw_arcengine`, `arcade_wrapper`, `engine_bridge`) execute the exact same controlled legal-action cycle `[1, 2, 3, 4]` with identical terminal-state `RESET` handling (`12` terminal states, `12` resets across `1,500` measured steps). `engine_bridge` also runs `validate_prediction()`, frame extraction (`uint8`), and SHA-256 hashing on every step.

## 2. Measured Windows 11 Results (`gate_status: "FAIL"`)
Target: **`> 1,500.0 FPS`** (unchanged).

| Mode | Median FPS | Mean FPS | Min FPS | Max FPS | Init (s) | Resets |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `raw_arcengine` | **786.38** | 816.73 | 744.98 | 974.83 | 0.0383 | 12 |
| `arcade_wrapper` | **887.44** | 880.18 | 803.47 | 953.65 | 0.1420 | 12 |
| `engine_bridge` | **842.96** | 840.69 | 817.71 | 864.63 | 0.0360 | 12 |

*(Note: Prior unaligned `ACTION1`-only measurement on Windows was `96.22 FPS` raw / `102.53 FPS` wrapper; retained in git history `0863058`.)*

## 3. `cProfile` Bottleneck Analysis (300 Measured Steps + 50 Warmup)
1. **Raw `arcengine` (`0.874s` total):**
   - `arcengine/base_game.py:188(perform_action)`: **`0.791s` (90.5%)**
   - `arcengine/camera.py:214(_raw_render)`: **`0.642s` (73.5%)** — `47,633` calls to `sprites.py:456(render)` and `285,759` calls to `builtins.max`.
   - `level.py:clone` / `sprites.py:clone`: `0.072s` (8.2%).
   - `pydantic` `validate_python`: `0.045s` (5.1%).
2. **`EngineBridge` (`1.056s` total, `0.889s` in `step`):**
   - `arcengine/base_game.py:perform_action`: **`0.828s` (93.1% of `step`)**.
   - `EngineBridge` overhead (Zero-Evasion, frame copy, hashing, legal action sync): **`~0.061s` across 348 steps (`~0.175 ms/step`)**.

## 4. Conclusion
The `< 1,500 FPS` bottleneck on Windows 11 is inside `arcengine`'s pure-Python `Camera._raw_render()` sprite rasterizer, not `EngineBridge`. Because production semantics require `arcengine` frame generation, no artificial skipping optimizations are applied, and the gate remains **FAIL** until measured on the target Linux environment.
