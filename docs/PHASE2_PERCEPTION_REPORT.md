# Phase 2 CPU Perception & Delta Serialization Report (Tasks 2.1 & 2.2)

**Branch:** `phase2/cpu-perception-foundation`  
**Base Commit:** `79bbd7d683df115cf9662be64ed6d6a3b926f8e8` (`verify/performance-optimization`)  
**Phase 1 Acceptance Status:** **NOT ACCEPTED** (Windows `< 1,500 FPS`; native Linux `NOT TESTED`)

## 1. Implemented Features
- **`src/veriworld/core/perception.py`:**
  - `detect_background()`: Dominant color via `np.bincount(..., minlength=16)` after Zero-Evasion validation (`validate_prediction`).
  - `extract_objects()`: Deterministic per-color 4-connected component extraction (`scipy.ndimage.label` with `STRUCT4`, `find_objects`) and `blake2b(digest_size=8)` canonical sprite hashing over `(color, height, width, packed_mask)`.
  - `diff_frames()`: Vectorized cost matrix (`Manhattan + 5.0 * hash_mismatch + 10.0 * color_mismatch`) solved via `scipy.optimize.linear_sum_assignment`, classifying all 7 effects (`no_change`, `born`, `gone`, `move`, `recolor`, `rotate`, `pixel_delta`) with Chebyshev `r <= 2` neighbor extraction (`nbrs_r2`).
  - `diff_animation_sequence()`: Preserves exact animation frame ordering across multi-frame transitions.
  - `serialize_delta_json()` & `estimate_token_count()`: Compact JSON for changed objects only (no silent truncation), reporting UTF-8 `byte_length`, `regex_tokens`, and `char4_tokens`.

## 2. Benchmark Evidence (Windows 11 — Not Substituted for Linux)
Measured via `uv run python -m benchmarks.perception_benchmark` (`10` samples × `200` iterations, Python `3.12.10`, NumPy `2.5.5`, SciPy `1.18.1`, `Intel64 Family 6 Model 142 Stepping 12`, `artifacts/benchmarks/perception_benchmark.json`):

| Stage | Median (ms) | Mean (ms) | Stdev (ms) | Min (ms) | Max (ms) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `object_extraction` (12 sprites) | **0.9808** | 1.0153 | 0.0911 | 0.9322 | 1.2299 |
| `canonical_hashing_12_sprites` | **0.0399** | 0.0392 | 0.0043 | 0.0339 | 0.0455 |
| `frame_matching_and_diff` (2-frame extract + match) | **2.0738** | 2.0884 | 0.1029 | 1.9549 | 2.3043 |
| `delta_serialization` | **0.0062** | 0.0066 | 0.0014 | 0.0058 | 0.0106 |
| `complete_pipeline` | **2.0584** | 2.1010 | 0.1532 | 1.9941 | 2.5252 |

- **Note on `1.270 ms` manual reference:** Single-frame `object_extraction` (`0.9808 ms`) is under `1.199 ms`, while `diff_frames()` extracts **both** `prev_grid` and `next_grid` from scratch (`~2.06 ms` total). Caching `prev_objects` across consecutive steps is deferred as a future optimization.
- **Serialization size:** `201` UTF-8 bytes, `110` regex tokens, `51` `ceil(chars/4)` heuristic tokens (`< 200` tokens).

## 3. Known Limitations
1. No LLM tokenizer is invoked in Phase 2; token counts use explicit `regex_tokens` and `char4_tokens` heuristics.
2. `diff_frames()` re-extracts `prev_grid` on each standalone call rather than accepting pre-extracted `SpriteObject`s.
3. Multi-object frames with many simultaneous changes will naturally produce larger JSON payloads because silent truncation is forbidden.
4. Phase 1's `> 1,500 FPS` gate remains **FAIL** on Windows / **NOT TESTED** on native Linux.

## 4. Next Recommended Task
- Phase 2 Task 2.3 (`epistemic.py`): Dirichlet count tables $C_t(j, e)$, cell entropy $\eta_j$, ontology-split metric $U_j = n_j \eta_j$, and Bayesian surprise drift monitor $\Lambda_t$ (only after Phase 1 Linux FPS validation is scheduled/completed).
