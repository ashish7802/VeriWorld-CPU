# Performance Call Graph (`ls20` Headless Step Hot Path)

Measured via `uv run python -m scripts.profile_engine` (`cProfile` + `pstats`, 50 warmup + 300 measured steps on `ls20` v`9607627b`, `arcengine==0.9.3`, `arc-agi==0.9.10`, Windows 11).

## Exact Hot Path (Action Input → Final Observation)

```
EngineBridge.step() [env_bridge.py]
 └─ validate_prediction() [integrity.py]                   (~20 µs/op, semantically required)
 └─ LocalEnvironmentWrapper.step() [arc_agi/local_wrapper.py]
     └─ ARCBaseGame.perform_action() [arcengine/base_game.py]
         ├─ Game logic / level.clone() & sprites.clone()   (semantically required on reset)
         ├─ Camera.render() -> Camera._raw_render()        (71.0%–73.5% of total time)
         │   ├─ sorted(...)                                (layer sorting per frame)
         │   ├─ Sprite.render() × ~125 sprites/frame       (47,633 calls / 351 steps)
         │   │   └─ ndarray.copy(), builtins.max() × 285k
         └─ FrameDataRaw(...) / pydantic validate_python   (703 calls, ~5.0% of total)
 └─ _extract_frames() -> _coerce_frame_uint8()             (~31 µs/op, semantically required)
 └─ hash_grid() / pack_grid() [ledger.py]                  (~85–100 µs/op, semantically required)
```

## Hot Function Table (`raw_arcengine`, 300 Measured + 50 Warmup Steps, `2.981s` under `cProfile`)

| File & Function | Calls | Total Time (s) | Self Time (s) | % Wall Time | Allocation / Copy Behavior | Semantically Required? |
| :--- | ---: | ---: | ---: | ---: | :--- | :--- |
| `arcengine/base_game.py:188(perform_action)` | 351 | 2.590 | 0.017 | 86.9% | Dispatches action & builds `FrameDataRaw` | Yes |
| `arcengine/camera.py:270(render)` | 381 | 2.185 | 0.011 | 73.3% | Allocates `64×64` output array | Yes (produces observation grid) |
| `arcengine/camera.py:214(_raw_render)` | 381 | 2.116 | 1.224 | 71.0% | Loops over every sprite & pixel slice in Python | Yes (output needed), **optimization candidate upstream** |
| `arcengine/sprites.py:157(clone)` | 3,758 | 0.368 | 0.057 | 12.3% | Deep-copies sprite objects & `ndarray` pixels on reset | Yes (episode isolation) |
| `arcengine/sprites.py:456(render)` | 47,633 | 0.322 | 0.098 | 10.8% | Copies sprite pixel buffers per render | Yes (current design) |
| `arcengine/level.py:243(clone)` | 27 | 0.316 | 0.010 | 10.6% | Clones all sprites on level reset | Yes (reset isolation) |
| `arcengine/sprites.py:92(__init__)` | 3,794 | 0.268 | 0.066 | 9.0% | Instantiates `Sprite` objects | Yes (on reset) |
| `{built-in method builtins.max}` | 285,759 | 0.241 | 0.241 | 8.1% | Bounds clamping inside `_raw_render` | Inside `_raw_render` |
| `{built-in method builtins.sorted}` | 383 | 0.204 | 0.065 | 6.8% | Sorts sprites by layer/z-order per frame | Inside `_raw_render` |
| `pydantic/main.py:270(__init__)` | 703 | 0.149 | 0.010 | 5.0% | Validates `FrameDataRaw` / `ActionInput` | Yes (`arcengine` contract) |
| `{method 'copy' of 'numpy.ndarray'}` | 51,405 | 0.141 | 0.141 | 4.7% | Copies `ndarray` buffers during clone/render | Partially redundant |
