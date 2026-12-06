# Upstream Engine Version & Performance Investigation (Task 6)

## 1. Installed & Latest PyPI Versions
Checked against PyPI JSON API (`2026-12-06`):
- **`arcengine`:** Installed `0.9.3` — PyPI latest is `0.9.3` (no newer release available).
- **`arc-agi`:** Installed `0.9.10` — PyPI latest is `0.9.10` (no newer release available).

## 2. API & Headless Rendering Behavior
- `arc_agi.Arcade.make("ls20")` without `render_mode` omits terminal/GUI display rendering, **but `ARCBaseGame.perform_action()` still executes `Camera.render()` -> `Camera._raw_render()` on every step** to produce the `64×64` `FrameDataRaw.frame` array.
- `arcengine` does **not** expose a batch stepping API or a skip-render stepping mode that preserves `FrameDataRaw.frame`.

## 3. Root Bottleneck & Upstream Optimization Proposal
From `cProfile` (`artifacts/profiling/cprofile_top.txt`):
- `Camera._raw_render()` (`arcengine/camera.py:214`) accounts for **71.0%–73.5%** of total `perform_action()` wall time, iterating over `~125` sprites per frame in pure Python (`47,633` `Sprite.render()` calls, `285,759` `builtins.max()` calls, `51,405` `ndarray.copy()` calls across 351 steps).
- **Proposed Upstream Optimization (for `arcengine` maintainers):**
  1. Cache immutable/static background sprite layers in `Camera` until a sprite's position/visibility/palette mutates (dirty-rect or static-layer caching), avoiding re-rendering unchanged walls/background on every step.
  2. Replace per-sprite Python bounding-box `max()`/`min()` + `ndarray.copy()` loops with pre-computed integer bounds and vectorized slice blitting onto a reusable `64×64` frame buffer (copying only once into `FrameDataRaw`).
- **Policy Compliance:** We do **not** fork or monkey-patch `arcengine` internals; all semantics remain 100% upstream-faithful.
