# Upstream `arcengine` Performance Reproduction & Proposal (Task 6)

## 1. Upstream Package Metadata
- `arcengine==0.9.3` (PyPI latest as of `2026-12-06`)
- `arc-agi==0.9.10` (PyPI latest as of `2026-12-06`)
- Note: Site-packages are **not** modified or forked.

## 2. Current Output & Bottleneck
Inspected `arcengine.camera.Camera._raw_render(self, sprites)` (`arcengine/camera.py:214`):
- `_raw_render()` already uses NumPy slice blitting, **but** iterates over all visible sprites (~125 in `ls20`) on every `perform_action()`, calling `sprite.render()` (`ndarray.copy()`), `max()`, and `output[...][visible_mask] = sprite_region[visible_mask]` on every frame—even when ~95% of sprites are static walls/tiles.
- Omitting `render_mode` in `arc_agi.Arcade.make()` disables GUI/terminal display output, **not** `Camera.render()`, because `FrameDataRaw.frame` requires the rendered `64×64` observation.
- `arcengine` does not expose a supported non-rendering or batch-stepping API.

## 3. Minimal Reproducible Equivalence & Timing Check (100 `ls20` Steps)
Tested an unmodified `Ls20` instance against a sprite-cache prototype of `_raw_render()` across 100 controlled steps (`[1, 2, 3, 4]` with `RESET` on terminal states):
- **Pixel-exact `_raw_render` matches:** `100 / 100` (`np.array_equal(cur, proto) == True` on every step)
- **Current `Camera._raw_render`:** `306.73 ms` (`3.07 ms/step`)
- **Sprite-cache `_raw_render` prototype:** `250.23 ms` (`2.50 ms/step`, **`1.23×` speedup**)

## 4. Known Limitations & Upstream Recommendation
- Caching individual `sprite.render()` outputs only yields `1.23×` because per-sprite Python loop + boolean mask indexing across ~125 sprites still dominates.
- **Recommended upstream optimization:** Pre-composite static/unmodified layer ranges into a cached `64×64` base layer (dirty-layer caching) or implement `_raw_render` in C/Cython.
- **Status:** Proposal documented only; no upstream patch submitted or accepted.
