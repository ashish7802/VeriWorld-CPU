"""Tests for deterministic perception and epistemic drift primitives."""

from __future__ import annotations

import numpy as np

from veriworld.epistemic import DirichletMonitor, should_fork_regime
from veriworld.perception import delta_json, extract_sprites, frame_delta


def test_extract_sprites_and_delta_contract() -> None:
    before = np.zeros((64, 64), dtype=np.uint8)
    before[10, 10] = 3
    after = before.copy()
    after[10, 10] = 0
    after[10, 12] = 3

    sprites = extract_sprites(before)
    assert len(sprites) == 1
    assert sprites[0].color == 3
    payload = frame_delta(before, after, step=1, action=4)
    assert payload["action"] == "ACTION4"
    text = delta_json(before, after, step=1, action=4)
    assert len(text) < 1800


def test_frame_delta_reports_unmatched_previous_sprite_as_gone() -> None:
    before = np.zeros((64, 64), dtype=np.uint8)
    before[10, 10] = 3
    before[20, 20] = 4
    after = np.zeros((64, 64), dtype=np.uint8)
    after[20, 20] = 4

    old_sprites = extract_sprites(before)
    removed = next(sprite.type_hash for sprite in old_sprites if sprite.color == 3)
    payload = frame_delta(before, after)

    assert payload["gone"] == [removed]


def test_dirichlet_entropy_and_bayesian_drift() -> None:
    monitor = DirichletMonitor()
    monitor.observe(7, 1)
    predicted = np.zeros((64, 64), dtype=np.uint8)
    actual = predicted.copy()
    actual[0, 0] = 1
    surprise = monitor.bayesian_surprise(predicted, actual)
    assert surprise >= 0
    assert should_fork_regime(0.5) is True
    assert should_fork_regime(0.1) is False
