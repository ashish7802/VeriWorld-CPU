"""Dirichlet uncertainty and Bayesian-surprise drift monitoring."""

from __future__ import annotations

import math

import numpy as np


class DirichletMonitor:
    def __init__(self, palette_bins: int = 4096) -> None:
        self.counts = np.ones(palette_bins, dtype=np.float64)

    def observe(self, state_token: int, outcome: int) -> None:
        del outcome
        idx = int(state_token) % len(self.counts)
        self.counts[idx] += 1.0

    def entropy(self) -> float:
        probabilities = self.counts / self.counts.sum()
        return float(-(probabilities * np.log(probabilities + 1e-12)).sum())

    def ontology_split(self, left: np.ndarray, right: np.ndarray) -> float:
        left_counts = np.bincount(left.ravel(), minlength=16).astype(np.float64)
        right_counts = np.bincount(right.ravel(), minlength=16).astype(np.float64)
        left_counts /= max(left_counts.sum(), 1.0)
        right_counts /= max(right_counts.sum(), 1.0)
        return float(0.5 * np.abs(left_counts - right_counts).sum())

    def bayesian_surprise(self, predicted: np.ndarray, actual: np.ndarray) -> float:
        total = predicted.size
        mismatch = float(np.count_nonzero(predicted != actual)) / total
        entropy = self.entropy()
        return float(mismatch * (1.0 + entropy / max(math.log(len(self.counts)), 1e-12)))


def should_fork_regime(surprise: float, threshold: float = 0.25) -> bool:
    return surprise >= threshold
