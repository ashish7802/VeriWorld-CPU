"""Deterministic Continual-ARC-3-Drift schedules and cost metrics."""

from __future__ import annotations

from dataclasses import dataclass

PUBLIC_GAMES = ("ls20", "ft09", "vc33", "wa30", "tr87")
DRIFT_MUTATIONS = {
    "vc33": "Gravity",
    "ls20": "Fog",
    "tr87": "alter_rules",
}


@dataclass(frozen=True, slots=True)
class DriftSchedule:
    seed: int
    streams: tuple[str, ...]


def build_schedule(seed: int = 0) -> DriftSchedule:
    permutations = (
        ("ls20", "ft09", "vc33", "wa30", "tr87"),
        ("ft09", "vc33", "tr87", "ls20", "wa30"),
        ("tr87", "wa30", "ls20", "vc33", "ft09"),
    )
    seed_index = seed % len(permutations)
    base = permutations[seed_index]
    stream = tuple(
        f"{game}:phaseA->phaseB:{DRIFT_MUTATIONS.get(game, 'identity')}->phaseC" for game in base
    )
    return DriftSchedule(seed=seed, streams=stream)


def continual_cost(
    initial_failures: int, drift_failures: int, total_steps: int, failure_cap: int = 8
) -> float:
    failures = min(initial_failures + drift_failures, failure_cap)
    return float(failures + total_steps / 1000.0)


def drift_retention_ratio(initial_cost: int, return_cost: int) -> float:
    if initial_cost <= 0:
        raise ValueError("initial_cost must be positive")
    return return_cost / initial_cost
