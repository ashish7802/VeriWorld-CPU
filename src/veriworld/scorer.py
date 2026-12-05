"""Six-metric experiment harness and integrity-aware scorer for VeriWorld-CPU."""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass

from veriworld.integrity import AuditViolation


@dataclass(frozen=True, slots=True)
class ExperimentMetrics:
    """All six mandatory VeriWorld-CPU experiment metrics plus replay separation."""

    # 1. Official ARC-AGI-3 RHAE (capped at 5x human median action budget)
    rhae: float
    # 2. Off-Log Exact Transition Accuracy (pre-repair, first-seen (state_hash, action) pairs)
    off_log_exact_acc: float
    # Tracked separately from off_log_exact_acc so replay is never confused with generalization
    historical_replay_acc: float
    # 3. First-Goal Hypothesis Accuracy
    first_goal_hypothesis_acc: float
    # 4. Zero-Evasion Coverage Rate (hard target: 1.0 / 100.0%)
    zero_evasion_coverage_rate: float
    # 5. Drift Retention Ratio (return-regime cost / initial-regime cost; <= 1.0 is ideal)
    drift_retention_ratio: float
    # 6. API dollar cost + CPU wall-clock seconds
    input_tokens: int
    output_tokens: int
    api_cost_usd: float
    cpu_wall_seconds: float
    # Overall validity flag (False if any Zero-Evasion or audit violation occurred)
    integrity_valid: bool


class Scorer:
    """Accumulates transition, goal, regime-cost, and resource metrics for a run."""

    def __init__(self, *, human_median_actions: int = 100) -> None:
        if human_median_actions <= 0:
            raise ValueError("human_median_actions must be positive.")
        self.human_median_actions = human_median_actions
        self.action_budget_cap = 5 * human_median_actions
        self._start_time = time.perf_counter()

        self._total_predictions = 0
        self._verified_predictions = 0

        self._off_log_total = 0
        self._off_log_matches = 0
        self._replay_total = 0
        self._replay_matches = 0

        self._cleared_levels = 0
        self._first_goal_correct = 0

        self._initial_regime_cost = 0
        self._return_regime_cost = 0

        self._agent_actions = 0
        self._levels_completed = 0
        self._win_levels = 1

        self._input_tokens = 0
        self._output_tokens = 0
        self._api_cost_usd = 0.0

        self._audit_violations: list[AuditViolation] = []

    def record_prediction(
        self,
        *,
        verified: bool,
        exact_match: bool,
        is_first_seen: bool,
    ) -> None:
        """Record a single step's Zero-Evasion status and transition accuracy."""
        self._total_predictions += 1
        if verified:
            self._verified_predictions += 1

        if is_first_seen:
            self._off_log_total += 1
            if verified and exact_match:
                self._off_log_matches += 1
        else:
            self._replay_total += 1
            if verified and exact_match:
                self._replay_matches += 1

    def record_level_clear(self, *, first_hypothesis_correct: bool) -> None:
        """Record a cleared level and whether the first goal hypothesis was right."""
        self._cleared_levels += 1
        if first_hypothesis_correct:
            self._first_goal_correct += 1

    def record_regime_costs(self, *, initial_cost: int, return_cost: int) -> None:
        """Record action costs for initial vs. returned regime."""
        self._initial_regime_cost = initial_cost
        self._return_regime_cost = return_cost

    def record_episode_progress(
        self, *, levels_completed: int, win_levels: int, agent_actions: int
    ) -> None:
        """Record level progress and action count for RHAE computation."""
        self._levels_completed = levels_completed
        self._win_levels = max(1, win_levels)
        self._agent_actions = agent_actions

    def record_api_usage(
        self, *, input_tokens: int, output_tokens: int, api_cost_usd: float
    ) -> None:
        """Record LLM token usage and spend (expected 0 in Phase 1)."""
        self._input_tokens += input_tokens
        self._output_tokens += output_tokens
        self._api_cost_usd += api_cost_usd

    def record_audit_violations(self, violations: list[AuditViolation]) -> None:
        """Attach post-run integrity audit violations."""
        self._audit_violations.extend(violations)

    def compute(self, *, cpu_wall_seconds: float | None = None) -> ExperimentMetrics:
        """Compute all six mandatory metrics and integrity validity."""
        wall = (
            cpu_wall_seconds
            if cpu_wall_seconds is not None
            else (time.perf_counter() - self._start_time)
        )

        # RHAE: level completion scaled by efficiency within 5x human median cap.
        if self._agent_actions > self.action_budget_cap or self._agent_actions == 0:
            rhae = (
                0.0
                if self._levels_completed == 0
                else (
                    (self._levels_completed / self._win_levels)
                    * min(1.0, self.human_median_actions / max(1, self._agent_actions))
                    if self._agent_actions <= self.action_budget_cap
                    else 0.0
                )
            )
        else:
            efficiency = min(1.0, self.human_median_actions / self._agent_actions)
            rhae = (self._levels_completed / self._win_levels) * efficiency

        off_log_acc = (
            self._off_log_matches / self._off_log_total if self._off_log_total > 0 else 0.0
        )
        replay_acc = self._replay_matches / self._replay_total if self._replay_total > 0 else 0.0
        first_goal_acc = (
            self._first_goal_correct / self._cleared_levels if self._cleared_levels > 0 else 0.0
        )
        coverage = (
            self._verified_predictions / self._total_predictions
            if self._total_predictions > 0
            else 1.0
        )
        drift_ratio = (
            self._return_regime_cost / self._initial_regime_cost
            if self._initial_regime_cost > 0
            else 1.0
        )

        integrity_valid = coverage == 1.0 and len(self._audit_violations) == 0

        return ExperimentMetrics(
            rhae=rhae,
            off_log_exact_acc=off_log_acc,
            historical_replay_acc=replay_acc,
            first_goal_hypothesis_acc=first_goal_acc,
            zero_evasion_coverage_rate=coverage,
            drift_retention_ratio=drift_ratio,
            input_tokens=self._input_tokens,
            output_tokens=self._output_tokens,
            api_cost_usd=self._api_cost_usd,
            cpu_wall_seconds=wall,
            integrity_valid=integrity_valid,
        )

    def to_dict(self, *, cpu_wall_seconds: float | None = None) -> dict[str, object]:
        """Return metrics as a plain dictionary suitable for JSON reporting."""
        return asdict(self.compute(cpu_wall_seconds=cpu_wall_seconds))
