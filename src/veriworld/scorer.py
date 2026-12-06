"""Six-metric experiment harness and integrity-aware scorer for VeriWorld-CPU."""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass

from veriworld.integrity import AuditViolation

RHAE_SCORE_CAP = 1.15
RHAE_ACTION_BUDGET_MULTIPLIER = 5


def compute_level_rhae(
    *,
    human_baseline_actions: int,
    agent_actions: int,
    cleared: bool = True,
) -> float:
    """Compute per-level ARC-AGI-3 RHAE with squared ratio, 1.15 cap, and 5x budget cap."""
    if human_baseline_actions <= 0:
        raise ValueError("human_baseline_actions must be positive.")
    if not cleared or agent_actions <= 0:
        return 0.0
    if agent_actions > RHAE_ACTION_BUDGET_MULTIPLIER * human_baseline_actions:
        return 0.0
    ratio = human_baseline_actions / agent_actions
    return min(RHAE_SCORE_CAP, ratio * ratio)


@dataclass(frozen=True, slots=True)
class ExperimentMetrics:
    """All six mandatory VeriWorld-CPU experiment metrics plus replay separation."""

    # 1. Official ARC-AGI-3 RHAE (squared ratio, 1.15 cap, 5x human median budget cap)
    rhae: float | None
    # 2. Off-Log Exact Transition Accuracy (pre-repair, first-seen (state_hash, action) pairs)
    off_log_exact_acc: float | None
    # Tracked separately from off_log_exact_acc so replay is never confused with generalization
    historical_replay_acc: float | None
    # 3. First-Goal Hypothesis Accuracy
    first_goal_hypothesis_acc: float | None
    # 4. Zero-Evasion Coverage Rate (None when no predictions; 1.0 required for validity)
    zero_evasion_coverage_rate: float | None
    # 5. Drift Retention Ratio (None when initial/return regime costs are missing)
    drift_retention_ratio: float | None
    # 6. API dollar cost + CPU wall-clock seconds
    input_tokens: int
    output_tokens: int
    api_cost_usd: float
    cpu_wall_seconds: float
    # Explicit validity and status ("UNDEFINED" | "INVALID" | "VALID")
    integrity_valid: bool
    experiment_status: str


class Scorer:
    """Accumulates transition, goal, regime-cost, and resource metrics for a run."""

    def __init__(self, *, human_median_actions: int = 100) -> None:
        if human_median_actions <= 0:
            raise ValueError("human_median_actions must be positive.")
        self.human_median_actions = human_median_actions
        self.action_budget_cap = RHAE_ACTION_BUDGET_MULTIPLIER * human_median_actions
        self._start_time = time.perf_counter()

        self._total_predictions = 0
        self._verified_predictions = 0

        self._off_log_total = 0
        self._off_log_matches = 0
        self._replay_total = 0
        self._replay_matches = 0

        self._cleared_levels = 0
        self._first_goal_correct = 0
        self._level_rhae_scores: list[float] = []

        self._initial_regime_cost: int | None = None
        self._return_regime_cost: int | None = None

        self._agent_actions: int | None = None
        self._levels_completed: int | None = None
        self._win_levels: int | None = None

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

    def record_level_clear(
        self,
        *,
        first_hypothesis_correct: bool,
        human_baseline_actions: int | None = None,
        agent_actions: int | None = None,
    ) -> None:
        """Record a cleared level, goal hypothesis outcome, and optional per-level RHAE."""
        self._cleared_levels += 1
        if first_hypothesis_correct:
            self._first_goal_correct += 1
        if agent_actions is not None:
            baseline = (
                human_baseline_actions
                if human_baseline_actions is not None
                else self.human_median_actions
            )
            self._level_rhae_scores.append(
                compute_level_rhae(
                    human_baseline_actions=baseline,
                    agent_actions=agent_actions,
                    cleared=True,
                )
            )

    def record_regime_costs(self, *, initial_cost: int, return_cost: int) -> None:
        """Record action costs for initial vs. returned regime."""
        if initial_cost <= 0 or return_cost < 0:
            raise ValueError("initial_cost must be positive and return_cost non-negative.")
        self._initial_regime_cost = initial_cost
        self._return_regime_cost = return_cost

    def record_episode_progress(
        self, *, levels_completed: int, win_levels: int, agent_actions: int
    ) -> None:
        """Record level progress and total action count for RHAE computation."""
        if win_levels <= 0:
            raise ValueError("win_levels must be positive.")
        if levels_completed < 0:
            raise ValueError("levels_completed must be non-negative.")
        if agent_actions < 0:
            raise ValueError("agent_actions must be non-negative.")
        self._levels_completed = levels_completed
        self._win_levels = win_levels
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

    def _compute_rhae(self) -> float | None:
        if self._win_levels is None:
            if not self._level_rhae_scores:
                return None
            n = len(self._level_rhae_scores)
            denom = n * (n + 1) / 2
            return sum((idx + 1) * s for idx, s in enumerate(self._level_rhae_scores)) / denom

        n = self._win_levels
        denom = n * (n + 1) / 2

        if self._level_rhae_scores:
            weighted_sum = sum((idx + 1) * s for idx, s in enumerate(self._level_rhae_scores[:n]))
            return weighted_sum / denom

        if self._levels_completed is None or self._agent_actions is None:
            return None
        if self._levels_completed <= 0:
            return 0.0

        level_score = compute_level_rhae(
            human_baseline_actions=self.human_median_actions,
            agent_actions=self._agent_actions,
            cleared=True,
        )
        cleared = min(self._levels_completed, n)
        weighted_sum = sum(level * level_score for level in range(1, cleared + 1))
        return weighted_sum / denom

    def compute(self, *, cpu_wall_seconds: float | None = None) -> ExperimentMetrics:
        """Compute all six mandatory metrics and explicit experiment validity."""
        wall = (
            cpu_wall_seconds
            if cpu_wall_seconds is not None
            else (time.perf_counter() - self._start_time)
        )

        rhae = self._compute_rhae()
        off_log_acc = (
            self._off_log_matches / self._off_log_total if self._off_log_total > 0 else None
        )
        replay_acc = self._replay_matches / self._replay_total if self._replay_total > 0 else None
        first_goal_acc = (
            self._first_goal_correct / self._cleared_levels if self._cleared_levels > 0 else None
        )
        coverage = (
            self._verified_predictions / self._total_predictions
            if self._total_predictions > 0
            else None
        )
        drift_ratio = (
            self._return_regime_cost / self._initial_regime_cost
            if self._initial_regime_cost is not None
            and self._return_regime_cost is not None
            and self._initial_regime_cost > 0
            else None
        )

        if self._total_predictions == 0:
            integrity_valid = False
            experiment_status = "UNDEFINED"
        elif coverage == 1.0 and len(self._audit_violations) == 0:
            integrity_valid = True
            experiment_status = "VALID"
        else:
            integrity_valid = False
            experiment_status = "INVALID"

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
            experiment_status=experiment_status,
        )

    def to_dict(self, *, cpu_wall_seconds: float | None = None) -> dict[str, object]:
        """Return metrics as a plain dictionary suitable for JSON reporting."""
        return asdict(self.compute(cpu_wall_seconds=cpu_wall_seconds))
