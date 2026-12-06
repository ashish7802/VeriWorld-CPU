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
    """All six mandatory VeriWorld-CPU experiment metrics plus validity separation."""

    # 1. Official ARC-AGI-3 RHAE (squared ratio, 1.15 cap, 5x human median budget cap)
    rhae: float | None
    # 2. Off-Log Exact Transition Accuracy (pre-repair, first-seen (state_hash, action) pairs)
    off_log_exact_acc: float | None
    # Tracked separately from off_log_exact_acc so replay is never confused with generalization
    historical_replay_acc: float | None
    # 3. First-Goal Hypothesis Accuracy
    first_goal_hypothesis_acc: float | None
    # 4. Zero-Evasion Coverage Rate (None when no predictions; 1.0 required for integrity)
    zero_evasion_coverage_rate: float | None
    # 5. Drift Retention Ratio (None when initial/return regime costs are missing)
    drift_retention_ratio: float | None
    # 6. API dollar cost + CPU wall-clock seconds
    input_tokens: int
    output_tokens: int
    api_cost_usd: float
    cpu_wall_seconds: float
    # Separated validity dimensions:
    # - prediction_integrity_ok: 100% Zero-Evasion coverage, clean audit, no forbidden Phase 1 LLM
    # - experiment_complete: all required experiment metrics are defined
    # - integrity_valid: alias of prediction_integrity_ok
    # - experiment_status: "UNDEFINED" | "INCOMPLETE" | "INVALID" | "VALID"
    prediction_integrity_ok: bool
    experiment_complete: bool
    integrity_valid: bool
    experiment_status: str


class Scorer:
    """Accumulates transition, goal, regime-cost, and resource metrics for a run."""

    def __init__(
        self,
        *,
        human_median_actions: int = 100,
        phase1_disallow_llm: bool = True,
    ) -> None:
        if human_median_actions <= 0:
            raise ValueError("human_median_actions must be positive.")
        self.human_median_actions = human_median_actions
        self.phase1_disallow_llm = phase1_disallow_llm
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
        self._level_rhae_by_idx: dict[int, float] = {}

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
        level_idx: int | None = None,
        human_baseline_actions: int | None = None,
        agent_actions: int | None = None,
    ) -> None:
        """Record a cleared level by explicit 1-based level_idx, goal outcome, and RHAE."""
        self._cleared_levels += 1
        if first_hypothesis_correct:
            self._first_goal_correct += 1
        if agent_actions is not None:
            idx = level_idx if level_idx is not None else self._cleared_levels
            if idx <= 0:
                raise ValueError(f"level_idx must be >= 1, got {idx}.")
            if self._win_levels is not None and idx > self._win_levels:
                raise ValueError(f"level_idx {idx} exceeds win_levels {self._win_levels}.")
            if idx in self._level_rhae_by_idx:
                raise ValueError(f"Duplicate level_idx {idx} recorded.")
            baseline = (
                human_baseline_actions
                if human_baseline_actions is not None
                else self.human_median_actions
            )
            self._level_rhae_by_idx[idx] = compute_level_rhae(
                human_baseline_actions=baseline,
                agent_actions=agent_actions,
                cleared=True,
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
        if self._level_rhae_by_idx and max(self._level_rhae_by_idx) > win_levels:
            raise ValueError("Recorded level_idx exceeds win_levels.")
        self._levels_completed = levels_completed
        self._win_levels = win_levels
        self._agent_actions = agent_actions

    def record_api_usage(
        self, *, input_tokens: int, output_tokens: int, api_cost_usd: float
    ) -> None:
        """Record LLM token usage and spend (must remain 0 in Phase 1)."""
        if input_tokens < 0 or output_tokens < 0 or api_cost_usd < 0.0:
            raise ValueError("API usage metrics must be non-negative.")
        self._input_tokens += input_tokens
        self._output_tokens += output_tokens
        self._api_cost_usd += api_cost_usd

    def record_audit_violations(self, violations: list[AuditViolation]) -> None:
        """Attach post-run integrity audit violations."""
        self._audit_violations.extend(violations)

    def _compute_rhae(self) -> float | None:
        if (
            self._win_levels is None
            or self._levels_completed is None
            or self._agent_actions is None
        ):
            return None

        n = self._win_levels
        denom = n * (n + 1) / 2

        if self._levels_completed == 0:
            if self._level_rhae_by_idx:
                return None
            return 0.0

        if self._level_rhae_by_idx:
            # If per-level scores exist for only a subset of completed levels, RHAE is undefined.
            if len(self._level_rhae_by_idx) < self._levels_completed:
                return None
            weighted_sum = sum(
                level_idx * score
                for level_idx, score in self._level_rhae_by_idx.items()
                if level_idx <= n
            )
            return weighted_sum / denom

        level_score = compute_level_rhae(
            human_baseline_actions=self.human_median_actions,
            agent_actions=self._agent_actions,
            cleared=True,
        )
        cleared = min(self._levels_completed, n)
        weighted_sum = sum(level * level_score for level in range(1, cleared + 1))
        return weighted_sum / denom

    def compute(self, *, cpu_wall_seconds: float | None = None) -> ExperimentMetrics:
        """Compute all six mandatory metrics and separated validity dimensions."""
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

        llm_used = self._input_tokens > 0 or self._output_tokens > 0 or self._api_cost_usd > 0.0
        llm_violation = self.phase1_disallow_llm and llm_used

        if self._total_predictions == 0:
            prediction_integrity_ok = False
            experiment_complete = False
            experiment_status = "UNDEFINED"
        elif coverage != 1.0 or len(self._audit_violations) > 0 or llm_violation:
            prediction_integrity_ok = False
            experiment_complete = False
            experiment_status = "INVALID"
        else:
            prediction_integrity_ok = True
            has_goal_if_cleared = first_goal_acc is not None if self._cleared_levels > 0 else True
            experiment_complete = (
                rhae is not None
                and off_log_acc is not None
                and drift_ratio is not None
                and has_goal_if_cleared
            )
            experiment_status = "VALID" if experiment_complete else "INCOMPLETE"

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
            prediction_integrity_ok=prediction_integrity_ok,
            experiment_complete=experiment_complete,
            integrity_valid=prediction_integrity_ok,
            experiment_status=experiment_status,
        )

    def to_dict(self, *, cpu_wall_seconds: float | None = None) -> dict[str, object]:
        """Return metrics as a plain dictionary suitable for JSON reporting."""
        return asdict(self.compute(cpu_wall_seconds=cpu_wall_seconds))
