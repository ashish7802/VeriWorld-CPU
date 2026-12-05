"""Tests for the six-metric Scorer and ExperimentMetrics."""

from __future__ import annotations

from veriworld.integrity import AuditViolation
from veriworld.scorer import Scorer


def test_scorer_records_all_six_metrics_and_separates_replay() -> None:
    """Scorer computes all 6 metrics and distinguishes off-log vs historical replay."""
    scorer = Scorer(human_median_actions=50)
    # 2 off-log predictions: 1 match, 1 miss -> 0.5 off-log accuracy.
    scorer.record_prediction(verified=True, exact_match=True, is_first_seen=True)
    scorer.record_prediction(verified=True, exact_match=False, is_first_seen=True)
    # 2 historical replay predictions: both match -> 1.0 replay accuracy.
    scorer.record_prediction(verified=True, exact_match=True, is_first_seen=False)
    scorer.record_prediction(verified=True, exact_match=True, is_first_seen=False)

    scorer.record_level_clear(first_hypothesis_correct=True)
    scorer.record_level_clear(first_hypothesis_correct=False)
    scorer.record_regime_costs(initial_cost=40, return_cost=36)
    scorer.record_episode_progress(levels_completed=2, win_levels=4, agent_actions=50)

    metrics = scorer.compute(cpu_wall_seconds=1.25)
    assert metrics.rhae == 0.5
    assert metrics.off_log_exact_acc == 0.5
    assert metrics.historical_replay_acc == 1.0
    assert metrics.first_goal_hypothesis_acc == 0.5
    assert metrics.zero_evasion_coverage_rate == 1.0
    assert metrics.drift_retention_ratio == 0.9
    assert metrics.input_tokens == 0
    assert metrics.output_tokens == 0
    assert metrics.api_cost_usd == 0.0
    assert metrics.cpu_wall_seconds == 1.25
    assert metrics.integrity_valid is True


def test_scorer_invalidates_run_on_evasion_or_audit_violation() -> None:
    """Any unverified prediction or audit violation marks integrity_valid=False."""
    scorer = Scorer()
    scorer.record_prediction(verified=False, exact_match=False, is_first_seen=True)
    assert scorer.compute().integrity_valid is False

    clean_scorer = Scorer()
    clean_scorer.record_prediction(verified=True, exact_match=True, is_first_seen=True)
    clean_scorer.record_audit_violations(
        [AuditViolation(category="forbidden_file_access", detail="read", source="log")]
    )
    assert clean_scorer.compute().integrity_valid is False
