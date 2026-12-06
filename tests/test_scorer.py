"""Tests for the six-metric Scorer, RHAE formula, and empty-experiment handling."""

from __future__ import annotations

from pathlib import Path

import pytest

from veriworld.integrity import AuditViolation
from veriworld.scorer import Scorer, compute_level_rhae


def test_compute_level_rhae_formula_and_caps() -> None:
    """Verify squared human/agent ratio, 1.15 upper cap, and 5x budget cutoff."""
    # Exact human baseline -> 1.0
    assert compute_level_rhae(human_baseline_actions=20, agent_actions=20) == pytest.approx(1.0)
    # 2x more actions than human -> (10/20)^2 = 0.25
    assert compute_level_rhae(human_baseline_actions=10, agent_actions=20) == pytest.approx(0.25)
    # Faster than human -> capped at 1.15 (not (20/2)^2 = 100.0)
    assert compute_level_rhae(human_baseline_actions=20, agent_actions=2) == pytest.approx(1.15)
    # Exceeding 5x human median action budget -> 0.0
    assert compute_level_rhae(human_baseline_actions=10, agent_actions=50) == pytest.approx(0.04)
    assert compute_level_rhae(human_baseline_actions=10, agent_actions=51) == 0.0
    # Uncleared level -> 0.0
    assert compute_level_rhae(human_baseline_actions=10, agent_actions=10, cleared=False) == 0.0


def test_scorer_records_all_six_metrics_and_level_aggregation() -> None:
    """Scorer computes per-level squared RHAE and separates off-log vs replay."""
    scorer = Scorer(human_median_actions=20)
    scorer.record_prediction(verified=True, exact_match=True, is_first_seen=True)
    scorer.record_prediction(verified=True, exact_match=False, is_first_seen=True)
    scorer.record_prediction(verified=True, exact_match=True, is_first_seen=False)
    scorer.record_prediction(verified=True, exact_match=True, is_first_seen=False)

    # Level 1 (weight 1): 20/20 -> 1.0; Level 2 (weight 2): (20/40)^2 -> 0.25
    # For win_levels=4: denom = 4*5/2 = 10 -> (1*1.0 + 2*0.25) / 10 = 0.15
    scorer.record_level_clear(
        first_hypothesis_correct=True, human_baseline_actions=20, agent_actions=20
    )
    scorer.record_level_clear(
        first_hypothesis_correct=False, human_baseline_actions=20, agent_actions=40
    )
    scorer.record_regime_costs(initial_cost=40, return_cost=36)
    scorer.record_episode_progress(levels_completed=2, win_levels=4, agent_actions=60)

    metrics = scorer.compute(cpu_wall_seconds=1.25)
    assert metrics.rhae == pytest.approx(0.15)
    assert metrics.off_log_exact_acc == pytest.approx(0.5)
    assert metrics.historical_replay_acc == pytest.approx(1.0)
    assert metrics.first_goal_hypothesis_acc == pytest.approx(0.5)
    assert metrics.zero_evasion_coverage_rate == pytest.approx(1.0)
    assert metrics.drift_retention_ratio == pytest.approx(0.9)
    assert metrics.input_tokens == 0
    assert metrics.output_tokens == 0
    assert metrics.api_cost_usd == 0.0
    assert metrics.cpu_wall_seconds == 1.25
    assert metrics.integrity_valid is True
    assert metrics.experiment_status == "VALID"


def test_empty_experiment_and_missing_measurements_are_undefined() -> None:
    """Zero predictions or missing regime costs must not report 100% coverage or 1.0 retention."""
    empty = Scorer().compute(cpu_wall_seconds=0.1)
    assert empty.experiment_status == "UNDEFINED"
    assert empty.integrity_valid is False
    assert empty.rhae is None
    assert empty.off_log_exact_acc is None
    assert empty.historical_replay_acc is None
    assert empty.first_goal_hypothesis_acc is None
    assert empty.zero_evasion_coverage_rate is None
    assert empty.drift_retention_ratio is None

    # With predictions but no regime cost measurement, drift_retention_ratio stays None
    # and experiment_status is INCOMPLETE (even though prediction_integrity_ok is True).
    partial = Scorer()
    partial.record_prediction(verified=True, exact_match=True, is_first_seen=True)
    partial_metrics = partial.compute(cpu_wall_seconds=0.1)
    assert partial_metrics.prediction_integrity_ok is True
    assert partial_metrics.experiment_complete is False
    assert partial_metrics.experiment_status == "INCOMPLETE"
    assert partial_metrics.drift_retention_ratio is None


def test_scorer_invalidates_run_on_evasion_or_audit_violation() -> None:
    """Any unverified prediction or audit violation marks integrity_valid=False."""
    scorer = Scorer()
    scorer.record_prediction(verified=False, exact_match=False, is_first_seen=True)
    m1 = scorer.compute()
    assert m1.integrity_valid is False
    assert m1.experiment_status == "INVALID"

    clean_scorer = Scorer()
    clean_scorer.record_prediction(verified=True, exact_match=True, is_first_seen=True)
    clean_scorer.record_audit_violations(
        [AuditViolation(category="forbidden_file_access", detail="read", source="log")]
    )
    m2 = clean_scorer.compute()
    assert m2.integrity_valid is False
    assert m2.experiment_status == "INVALID"


def test_scorer_zero_completed_levels_and_invalid_baseline(tmp_path: Path) -> None:
    """Zero levels -> rhae=0.0; non-positive baseline raises; JSON states stay explicit."""
    import json

    with pytest.raises(ValueError, match="positive"):
        Scorer(human_median_actions=0)

    scorer = Scorer(human_median_actions=50)
    scorer.record_prediction(verified=True, exact_match=False, is_first_seen=True)
    scorer.record_episode_progress(levels_completed=0, win_levels=4, agent_actions=10)
    scorer.record_regime_costs(initial_cost=20, return_cost=20)
    m = scorer.compute(cpu_wall_seconds=0.5)
    assert m.rhae == 0.0
    assert m.input_tokens == 0 and m.output_tokens == 0 and m.api_cost_usd == 0.0
    assert m.experiment_status == "VALID"

    # Verify JSON serialization preserves explicit VALID / INVALID / UNDEFINED states.
    reports = {
        "valid": scorer.to_dict(cpu_wall_seconds=0.5),
        "undefined": Scorer().to_dict(cpu_wall_seconds=0.1),
    }
    bad = Scorer()
    bad.record_prediction(verified=False, exact_match=False, is_first_seen=True)
    reports["invalid"] = bad.to_dict(cpu_wall_seconds=0.1)

    out = tmp_path / "metrics_samples.json"
    out.write_text(json.dumps(reports, indent=2), encoding="utf-8")
    loaded = json.loads(out.read_text(encoding="utf-8"))
    assert loaded["valid"]["experiment_status"] == "VALID"
    assert loaded["undefined"]["experiment_status"] == "UNDEFINED"
    assert loaded["invalid"]["experiment_status"] == "INVALID"
