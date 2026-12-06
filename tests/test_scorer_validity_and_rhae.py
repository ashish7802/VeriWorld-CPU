"""Deterministic tests for separated validity states and level-indexed RHAE (Priorities 3 & 4)."""

from __future__ import annotations

import pytest

from veriworld.integrity import AuditViolation
from veriworld.scorer import Scorer, compute_level_rhae


def _complete_valid_scorer() -> Scorer:
    scorer = Scorer(human_median_actions=20)
    scorer.record_prediction(verified=True, exact_match=True, is_first_seen=True)
    scorer.record_prediction(verified=True, exact_match=True, is_first_seen=False)
    scorer.record_level_clear(
        first_hypothesis_correct=True, level_idx=1, human_baseline_actions=20, agent_actions=20
    )
    scorer.record_episode_progress(levels_completed=1, win_levels=2, agent_actions=20)
    scorer.record_regime_costs(initial_cost=20, return_cost=20)
    return scorer


def test_validity_model_separates_undefined_incomplete_invalid_valid() -> None:
    """Verify UNDEFINED, INCOMPLETE, INVALID, and VALID states are strictly separated."""
    # 1. UNDEFINED: 0 predictions
    m_undef = Scorer().compute(cpu_wall_seconds=0.1)
    assert m_undef.experiment_status == "UNDEFINED"
    assert m_undef.prediction_integrity_ok is False
    assert m_undef.experiment_complete is False

    # 2. INCOMPLETE: 100% prediction integrity, missing RHAE / drift costs
    s_no_rhae = Scorer()
    s_no_rhae.record_prediction(verified=True, exact_match=True, is_first_seen=True)
    s_no_rhae.record_regime_costs(initial_cost=10, return_cost=10)
    m_no_rhae = s_no_rhae.compute(cpu_wall_seconds=0.1)
    assert m_no_rhae.prediction_integrity_ok is True
    assert m_no_rhae.experiment_complete is False
    assert m_no_rhae.experiment_status == "INCOMPLETE"

    # 3. INCOMPLETE: missing drift costs
    s_no_drift = Scorer(human_median_actions=20)
    s_no_drift.record_prediction(verified=True, exact_match=True, is_first_seen=True)
    s_no_drift.record_episode_progress(levels_completed=0, win_levels=2, agent_actions=10)
    m_no_drift = s_no_drift.compute(cpu_wall_seconds=0.1)
    assert m_no_drift.prediction_integrity_ok is True
    assert m_no_drift.experiment_complete is False
    assert m_no_drift.experiment_status == "INCOMPLETE"

    # 4. INCOMPLETE: replay-only (no off-log observations)
    s_no_offlog = Scorer(human_median_actions=20)
    s_no_offlog.record_prediction(verified=True, exact_match=True, is_first_seen=False)
    s_no_offlog.record_episode_progress(levels_completed=0, win_levels=2, agent_actions=10)
    s_no_offlog.record_regime_costs(initial_cost=10, return_cost=10)
    m_no_offlog = s_no_offlog.compute(cpu_wall_seconds=0.1)
    assert m_no_offlog.off_log_exact_acc is None
    assert m_no_offlog.experiment_status == "INCOMPLETE"

    # 5. INVALID: unexpected LLM usage in Phase 1
    s_llm = _complete_valid_scorer()
    s_llm.record_api_usage(input_tokens=10, output_tokens=5, api_cost_usd=0.0)
    m_llm = s_llm.compute(cpu_wall_seconds=0.1)
    assert m_llm.prediction_integrity_ok is False
    assert m_llm.experiment_status == "INVALID"

    # 6. VALID: all integrity checks and all required metrics present
    m_valid = _complete_valid_scorer().compute(cpu_wall_seconds=0.1)
    assert m_valid.prediction_integrity_ok is True
    assert m_valid.experiment_complete is True
    assert m_valid.experiment_status == "VALID"


def test_rhae_out_of_order_later_only_and_duplicate_levels() -> None:
    """RHAE uses explicit 1-based level_idx rather than call order and rejects duplicates."""
    # Out-of-order: level 3 recorded first, level 1 recorded second across win_levels=3 (denom=6).
    s_ooo = Scorer(human_median_actions=10)
    s_ooo.record_level_clear(
        first_hypothesis_correct=True, level_idx=3, human_baseline_actions=10, agent_actions=10
    )  # 3 * 1.0 = 3.0
    s_ooo.record_level_clear(
        first_hypothesis_correct=True, level_idx=1, human_baseline_actions=10, agent_actions=20
    )  # 1 * 0.25 = 0.25
    s_ooo.record_episode_progress(levels_completed=2, win_levels=3, agent_actions=30)
    assert s_ooo.compute(cpu_wall_seconds=0.1).rhae == pytest.approx(3.25 / 6.0)

    # Duplicate level_idx must raise ValueError.
    with pytest.raises(ValueError, match="Duplicate"):
        s_ooo.record_level_clear(
            first_hypothesis_correct=True, level_idx=1, human_baseline_actions=10, agent_actions=10
        )

    # Invalid level_idx <= 0 or > win_levels must raise ValueError.
    with pytest.raises(ValueError, match=">= 1"):
        s_ooo.record_level_clear(
            first_hypothesis_correct=True, level_idx=0, human_baseline_actions=10, agent_actions=10
        )
    with pytest.raises(ValueError, match="exceeds"):
        s_ooo.record_level_clear(
            first_hypothesis_correct=True, level_idx=4, human_baseline_actions=10, agent_actions=10
        )


def test_rhae_incomplete_per_level_measurements_is_undefined() -> None:
    """If levels_completed > recorded per-level scores, rhae is None (incomplete)."""
    s = Scorer(human_median_actions=10)
    s.record_prediction(verified=True, exact_match=True, is_first_seen=True)
    s.record_regime_costs(initial_cost=10, return_cost=10)
    s.record_level_clear(
        first_hypothesis_correct=True, level_idx=1, human_baseline_actions=10, agent_actions=10
    )
    s.record_episode_progress(levels_completed=2, win_levels=3, agent_actions=20)
    m = s.compute(cpu_wall_seconds=0.1)
    assert m.rhae is None
    assert m.experiment_status == "INCOMPLETE"


@pytest.mark.parametrize(
    ("human", "agent", "expected"),
    [
        (10, 5, 1.15),
        (10, 9, 1.15),
        (10, 10, 1.0),
        (10, 15, (10 / 15) ** 2),
        (10, 50, 0.04),
        (10, 51, 0.0),
        (10, 0, 0.0),
    ],
)
def test_rhae_per_level_boundaries(human: int, agent: int, expected: float) -> None:
    """Parametrized RHAE per-level boundary checks."""
    assert compute_level_rhae(human_baseline_actions=human, agent_actions=agent) == pytest.approx(
        expected
    )


def test_scorer_audit_violation_and_partial_episode() -> None:
    """Audit violation invalidates complete run; 0 cleared levels -> rhae=0.0."""
    s_partial = Scorer(human_median_actions=20)
    s_partial.record_prediction(verified=True, exact_match=True, is_first_seen=True)
    s_partial.record_episode_progress(levels_completed=0, win_levels=4, agent_actions=5)
    s_partial.record_regime_costs(initial_cost=10, return_cost=10)
    m = s_partial.compute(cpu_wall_seconds=0.1)
    assert m.rhae == 0.0
    assert m.first_goal_hypothesis_acc is None
    assert m.experiment_status == "VALID"

    s_partial.record_audit_violations(
        [AuditViolation(category="forbidden_ledger_write", detail="tamper", source="log")]
    )
    assert s_partial.compute(cpu_wall_seconds=0.1).experiment_status == "INVALID"
