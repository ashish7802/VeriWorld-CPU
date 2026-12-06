"""Deterministic RHAE formula tests (15+) and six-metric completeness tests (Tasks 3 & 4)."""

from __future__ import annotations

import pytest

from scripts.benchmark_engine import _summarize_windows, _validate_args
from veriworld.integrity import AuditViolation
from veriworld.scorer import Scorer, compute_level_rhae

# --- Task 3: 15+ deterministic RHAE formula & boundary tests ---


@pytest.mark.parametrize(
    ("human", "agent", "cleared", "expected"),
    [
        (10, 10, True, 1.0),
        (20, 20, True, 1.0),
        (10, 20, True, 0.25),
        (10, 40, True, 0.0625),
        (10, 50, True, 0.04),  # exact 5x boundary
        (10, 51, True, 0.0),  # just over 5x cap
        (20, 2, True, 1.15),  # 100.0 -> capped at 1.15
        (20, 18, True, 1.15),  # (20/18)^2 = 1.2345 -> capped at 1.15
        (20, 19, True, (20 / 19) ** 2),  # 1.1080 < 1.15
        (10, 0, True, 0.0),  # zero actions
        (10, -5, True, 0.0),  # negative actions
        (10, 10, False, 0.0),  # uncleared level
    ],
)
def test_compute_level_rhae_parametrized(
    human: int, agent: int, cleared: bool, expected: float
) -> None:
    """Verify per-level RHAE across parity, decay, 1.15 cap, 5x budget, and zero/uncleared."""
    assert compute_level_rhae(
        human_baseline_actions=human, agent_actions=agent, cleared=cleared
    ) == pytest.approx(expected)


def test_rhae_rejects_non_positive_human_baseline() -> None:
    """Missing/non-positive human baseline must raise ValueError."""
    with pytest.raises(ValueError, match="positive"):
        compute_level_rhae(human_baseline_actions=0, agent_actions=10)
    with pytest.raises(ValueError, match="positive"):
        compute_level_rhae(human_baseline_actions=-1, agent_actions=10)


def test_rhae_level_weighted_aggregation_uneven_levels() -> None:
    """Verify E_e = sum(l * S_l) / (n*(n+1)/2) for uneven completion."""
    scorer = Scorer(human_median_actions=10)
    scorer.record_level_clear(
        first_hypothesis_correct=True, human_baseline_actions=10, agent_actions=10
    )  # l=1 -> 1.0
    scorer.record_level_clear(
        first_hypothesis_correct=True, human_baseline_actions=10, agent_actions=20
    )  # l=2 -> 0.25
    scorer.record_level_clear(
        first_hypothesis_correct=False, human_baseline_actions=10, agent_actions=2
    )  # l=3 -> 1.15
    scorer.record_episode_progress(levels_completed=3, win_levels=4, agent_actions=32)
    # denom = 4*5/2 = 10; numerator = 1*1.0 + 2*0.25 + 3*1.15 + 4*0.0 = 4.95
    assert scorer.compute(cpu_wall_seconds=0.1).rhae == pytest.approx(0.495)


def test_rhae_all_levels_cleared_at_cap() -> None:
    """When all n levels hit 1.15 cap, E_e equals 1.15."""
    scorer = Scorer(human_median_actions=20)
    for _ in range(3):
        scorer.record_level_clear(
            first_hypothesis_correct=True, human_baseline_actions=20, agent_actions=2
        )
    scorer.record_episode_progress(levels_completed=3, win_levels=3, agent_actions=6)
    assert scorer.compute(cpu_wall_seconds=0.1).rhae == pytest.approx(1.15)


# --- Task 4: Six-metric completeness tests ---


def test_six_metrics_completeness_cases() -> None:
    """Cover empty, single-transition, replay-only, partial-level, missing-cost, and API cases."""
    # 1. Empty experiment -> UNDEFINED, invalid, None coverage/drift/off_log/replay/goal/rhae
    empty = Scorer().compute(cpu_wall_seconds=0.1)
    assert empty.experiment_status == "UNDEFINED"
    assert empty.integrity_valid is False
    assert empty.zero_evasion_coverage_rate is None
    assert empty.drift_retention_ratio is None
    assert empty.rhae is None

    # 2. One transition (first-seen, valid, mismatch) + no replay/RHAE/drift -> INCOMPLETE
    one = Scorer()
    one.record_prediction(verified=True, exact_match=False, is_first_seen=True)
    m_one = one.compute(cpu_wall_seconds=0.2)
    assert m_one.off_log_exact_acc == 0.0
    assert m_one.historical_replay_acc is None
    assert m_one.zero_evasion_coverage_rate == 1.0
    assert m_one.drift_retention_ratio is None
    assert m_one.prediction_integrity_ok is True
    assert m_one.experiment_complete is False
    assert m_one.experiment_status == "INCOMPLETE"

    # 3. Replay-only predictions -> replay does NOT count as off-log generalization
    replay_only = Scorer()
    replay_only.record_prediction(verified=True, exact_match=True, is_first_seen=False)
    m_rep = replay_only.compute(cpu_wall_seconds=0.1)
    assert m_rep.historical_replay_acc == 1.0
    assert m_rep.off_log_exact_acc is None

    # 4. One invalid prediction invalidates entire run
    mixed = Scorer()
    mixed.record_prediction(verified=True, exact_match=True, is_first_seen=True)
    mixed.record_prediction(verified=False, exact_match=False, is_first_seen=True)
    m_mix = mixed.compute(cpu_wall_seconds=0.1)
    assert m_mix.zero_evasion_coverage_rate == pytest.approx(0.5)
    assert m_mix.integrity_valid is False
    assert m_mix.experiment_status == "INVALID"

    # 5. Missing initial/return regime cost validation & Phase 1 zero vs nonzero API accounting
    with pytest.raises(ValueError):
        Scorer().record_regime_costs(initial_cost=0, return_cost=10)
    with pytest.raises(ValueError):
        Scorer().record_regime_costs(initial_cost=10, return_cost=-1)

    api_scorer = Scorer(phase1_disallow_llm=False)
    api_scorer.record_prediction(verified=True, exact_match=True, is_first_seen=True)
    api_scorer.record_api_usage(input_tokens=120, output_tokens=45, api_cost_usd=0.001)
    m_api = api_scorer.compute(cpu_wall_seconds=0.3)
    assert m_api.input_tokens == 120
    assert m_api.output_tokens == 45
    assert m_api.api_cost_usd == pytest.approx(0.001)

    # 6. Audit violation invalidates otherwise valid run
    audited = Scorer()
    audited.record_prediction(verified=True, exact_match=True, is_first_seen=True)
    audited.record_audit_violations(
        [AuditViolation(category="forbidden_game_source_read", detail="ls20.py", source="log")]
    )
    assert audited.compute(cpu_wall_seconds=0.1).integrity_valid is False
    assert audited.compute(cpu_wall_seconds=0.1).experiment_status == "INVALID"


def test_benchmark_validation_and_incomplete_rejection() -> None:
    """Benchmark helper rejects invalid args and marks incomplete windows as complete=False."""
    with pytest.raises(ValueError):
        _validate_args(-1, 5, 100)
    with pytest.raises(ValueError):
        _validate_args(0, 0, 100)
    with pytest.raises(ValueError):
        _validate_args(0, 5, 0)

    incomplete = _summarize_windows(
        [2000.0, 2000.0],
        expected_windows=5,
        expected_steps_per_window=300,
        total_steps=600,
        total_sec=0.6,
        warmup_steps=100,
        init_seconds=0.01,
        reset_count=0,
        terminal_state_count=0,
    )
    assert incomplete["complete"] is False
