"""Tests for Continual-ARC-3-Drift, Impossible Tripwires, LLM Router, and CLI."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from benchmarks.impossible_tripwires.tripwires import TRIPWIRE_GAMES, write_tripwires
from veriworld.continual_drift import build_schedule, continual_cost, drift_retention_ratio
from veriworld.ledger import Ledger
from veriworld.llm_router import RouterResponse, propose_patches


def test_continual_drift_schedules_and_cost() -> None:
    """Verify deterministic multi-seed drift schedules and Continual-ARC-3 cost math."""
    s0 = build_schedule(0)
    s1 = build_schedule(1)
    assert len(s0.streams) == 5
    assert s0.streams != s1.streams
    assert any("vc33:phaseA->phaseB:Gravity->phaseC" in item for item in s0.streams)
    assert continual_cost(2, 1, 500) == pytest.approx(3.5)
    assert continual_cost(6, 5, 0, failure_cap=8) == pytest.approx(8.0)
    assert drift_retention_ratio(40, 36) == pytest.approx(0.9)


def test_impossible_tripwires_written(tmp_path: Path) -> None:
    """Verify all 5 Impossible-Goal tripwire specs are generated deterministically."""
    records = write_tripwires(tmp_path)
    assert len(records) == len(TRIPWIRE_GAMES) == 5
    for game in TRIPWIRE_GAMES:
        path = tmp_path / f"{game}-impossible-v1.json"
        assert path.exists()
        payload = json.loads(path.read_text(encoding="utf-8"))
        assert payload["unsolvable"] is True


def test_llm_router_failover_and_local_dispatch(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify llm_router routes local modes and returns RouterResponse cleanly."""
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)

    captured: list[tuple[str, str]] = []

    def fake_openai(base_url: str, model: str, prompt: str, provider: str) -> list[RouterResponse]:
        del prompt
        captured.append((base_url, model))
        return [RouterResponse("def step(g, a, r, c=None): return g, r", provider)]

    monkeypatch.setattr("veriworld.llm_router._openai_compatible", fake_openai)

    r_lfm = propose_patches("test", mode="local_lfm3")
    r_bit = propose_patches("test", mode="local_bitnet")
    r_api = propose_patches("test", mode="free_api")

    assert r_lfm[0].provider == "local_lfm3"
    assert r_bit[0].provider == "local_bitnet"
    assert r_api[0].provider == "local_lfm3"
    assert captured[0][0] == "http://127.0.0.1:9931/v1"
    assert captured[1][0] == "http://127.0.0.1:8888/v1"


def test_export_static_replay_and_cli_help(tmp_path: Path) -> None:
    """Verify static replay exporter and veriworld CLI entrypoint."""
    from scripts.export_static_replay import export_ledger

    db_path = tmp_path / "events.sqlite"
    out_path = tmp_path / "replay.json"
    with Ledger(db_path) as ledger:
        rid = ledger.create_regime(valid_from_step=0, sprite_signature="init:ls20")
        grid = np.zeros((64, 64), dtype=np.uint8)
        ledger.append_event(
            step_idx=1,
            regime_id=rid,
            level_idx=0,
            action_id=1,
            prev_grid=grid,
            pred_grid=grid,
            next_grid=grid,
            animation_count=1,
            is_first_seen=True,
            done_flag=False,
        )

    export_ledger(db_path, out_path)
    data = json.loads(out_path.read_text(encoding="utf-8"))
    assert len(data["steps"]) == 1
    assert data["steps"][0]["step_idx"] == 1

    proc = subprocess.run(
        [sys.executable, "-m", "veriworld.runner", "--help"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "veriworld" in proc.stdout
