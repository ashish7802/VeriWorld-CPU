"""Top-level VeriWorld CPU run orchestration."""

from __future__ import annotations

import argparse
from pathlib import Path

from veriworld.env_bridge import EngineBridge
from veriworld.ledger import Ledger
from veriworld.scorer import Scorer
from veriworld.synthesizer import cegis_repair


def run_game(
    game_id: str, mode: str = "free_api", offline: bool = True, root: str = "."
) -> dict[str, object]:
    root_path = Path(root)
    runs = root_path / "runs" / game_id
    runs.mkdir(parents=True, exist_ok=True)
    ledger_path = runs / "events.sqlite"
    workspace = root_path / "workspace"
    with Ledger(ledger_path) as ledger:
        regime_id = ledger.create_regime(valid_from_step=0, sprite_signature=f"init:{game_id}")
        bridge = EngineBridge(game_id, offline=offline, ledger=ledger, regime_id=regime_id)
        bridge.reset()
        scorer = Scorer()
        repair = cegis_repair(ledger_path, regime_id, workspace, mode=mode)
        metrics = scorer.compute()
    return {
        "game_id": game_id,
        "mode": mode,
        "ledger": str(ledger_path),
        "repair": repair,
        "metrics": metrics,
    }


def main() -> None:
    parser = argparse.ArgumentParser(prog="veriworld")
    parser.add_argument(
        "--mode", choices=["free_api", "local_lfm3", "local_bitnet"], default="free_api"
    )
    parser.add_argument("--game", default="ls20")
    parser.add_argument("--games", nargs="*")
    parser.add_argument("--competition-mode", action="store_true")
    parser.add_argument("--publish", action="store_true")
    args = parser.parse_args()
    games = args.games or [args.game]
    for game_id in games:
        print(run_game(game_id, mode=args.mode))


if __name__ == "__main__":
    main()
