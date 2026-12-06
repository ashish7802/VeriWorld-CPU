"""Standalone candidate replay worker for OS sandboxes."""

from __future__ import annotations

import argparse
import json

from veriworld.gate import replay_candidate


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--candidate", required=True)
    parser.add_argument("--ledger-ro", required=True)
    parser.add_argument("--regime-id", type=int, required=True)
    args = parser.parse_args()
    passed, accuracy, violations = replay_candidate(args.candidate, args.ledger_ro, args.regime_id)
    print(
        json.dumps(
            {
                "passed": passed,
                "exact_replay_acc": accuracy,
                "violations": violations,
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
