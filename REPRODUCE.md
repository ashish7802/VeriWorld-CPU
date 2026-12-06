# Reproduction

```bash
uv sync --locked --dev
uv run ruff check .
uv run pytest -q
uv run veriworld --mode local_lfm3 --game ls20
uv run python scripts/export_static_replay.py --runs runs --output demo_space/replays
```

Leaderboards and external APIs require user-owned credentials. No secrets belong in this repository.
