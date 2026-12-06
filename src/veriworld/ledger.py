"""Append-only bi-temporal SQLite ledger with lossless 4-bit grid packing."""

from __future__ import annotations

import hashlib
import sqlite3
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from veriworld.integrity import GRID_HEIGHT, GRID_WIDTH, TOTAL_CELLS, validate_prediction

PACKED_GRID_BYTES = TOTAL_CELLS // 2  # 2,048 bytes for 64x64 4-bit cells

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS regimes (
    regime_id INTEGER PRIMARY KEY AUTOINCREMENT,
    parent_regime_id INTEGER REFERENCES regimes(regime_id),
    valid_from_step INTEGER NOT NULL,
    valid_to_step INTEGER,
    sprite_signature TEXT NOT NULL,
    drift_llr REAL NOT NULL DEFAULT 0.0,
    created_at_utc TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS rule_versions (
    version_id INTEGER PRIMARY KEY AUTOINCREMENT,
    regime_id INTEGER NOT NULL REFERENCES regimes(regime_id),
    code_sha256 TEXT NOT NULL,
    source_code TEXT NOT NULL,
    ast_nodes INTEGER NOT NULL CHECK (ast_nodes >= 0),
    exact_replay_acc REAL NOT NULL CHECK (exact_replay_acc = 1.0),
    off_log_acc REAL NOT NULL CHECK (off_log_acc >= 0.0 AND off_log_acc <= 1.0),
    created_step INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS events (
    step_idx INTEGER PRIMARY KEY,
    regime_id INTEGER NOT NULL REFERENCES regimes(regime_id),
    level_idx INTEGER NOT NULL,
    action_id INTEGER NOT NULL,
    click_x INTEGER,
    click_y INTEGER,
    prev_grid_4bit BLOB NOT NULL CHECK (length(prev_grid_4bit) = 2048),
    pred_grid_4bit BLOB NOT NULL CHECK (length(pred_grid_4bit) = 2048),
    next_grid_4bit BLOB NOT NULL CHECK (length(next_grid_4bit) = 2048),
    anim_frame_count INTEGER NOT NULL CHECK (anim_frame_count >= 1),
    pred_sha256 TEXT NOT NULL,
    actual_sha256 TEXT NOT NULL,
    exact_match INTEGER NOT NULL CHECK (exact_match IN (0, 1)),
    is_first_seen INTEGER NOT NULL CHECK (is_first_seen IN (0, 1)),
    done_flag INTEGER NOT NULL CHECK (done_flag IN (0, 1))
);

CREATE TRIGGER IF NOT EXISTS prevent_events_update
BEFORE UPDATE ON events
BEGIN
    SELECT RAISE(ABORT, 'events table is append-only: UPDATE is forbidden');
END;

CREATE TRIGGER IF NOT EXISTS prevent_events_delete
BEFORE DELETE ON events
BEGIN
    SELECT RAISE(ABORT, 'events table is append-only: DELETE is forbidden');
END;
"""


def _pack_validated_grid(grid: np.ndarray) -> bytes:
    """Pack an already-validated (64, 64) uint8 [0, 15] grid into 2,048 bytes."""
    flat = grid.reshape(-1)
    packed = ((flat[0::2] & 0x0F) << 4) | (flat[1::2] & 0x0F)
    return packed.astype(np.uint8).tobytes()


def pack_grid(grid: np.ndarray) -> bytes:
    """Losslessly pack a 64x64 uint8 (0-15) grid into exactly 2,048 bytes."""
    validated = validate_prediction(grid)
    return _pack_validated_grid(validated)


def unpack_grid(blob: bytes) -> np.ndarray:
    """Unpack a 2,048-byte 4-bit blob back into a 64x64 uint8 array."""
    if len(blob) != PACKED_GRID_BYTES:
        raise ValueError(f"Expected {PACKED_GRID_BYTES} bytes, got {len(blob)}.")
    raw = np.frombuffer(blob, dtype=np.uint8)
    out = np.empty(TOTAL_CELLS, dtype=np.uint8)
    out[0::2] = (raw >> 4) & 0x0F
    out[1::2] = raw & 0x0F
    return out.reshape((GRID_HEIGHT, GRID_WIDTH))


def hash_grid_validated(grid: np.ndarray) -> str:
    """Return SHA-256 hex digest for an already-validated (64, 64) uint8 [0, 15] grid."""
    return hashlib.sha256(_pack_validated_grid(grid)).hexdigest()


def hash_grid(grid: np.ndarray) -> str:
    """Return the SHA-256 hex digest of the packed 4-bit grid representation."""
    return hashlib.sha256(pack_grid(grid)).hexdigest()


class Ledger:
    """Trusted writer for the append-only bi-temporal SQLite experiment ledger."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(self.db_path))
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode=WAL;")
        self._conn.execute("PRAGMA foreign_keys=ON;")
        self._conn.executescript(_SCHEMA_SQL)
        self._conn.commit()

    @property
    def connection(self) -> sqlite3.Connection:
        """Return the underlying trusted writer connection."""
        return self._conn

    def close(self) -> None:
        """Close the trusted writer connection."""
        self._conn.close()

    def __enter__(self) -> Ledger:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    @staticmethod
    def connect_readonly(db_path: str | Path) -> sqlite3.Connection:
        """Open a strict read-only SQLite connection (mode=ro + query_only=ON)."""
        resolved = Path(db_path).resolve()
        if not resolved.exists():
            raise FileNotFoundError(f"Ledger database does not exist: {resolved}")
        uri = f"file:{resolved.as_posix()}?mode=ro"
        conn = sqlite3.connect(uri, uri=True)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA query_only=ON;")
        conn.execute("PRAGMA foreign_keys=ON;")
        return conn

    def create_regime(
        self,
        *,
        valid_from_step: int,
        sprite_signature: str,
        parent_regime_id: int | None = None,
        valid_to_step: int | None = None,
        drift_llr: float = 0.0,
    ) -> int:
        """Insert a new regime record and return its regime_id."""
        created_at = datetime.now(UTC).isoformat()
        cur = self._conn.execute(
            """
            INSERT INTO regimes (
                parent_regime_id, valid_from_step, valid_to_step,
                sprite_signature, drift_llr, created_at_utc
            ) VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                parent_regime_id,
                valid_from_step,
                valid_to_step,
                sprite_signature,
                drift_llr,
                created_at,
            ),
        )
        self._conn.commit()
        assert cur.lastrowid is not None
        return int(cur.lastrowid)

    def record_rule_version(
        self,
        *,
        regime_id: int,
        source_code: str,
        ast_nodes: int,
        exact_replay_acc: float,
        off_log_acc: float,
        created_step: int,
    ) -> int:
        """Record an approved rule version (exact_replay_acc must be 1.0)."""
        code_sha256 = hashlib.sha256(source_code.encode("utf-8")).hexdigest()
        cur = self._conn.execute(
            """
            INSERT INTO rule_versions (
                regime_id, code_sha256, source_code, ast_nodes,
                exact_replay_acc, off_log_acc, created_step
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                regime_id,
                code_sha256,
                source_code,
                ast_nodes,
                exact_replay_acc,
                off_log_acc,
                created_step,
            ),
        )
        self._conn.commit()
        assert cur.lastrowid is not None
        return int(cur.lastrowid)

    def append_event(
        self,
        *,
        step_idx: int,
        regime_id: int,
        level_idx: int,
        action_id: int,
        prev_grid: np.ndarray,
        pred_grid: np.ndarray,
        next_grid: np.ndarray,
        animation_count: int,
        is_first_seen: bool,
        done_flag: bool,
        click_xy: tuple[int, int] | None = None,
    ) -> int:
        """Append an environment transition event to the ledger."""
        prev_blob = pack_grid(prev_grid)
        pred_blob = pack_grid(pred_grid)
        next_blob = pack_grid(next_grid)
        pred_hash = hashlib.sha256(pred_blob).hexdigest()
        actual_hash = hashlib.sha256(next_blob).hexdigest()
        exact_match = 1 if pred_hash == actual_hash else 0
        click_x = click_xy[0] if click_xy is not None else None
        click_y = click_xy[1] if click_xy is not None else None

        self._conn.execute(
            """
            INSERT INTO events (
                step_idx, regime_id, level_idx, action_id, click_x, click_y,
                prev_grid_4bit, pred_grid_4bit, next_grid_4bit,
                anim_frame_count, pred_sha256, actual_sha256,
                exact_match, is_first_seen, done_flag
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                step_idx,
                regime_id,
                level_idx,
                action_id,
                click_x,
                click_y,
                prev_blob,
                pred_blob,
                next_blob,
                animation_count,
                pred_hash,
                actual_hash,
                exact_match,
                1 if is_first_seen else 0,
                1 if done_flag else 0,
            ),
        )
        self._conn.commit()
        return int(step_idx)
