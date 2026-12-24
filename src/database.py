"""SQLite database initialization, schema enforcement, and connection management."""

from __future__ import annotations

import argparse
import os
import sqlite3
import sys
from collections.abc import Generator, Iterable
from contextlib import contextmanager
from typing import Any

DEFAULT_DB_PATH = "app.db"
REQUIRED_TABLES = ("content_queue", "action_log", "trust_metrics")
SEEDED_ACTION_TYPES = ("mark_posted", "retry_row", "purge")

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS content_queue (
    id TEXT PRIMARY KEY,
    content TEXT NOT NULL,
    status TEXT NOT NULL,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);
CREATE TABLE IF NOT EXISTS action_log (
    action_id TEXT PRIMARY KEY,
    action_type TEXT NOT NULL,
    target_row_id TEXT NOT NULL,
    previous_state_json TEXT NOT NULL,
    executed_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);
CREATE TABLE IF NOT EXISTS trust_metrics (
    action_type TEXT PRIMARY KEY,
    successful_executions INTEGER DEFAULT 0
);
CREATE TRIGGER IF NOT EXISTS prevent_action_log_update
BEFORE UPDATE ON action_log
BEGIN
    SELECT RAISE(ABORT, 'action_log is append-only: UPDATE is prohibited');
END;
CREATE TRIGGER IF NOT EXISTS prevent_action_log_delete
BEFORE DELETE ON action_log
BEGIN
    SELECT RAISE(ABORT, 'action_log is append-only: DELETE is prohibited');
END;
CREATE TRIGGER IF NOT EXISTS prevent_action_log_replace
BEFORE INSERT ON action_log
WHEN EXISTS (SELECT 1 FROM action_log WHERE action_id = NEW.action_id)
BEGIN
    SELECT RAISE(ABORT, 'action_log is append-only: REPLACE is prohibited');
END;
"""


def get_db_path(db_path: str | None = None) -> str:
    """Resolve the database path from an explicit argument or DB_PATH env var."""
    if db_path is not None:
        return db_path
    return os.getenv("DB_PATH", DEFAULT_DB_PATH)


@contextmanager
def get_connection(
    db_path: str | None = None,
) -> Generator[sqlite3.Connection, None, None]:
    """Yield a SQLite connection that commits, rolls back on error, and always closes."""
    resolved = get_db_path(db_path)
    conn = sqlite3.connect(resolved)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA busy_timeout = 5000")
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db(db_path: str | None = None) -> str:
    """Create tables and append-only triggers, and seed trust_metrics without resets."""
    resolved = get_db_path(db_path)
    with get_connection(resolved) as conn:
        conn.executescript(SCHEMA_SQL)
        conn.executemany(
            "INSERT OR IGNORE INTO trust_metrics (action_type, successful_executions) "
            "VALUES (?, 0)",
            [(action_type,) for action_type in SEEDED_ACTION_TYPES],
        )
    return resolved


def check_db(db_path: str | None = None) -> list[str]:
    """Return any required tables missing from the SQLite database."""
    resolved = get_db_path(db_path)
    if not os.path.exists(resolved):
        return list(REQUIRED_TABLES)
    with get_connection(resolved) as conn:
        rows = conn.execute(
            "SELECT name FROM sqlite_master WHERE type = 'table'"
        ).fetchall()
    existing = {row["name"] for row in rows}
    return [table for table in REQUIRED_TABLES if table not in existing]


def fetch_queue_rows(db_path: str | None = None) -> list[dict[str, Any]]:
    """Return all content_queue rows ordered by id as plain dicts."""
    with get_connection(db_path) as conn:
        rows = conn.execute(
            "SELECT id, content, status, created_at FROM content_queue ORDER BY id"
        ).fetchall()
    return [dict(row) for row in rows]


def fetch_trust_scores(db_path: str | None = None) -> dict[str, int]:
    """Return successful execution counts keyed by action_type."""
    with get_connection(db_path) as conn:
        rows = conn.execute(
            "SELECT action_type, successful_executions FROM trust_metrics"
        ).fetchall()
    return {row["action_type"]: int(row["successful_executions"]) for row in rows}


def increment_trust_scores(
    action_types: Iterable[str],
    db_path: str | None = None,
) -> dict[str, int]:
    """Increment successful_executions by 1 for each distinct action_type."""
    unique_types = sorted(set(action_types))
    with get_connection(db_path) as conn:
        for action_type in unique_types:
            conn.execute(
                "INSERT INTO trust_metrics (action_type, successful_executions) "
                "VALUES (?, 1) "
                "ON CONFLICT(action_type) DO UPDATE SET "
                "successful_executions = successful_executions + 1",
                (action_type,),
            )
    return fetch_trust_scores(db_path)


def fetch_action_log(db_path: str | None = None) -> list[dict[str, Any]]:
    """Return all action_log entries ordered by insertion time descending."""
    with get_connection(db_path) as conn:
        rows = conn.execute(
            "SELECT action_id, action_type, target_row_id, previous_state_json, executed_at "
            "FROM action_log ORDER BY rowid DESC"
        ).fetchall()
    return [dict(row) for row in rows]


def main(argv: list[str] | None = None) -> int:
    """CLI entry point to initialize or verify the database schema."""
    parser = argparse.ArgumentParser(
        description="Initialize or check the SQLite database."
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Verify required tables exist and exit non-zero if any are missing.",
    )
    parser.add_argument(
        "--db-path",
        default=None,
        help="Override the database file path (defaults to DB_PATH or app.db).",
    )
    args = parser.parse_args(argv)

    if args.check:
        missing = check_db(args.db_path)
        if missing:
            print(f"Missing required tables: {', '.join(missing)}", file=sys.stderr)
            return 1
        print("Database schema check passed.")
        return 0

    resolved = init_db(args.db_path)
    print(f"Initialized database at {resolved}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
