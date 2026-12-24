"""Command-line entry point for managing the queue and running the guardrailed agent."""

from __future__ import annotations

import argparse
import json
import logging
import os
import sqlite3
import sys
import uuid
from typing import Any

from dotenv import load_dotenv
from langgraph.types import Command

from src.database import (
    check_db,
    fetch_action_log,
    fetch_queue_rows,
    fetch_trust_scores,
    get_connection,
    get_db_path,
    init_db,
)
from src.graph import build_graph, get_groq_api_key
from src.operations import restore_from_log

logger = logging.getLogger(__name__)

SAMPLE_ROWS: list[tuple[str, str, str, str]] = [
    ("row-01", "Draft release notes v1.2", "pending", "2026-10-01 09:00:00"),
    ("row-02", "Publish changelog summary", "pending", "2026-10-02 11:30:00"),
    ("row-03", "Syndicate blog post to RSS", "failed", "2025-11-15 08:15:00"),
    ("row-04", "Send weekly digest email", "failed", "2025-12-01 10:00:00"),
    ("row-05", "Post Q3 retrospective thread", "posted", "2025-09-20 14:45:00"),
    ("row-06", "Legacy promo announcement", "posted", "2025-01-10 07:00:00"),
]


def _ensure_initialized(db_path: str) -> bool:
    """Return True if all required tables exist, otherwise print an actionable error."""
    missing = check_db(db_path)
    if missing:
        print(
            f"Database at {db_path} is missing tables ({', '.join(missing)}). "
            "Run: python -m src.database",
            file=sys.stderr,
        )
        return False
    return True


def _cmd_seed(db_path: str) -> int:
    """Initialize the database and insert sample rows using INSERT OR IGNORE."""
    init_db(db_path)
    with get_connection(db_path) as conn:
        conn.executemany(
            "INSERT OR IGNORE INTO content_queue (id, content, status, created_at) "
            "VALUES (?, ?, ?, ?)",
            SAMPLE_ROWS,
        )
    print(f"Seeded database at {db_path} with sample content_queue rows.")
    return 0


def _cmd_status(db_path: str) -> int:
    """Display current queue rows and trust scores."""
    if not _ensure_initialized(db_path):
        return 1
    rows = fetch_queue_rows(db_path)
    scores = fetch_trust_scores(db_path)
    print(f"Database: {db_path}")
    print(f"Content Queue ({len(rows)} rows):")
    for row in rows:
        print(
            f"  {row['id']} | {row['status']:<7} | {row['created_at']} | {row['content']}"
        )
    print("Trust Metrics:")
    for action_type in sorted(scores):
        print(f"  {action_type}: {scores[action_type]}")
    return 0


def _cmd_log(db_path: str) -> int:
    """Display entries in the append-only action_log."""
    if not _ensure_initialized(db_path):
        return 1
    entries = fetch_action_log(db_path)
    print(f"Action Log ({len(entries)} entries):")
    for entry in entries:
        print(
            f"  {entry['action_id']} | {entry['action_type']:<11} | "
            f"{entry['target_row_id']} | {entry['executed_at']}"
        )
    return 0


def _cmd_restore(db_path: str, action_id: str) -> int:
    """Restore a single queue row from action_log by action_id."""
    if not _ensure_initialized(db_path):
        return 1
    restored = restore_from_log(action_id, db_path)
    if not restored:
        print(f"Action ID not found in action_log: {action_id}", file=sys.stderr)
        return 1
    print(f"Restored queue row from action_id {action_id}.")
    return 0


def _print_interrupt_payload(payload: Any) -> None:
    """Pretty-print an interrupt payload for human review."""
    if isinstance(payload, dict):
        print("\n--- HUMAN REVIEW REQUIRED ---")
        print(payload.get("message", "Type Y to proceed."))
        print("Proposed actions:")
        print(json.dumps(payload.get("proposed_actions", []), indent=2))
        print("Affected rows:")
        print(json.dumps(payload.get("affected_rows", []), indent=2))
    else:
        print(f"\n--- HUMAN REVIEW REQUIRED ---\n{payload}")


def _cmd_run(db_path: str, instruction: str) -> int:
    """Run the LangGraph agent for an instruction, handling human review interrupts."""
    if not get_groq_api_key():
        print(
            "Error: GROQ_API_KEY is missing or holds a placeholder value. "
            "Add a valid key to .env or export it before running 'run'.",
            file=sys.stderr,
        )
        return 1

    init_db(db_path)
    try:
        graph = build_graph(db_path=db_path)
    except ValueError as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        return 1

    thread_id = str(uuid.uuid4())
    config = {"configurable": {"thread_id": thread_id}}
    initial_input: Any = {"messages": [{"role": "human", "content": instruction}]}

    result = graph.invoke(initial_input, config=config)
    while result.get("__interrupt__"):
        interrupts = result["__interrupt__"]
        for item in interrupts:
            payload = getattr(item, "value", item)
            _print_interrupt_payload(payload)
        try:
            answer = input("Decision (Y to approve, anything else to reject): ")
        except EOFError:
            logger.info("EOF received on stdin; treating as rejection.")
            print("\nEOF received; treating as rejection.")
            answer = "rejected (EOF)"
        result = graph.invoke(Command(resume=answer), config=config)

    final_result = result.get("final_result", "Completed.")
    print(f"\nResult: {final_result}")
    executed_ids = result.get("executed_action_ids") or []
    if executed_ids:
        print("Executed action IDs:")
        for action_id in executed_ids:
            print(f"  {action_id}")
    if result.get("error"):
        return 1
    return 0


def build_parser() -> argparse.ArgumentParser:
    """Construct the argparse CLI parser."""
    parser = argparse.ArgumentParser(
        description="Guardrailed queue management agent CLI."
    )
    parser.add_argument(
        "--db-path",
        default=None,
        help="Override database path (defaults to DB_PATH or app.db).",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("seed", help="Initialize the DB and seed sample queue rows.")
    subparsers.add_parser("status", help="Show queue rows and trust scores.")
    run_parser = subparsers.add_parser(
        "run", help="Run the agent with a natural-language instruction."
    )
    run_parser.add_argument("instruction", help="Instruction for the queue agent.")
    subparsers.add_parser("log", help="Display the append-only action log.")
    restore_parser = subparsers.add_parser(
        "restore", help="Restore a queue row using an action_id from action_log."
    )
    restore_parser.add_argument("action_id", help="UUID action_id to restore.")
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entry point."""
    load_dotenv()
    logging.basicConfig(
        level=os.getenv("LOG_LEVEL", "INFO"),
        format="%(levelname)s %(name)s: %(message)s",
    )
    parser = build_parser()
    args = parser.parse_args(argv)
    db_path = get_db_path(args.db_path)

    try:
        if args.command == "seed":
            return _cmd_seed(db_path)
        if args.command == "status":
            return _cmd_status(db_path)
        if args.command == "log":
            return _cmd_log(db_path)
        if args.command == "restore":
            return _cmd_restore(db_path, args.action_id)
        if args.command == "run":
            return _cmd_run(db_path, args.instruction)
    except sqlite3.Error as exc:
        print(
            f"Database error at {db_path}: {exc}. "
            "Check file permissions or run: python -m src.database",
            file=sys.stderr,
        )
        return 1
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
