"""Reversible, undo-logged queue mutations and deterministic state restoration."""

from __future__ import annotations

import json
import uuid
from typing import Any

from langsmith import traceable

from src.database import get_connection, get_db_path

TRANSITIONS: dict[str, tuple[str, str]] = {
    "mark_posted": ("pending", "posted"),
    "retry_row": ("failed", "pending"),
}
ALLOWED_UPDATE_COLUMNS = frozenset({"status"})
VALID_ACTIONS = frozenset({"mark_posted", "retry_row", "purge"})
ROW_COLUMNS = ("id", "content", "status", "created_at")


class QueueOperationError(Exception):
    """Base exception for queue mutation and validation failures."""


class UnknownActionError(QueueOperationError):
    """Raised when an unsupported action_type is requested."""


class RowNotFoundError(QueueOperationError):
    """Raised when the target row ID does not exist in content_queue."""


class InvalidTransitionError(QueueOperationError):
    """Raised when a requested status transition is invalid for the row's current status."""


class DisallowedColumnError(QueueOperationError):
    """Raised when new_data attempts to modify a column outside the allowed set."""


class MutationConflictError(QueueOperationError):
    """Raised when the conditional UPDATE/DELETE does not affect exactly one row."""


def validate_mutation(
    action_type: str,
    target_row_id: str,
    row: dict[str, Any] | None,
    new_data: dict[str, Any] | None = None,
) -> str | None:
    """Validate action type, target row existence, allowed columns, and status transition.

    Returns the target status for UPDATE actions, or None for purge (DELETE).
    """
    if action_type not in VALID_ACTIONS:
        raise UnknownActionError(f"Unknown action type: {action_type!r}.")

    if row is None:
        raise RowNotFoundError(f"Row not found in content_queue: {target_row_id!r}.")

    if action_type == "purge":
        if new_data:
            raise DisallowedColumnError(
                "Action 'purge' does not accept new_data columns."
            )
        return None

    required_from, target_to = TRANSITIONS[action_type]
    if new_data:
        disallowed = set(new_data.keys()) - ALLOWED_UPDATE_COLUMNS
        if disallowed:
            cols = ", ".join(sorted(disallowed))
            raise DisallowedColumnError(
                f"Disallowed column(s) for {action_type}: {cols}."
            )
        requested_status = new_data.get("status")
        if requested_status is not None and requested_status != target_to:
            raise InvalidTransitionError(
                f"Action {action_type!r} must transition status to {target_to!r}, "
                f"not {requested_status!r}."
            )

    current_status = row["status"]
    if current_status != required_from:
        raise InvalidTransitionError(
            f"Cannot execute {action_type!r} on row {target_row_id!r}: "
            f"expected status {required_from!r}, found {current_status!r}."
        )
    return target_to


@traceable(name="write_undo_log")
def _write_undo_log(
    action_id: str,
    action_type: str,
    target_row_id: str,
    snapshot: dict[str, Any],
    db_path: str,
) -> None:
    """Persist and commit the previous row snapshot to action_log before mutation."""
    previous_state_json = json.dumps(snapshot)
    with get_connection(db_path) as conn:
        conn.execute(
            "INSERT INTO action_log "
            "(action_id, action_type, target_row_id, previous_state_json) "
            "VALUES (?, ?, ?, ?)",
            (action_id, action_type, target_row_id, previous_state_json),
        )


@traceable(name="apply_mutation")
def _apply_mutation(
    action_type: str,
    snapshot: dict[str, Any],
    target_status: str | None,
    db_path: str,
) -> None:
    """Apply the UPDATE or DELETE matched on every snapshot column."""
    with get_connection(db_path) as conn:
        if action_type == "purge":
            cursor = conn.execute(
                "DELETE FROM content_queue "
                "WHERE id IS ? AND content IS ? AND status IS ? AND created_at IS ?",
                (
                    snapshot["id"],
                    snapshot["content"],
                    snapshot["status"],
                    snapshot["created_at"],
                ),
            )
        else:
            cursor = conn.execute(
                "UPDATE content_queue SET status = ? "
                "WHERE id IS ? AND content IS ? AND status IS ? AND created_at IS ?",
                (
                    target_status,
                    snapshot["id"],
                    snapshot["content"],
                    snapshot["status"],
                    snapshot["created_at"],
                ),
            )
        if cursor.rowcount != 1:
            raise MutationConflictError(
                f"Expected exactly 1 affected row for {action_type!r} on "
                f"{snapshot['id']!r}, affected {cursor.rowcount}."
            )


@traceable(name="execute_mutation")
def execute_mutation(
    action_type: str,
    target_row_id: str,
    new_data: dict[str, Any] | None = None,
    db_path: str | None = None,
) -> str:
    """Snapshot a queue row to action_log, commit it, then execute the mutation."""
    resolved_db = get_db_path(db_path)
    with get_connection(resolved_db) as conn:
        row = conn.execute(
            "SELECT id, content, status, created_at FROM content_queue WHERE id = ?",
            (target_row_id,),
        ).fetchone()
    snapshot = dict(row) if row is not None else None
    target_status = validate_mutation(action_type, target_row_id, snapshot, new_data)

    action_id = str(uuid.uuid4())
    # Commit the undo record in its own transaction before mutating content_queue.
    _write_undo_log(action_id, action_type, target_row_id, snapshot, resolved_db)
    _apply_mutation(action_type, snapshot, target_status, resolved_db)
    return action_id


@traceable(name="restore_from_log")
def restore_from_log(action_id: str, db_path: str) -> bool:
    """Restore a content_queue row to the exact state saved under action_id."""
    with get_connection(db_path) as conn:
        log_row = conn.execute(
            "SELECT previous_state_json FROM action_log WHERE action_id = ?",
            (action_id,),
        ).fetchone()
        if log_row is None:
            return False
        previous_state = json.loads(log_row["previous_state_json"])
        conn.execute(
            "REPLACE INTO content_queue (id, content, status, created_at) "
            "VALUES (?, ?, ?, ?)",
            tuple(previous_state[col] for col in ROW_COLUMNS),
        )
    return True
