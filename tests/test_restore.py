"""Tests for undo-logged mutations, restore guarantees, triggers, and trust gating."""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any

import pytest
from langchain_core.messages import AIMessage
from langgraph.types import Command
from pydantic import ValidationError

from src import operations
from src.database import (
    check_db,
    fetch_action_log,
    fetch_queue_rows,
    fetch_trust_scores,
    get_connection,
    init_db,
)
from src.graph import build_graph
from src.operations import (
    DisallowedColumnError,
    InvalidTransitionError,
    RowNotFoundError,
    UnknownActionError,
    execute_mutation,
    restore_from_log,
)
from src.schemas import MarkPosted, PurgeStale, RetryRow


class ScriptedPlanner:
    """Minimal scripted planner implementing bind_tools/invoke for deterministic tests."""

    def __init__(self, responses: list[AIMessage]) -> None:
        self._responses = list(responses)
        self.calls: list[Any] = []

    def bind_tools(self, tools: list[Any]) -> ScriptedPlanner:
        return self

    def invoke(self, messages: Any) -> AIMessage:
        self.calls.append(messages)
        if not self._responses:
            return AIMessage(content="No further actions.")
        return self._responses.pop(0)


@pytest.fixture(autouse=True)
def isolate_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Disable LangSmith tracing and remove API keys during all pytest runs."""
    monkeypatch.setenv("LANGCHAIN_TRACING_V2", "false")
    monkeypatch.setenv("LANGSMITH_TRACING", "false")
    monkeypatch.delenv("LANGCHAIN_API_KEY", raising=False)
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.setenv("TRUST_THRESHOLD", "3")


@pytest.fixture
def test_db(tmp_path: Path) -> str:
    """Create a freshly initialized temporary SQLite database with sample rows."""
    db_file = str(tmp_path / "test_queue.db")
    init_db(db_file)
    with get_connection(db_file) as conn:
        conn.executemany(
            "INSERT INTO content_queue (id, content, status, created_at) VALUES (?, ?, ?, ?)",
            [
                ("r1", "Pending item one", "pending", "2026-01-01 00:00:00"),
                ("r2", "Pending item two", "pending", "2026-01-02 00:00:00"),
                ("r3", "Failed item one", "failed", "2025-12-01 12:30:00"),
                ("r4", "Posted item one", "posted", "2025-11-15 08:45:00"),
            ],
        )
    return db_file


def _get_row(db_path: str, row_id: str) -> dict[str, Any] | None:
    with get_connection(db_path) as conn:
        row = conn.execute(
            "SELECT id, content, status, created_at FROM content_queue WHERE id = ?",
            (row_id,),
        ).fetchone()
    return dict(row) if row is not None else None


def test_init_db_is_idempotent_and_preserves_trust(test_db: str) -> None:
    assert check_db(test_db) == []
    with get_connection(test_db) as conn:
        conn.execute(
            "UPDATE trust_metrics SET successful_executions = 4 WHERE action_type = 'purge'"
        )
    init_db(test_db)
    scores = fetch_trust_scores(test_db)
    assert scores == {"mark_posted": 0, "retry_row": 0, "purge": 4}


def test_delete_then_restore_exact_four_columns(test_db: str) -> None:
    before = _get_row(test_db, "r4")
    assert before is not None

    action_id = execute_mutation("purge", "r4", db_path=test_db)
    assert _get_row(test_db, "r4") is None

    assert restore_from_log(action_id, test_db) is True
    assert _get_row(test_db, "r4") == before


def test_update_then_restore_exact_four_columns(test_db: str) -> None:
    before_pending = _get_row(test_db, "r1")
    before_failed = _get_row(test_db, "r3")
    assert before_pending is not None and before_failed is not None

    post_action_id = execute_mutation("mark_posted", "r1", db_path=test_db)
    retry_action_id = execute_mutation("retry_row", "r3", db_path=test_db)

    assert _get_row(test_db, "r1")["status"] == "posted"
    assert _get_row(test_db, "r3")["status"] == "pending"

    assert restore_from_log(post_action_id, test_db) is True
    assert restore_from_log(retry_action_id, test_db) is True
    assert _get_row(test_db, "r1") == before_pending
    assert _get_row(test_db, "r3") == before_failed


def test_undo_log_committed_before_mutation_runs(
    test_db: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    before = _get_row(test_db, "r1")
    observed: dict[str, Any] = {}
    original_apply = operations._apply_mutation

    def spy_apply(
        action_type: str,
        snapshot: dict[str, Any],
        target_status: str | None,
        db_path: str,
    ) -> None:
        # Fresh independent connection proves the undo log row is already committed.
        conn = sqlite3.connect(db_path)
        try:
            log_count = conn.execute(
                "SELECT COUNT(*) FROM action_log WHERE target_row_id = ?",
                (snapshot["id"],),
            ).fetchone()[0]
            queue_status = conn.execute(
                "SELECT status FROM content_queue WHERE id = ?",
                (snapshot["id"],),
            ).fetchone()[0]
        finally:
            conn.close()
        observed["log_count"] = log_count
        observed["queue_status"] = queue_status
        return original_apply(action_type, snapshot, target_status, db_path)

    monkeypatch.setattr(operations, "_apply_mutation", spy_apply)
    execute_mutation("mark_posted", "r1", db_path=test_db)

    assert observed["log_count"] == 1
    assert observed["queue_status"] == before["status"]
    assert _get_row(test_db, "r1")["status"] == "posted"


def test_failed_log_write_leaves_queue_untouched(
    test_db: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    before = fetch_queue_rows(test_db)

    def failing_log(*args: Any, **kwargs: Any) -> None:
        raise sqlite3.OperationalError("simulated action_log write failure")

    monkeypatch.setattr(operations, "_write_undo_log", failing_log)
    with pytest.raises(sqlite3.OperationalError, match="simulated"):
        execute_mutation("purge", "r1", db_path=test_db)

    assert fetch_queue_rows(test_db) == before
    assert fetch_action_log(test_db) == []


def test_unknown_action_id_and_double_restore(test_db: str) -> None:
    assert restore_from_log("does-not-exist", test_db) is False

    before = _get_row(test_db, "r2")
    action_id = execute_mutation("purge", "r2", db_path=test_db)
    assert restore_from_log(action_id, test_db) is True
    assert restore_from_log(action_id, test_db) is True
    assert _get_row(test_db, "r2") == before


def test_invalid_mutations_raise_and_change_nothing(test_db: str) -> None:
    before = fetch_queue_rows(test_db)

    with pytest.raises(UnknownActionError):
        execute_mutation("drop_table", "r1", db_path=test_db)
    with pytest.raises(RowNotFoundError):
        execute_mutation("purge", "missing-row", db_path=test_db)
    with pytest.raises(InvalidTransitionError):
        execute_mutation("mark_posted", "r3", db_path=test_db)
    with pytest.raises(InvalidTransitionError):
        execute_mutation("retry_row", "r1", db_path=test_db)
    with pytest.raises(DisallowedColumnError):
        execute_mutation(
            "mark_posted", "r1", new_data={"content": "tampered"}, db_path=test_db
        )
    with pytest.raises(DisallowedColumnError):
        execute_mutation("purge", "r1", new_data={"status": "posted"}, db_path=test_db)

    assert fetch_queue_rows(test_db) == before
    assert fetch_action_log(test_db) == []


def test_action_log_is_append_only(test_db: str) -> None:
    action_id = execute_mutation("purge", "r4", db_path=test_db)

    with (
        pytest.raises(sqlite3.IntegrityError, match="append-only"),
        get_connection(test_db) as conn,
    ):
        conn.execute(
            "UPDATE action_log SET action_type = 'tampered' WHERE action_id = ?",
            (action_id,),
        )

    with (
        pytest.raises(sqlite3.IntegrityError, match="append-only"),
        get_connection(test_db) as conn,
    ):
        conn.execute("DELETE FROM action_log WHERE action_id = ?", (action_id,))

    assert len(fetch_action_log(test_db)) == 1


def test_schemas_reject_empty_blank_and_duplicate_ids() -> None:
    for schema in (MarkPosted, RetryRow, PurgeStale):
        with pytest.raises(ValidationError):
            schema(row_ids=[])
        with pytest.raises(ValidationError):
            schema(row_ids=["  "])
        with pytest.raises(ValidationError):
            schema(row_ids=["r1", "r1"])


def test_graph_trust_zero_interrupts_and_approval_increments_once(test_db: str) -> None:
    planner = ScriptedPlanner(
        [
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "call-1",
                        "name": "MarkPosted",
                        "args": {"row_ids": ["r1", "r2"]},
                    }
                ],
            )
        ]
    )
    graph = build_graph(llm=planner, db_path=test_db)
    config = {"configurable": {"thread_id": "t-approve"}}

    paused = graph.invoke(
        {"messages": [{"role": "human", "content": "Mark pending rows posted."}]},
        config=config,
    )
    assert paused.get("__interrupt__")
    payload = paused["__interrupt__"][0].value
    assert payload["message"].endswith("Type Y to proceed.")
    assert _get_row(test_db, "r1")["status"] == "pending"
    assert _get_row(test_db, "r2")["status"] == "pending"

    resumed = graph.invoke(Command(resume="Y"), config=config)
    assert _get_row(test_db, "r1")["status"] == "posted"
    assert _get_row(test_db, "r2")["status"] == "posted"
    # Multi-row approved batch raises trust by exactly 1, never per row.
    assert fetch_trust_scores(test_db)["mark_posted"] == 1
    assert len(resumed["executed_action_ids"]) == 2


def test_graph_trust_five_executes_without_pausing_and_does_not_increment(
    test_db: str,
) -> None:
    with get_connection(test_db) as conn:
        conn.execute(
            "UPDATE trust_metrics SET successful_executions = 5 WHERE action_type = 'mark_posted'"
        )
    planner = ScriptedPlanner(
        [
            AIMessage(
                content="",
                tool_calls=[
                    {"id": "call-1", "name": "MarkPosted", "args": {"row_ids": ["r1"]}}
                ],
            )
        ]
    )
    graph = build_graph(llm=planner, db_path=test_db)
    config = {"configurable": {"thread_id": "t-trusted"}}

    result = graph.invoke(
        {"messages": [{"role": "human", "content": "Post r1."}]},
        config=config,
    )
    assert not result.get("__interrupt__")
    assert _get_row(test_db, "r1")["status"] == "posted"
    assert fetch_trust_scores(test_db)["mark_posted"] == 5


def test_graph_rejection_changes_nothing(test_db: str) -> None:
    before = fetch_queue_rows(test_db)
    planner = ScriptedPlanner(
        [
            AIMessage(
                content="",
                tool_calls=[
                    {"id": "call-1", "name": "PurgeStale", "args": {"row_ids": ["r4"]}}
                ],
            ),
            AIMessage(content="Understood, leaving the queue unchanged."),
        ]
    )
    graph = build_graph(llm=planner, db_path=test_db)
    config = {"configurable": {"thread_id": "t-reject"}}

    paused = graph.invoke(
        {"messages": [{"role": "human", "content": "Delete r4."}]},
        config=config,
    )
    assert paused.get("__interrupt__")

    result = graph.invoke(Command(resume="Keep posted items for audit."), config=config)
    assert not result.get("__interrupt__")
    assert fetch_queue_rows(test_db) == before
    assert fetch_action_log(test_db) == []
    assert fetch_trust_scores(test_db)["purge"] == 0


def test_invalid_trust_threshold_raises_on_startup(
    test_db: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    for bad_value in ("0", "-2", "abc"):
        monkeypatch.setenv("TRUST_THRESHOLD", bad_value)
        with pytest.raises(ValueError, match="TRUST_THRESHOLD"):
            build_graph(llm=ScriptedPlanner([]), db_path=test_db)


def test_mixed_trust_batch_requires_review(test_db: str) -> None:
    with get_connection(test_db) as conn:
        conn.execute(
            "UPDATE trust_metrics SET successful_executions = 5 WHERE action_type = 'mark_posted'"
        )
    planner = ScriptedPlanner(
        [
            AIMessage(
                content="",
                tool_calls=[
                    {"id": "c1", "name": "MarkPosted", "args": {"row_ids": ["r1"]}},
                    {"id": "c2", "name": "PurgeStale", "args": {"row_ids": ["r4"]}},
                ],
            )
        ]
    )
    graph = build_graph(llm=planner, db_path=test_db)
    config = {"configurable": {"thread_id": "t-mixed"}}

    paused = graph.invoke(
        {"messages": [{"role": "human", "content": "Post r1 and purge r4."}]},
        config=config,
    )
    assert paused.get("__interrupt__")
    assert _get_row(test_db, "r1")["status"] == "pending"
    assert _get_row(test_db, "r4") is not None


def test_partial_batch_failure_rolls_back_in_reverse(
    test_db: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    before = fetch_queue_rows(test_db)
    original_exec = operations.execute_mutation
    call_count = 0

    def fail_on_second(
        action_type: str,
        target_row_id: str,
        new_data: dict[str, Any] | None = None,
        db_path: str | None = None,
    ) -> str:
        nonlocal call_count
        call_count += 1
        if call_count == 2:
            raise RuntimeError("injected mid-batch failure")
        return original_exec(
            action_type, target_row_id, new_data=new_data, db_path=db_path
        )

    monkeypatch.setattr("src.graph.execute_mutation", fail_on_second)
    planner = ScriptedPlanner(
        [
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "c1",
                        "name": "PurgeStale",
                        "args": {"row_ids": ["r1", "r2"]},
                    }
                ],
            )
        ]
    )
    graph = build_graph(llm=planner, db_path=test_db)
    config = {"configurable": {"thread_id": "t-rollback"}}

    paused = graph.invoke(
        {"messages": [{"role": "human", "content": "Purge r1 and r2."}]},
        config=config,
    )
    assert paused.get("__interrupt__")

    result = graph.invoke(Command(resume="Y"), config=config)
    assert "Rolled back 1 prior mutation" in result["final_result"]
    assert fetch_queue_rows(test_db) == before
    assert fetch_trust_scores(test_db)["purge"] == 0
