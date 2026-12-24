"""Pydantic tool schemas and validated action models."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, field_validator

ActionType = Literal["mark_posted", "retry_row", "purge"]


def _validate_row_ids(values: list[str]) -> list[str]:
    """Ensure row_ids is non-empty and contains only unique, non-blank strings."""
    if not values:
        raise ValueError("row_ids must contain at least one row ID.")
    seen: set[str] = set()
    for item in values:
        if not isinstance(item, str) or not item.strip():
            raise ValueError("row_ids must not contain blank values.")
        if item in seen:
            raise ValueError(f"Duplicate row ID in row_ids: {item!r}.")
        seen.add(item)
    return values


class MarkPosted(BaseModel):
    """Mark one or more pending content queue rows as posted.

    Use this tool only for rows whose current status is 'pending'.
    """

    row_ids: list[str] = Field(
        ...,
        min_length=1,
        description="Unique, non-empty IDs of pending rows to transition to 'posted'.",
    )

    @field_validator("row_ids")
    @classmethod
    def check_row_ids(cls, value: list[str]) -> list[str]:
        return _validate_row_ids(value)


class RetryRow(BaseModel):
    """Retry one or more failed content queue rows by moving them back to pending.

    Use this tool only for rows whose current status is 'failed'.
    """

    row_ids: list[str] = Field(
        ...,
        min_length=1,
        description="Unique, non-empty IDs of failed rows to transition back to 'pending'.",
    )

    @field_validator("row_ids")
    @classmethod
    def check_row_ids(cls, value: list[str]) -> list[str]:
        return _validate_row_ids(value)


class PurgeStale(BaseModel):
    """Permanently remove one or more stale or obsolete rows from the content queue.

    Rows of any status may be purged. Every deleted row is snapshotted to action_log first.
    """

    row_ids: list[str] = Field(
        ...,
        min_length=1,
        description="Unique, non-empty IDs of rows to delete from content_queue.",
    )

    @field_validator("row_ids")
    @classmethod
    def check_row_ids(cls, value: list[str]) -> list[str]:
        return _validate_row_ids(value)


class ProposedAction(BaseModel):
    """Validated internal representation of a proposed queue action."""

    type: ActionType = Field(
        ...,
        description="Action type: 'mark_posted', 'retry_row', or 'purge'.",
    )
    row_ids: list[str] = Field(
        ...,
        min_length=1,
        description="Unique, non-empty list of target row IDs.",
    )

    @field_validator("row_ids")
    @classmethod
    def check_row_ids(cls, value: list[str]) -> list[str]:
        return _validate_row_ids(value)
