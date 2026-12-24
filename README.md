# Guardrailed Queue Management Agent

A LangGraph-based content queue management agent backed by SQLite and Groq (`openai/gpt-oss-120b`), with deterministic undo logging, append-only audit triggers, LangSmith tracing, and progressive autonomy gated by explicit human approval. Every mutation passes through a Python trust gate before touching `content_queue`, snapshots the previous row state in a committed `action_log` entry before modifying or deleting data, and supports deterministic restoration via `restore_from_log`.

## Architecture

```mermaid
flowchart TD
    A["Perceive State"] -->|Reads Queue| F["SQLite Database"]
    A -->|Passes Context| B["Plan Action"]
    B -->|Proposes Mutation| C["Trust Gate Node"]
    C -->|Trust Score Low| D["Human In The Loop"]
    C -->|Trust Score High| E["Execute and Log"]
    D -->|Human Approves| E
    D -->|Human Rejects| B
    E -->|1. Write Undo Log| F
    E -->|2. Mutate State| F
    A -.->|Emit Trace| G["LangSmith Observability"]
    B -.->|Emit Trace| G
    C -.->|Emit Trace| G
    D -.->|Emit Trace| G
    E -.->|Emit Trace| G
```

## Reversible Action Flow

```mermaid
flowchart LR
    A["Action Request"] --> B["Fetch Current Row State"]
    B --> C["Write to action_log Table"]
    C --> D["Apply Mutation to queue Table"]
    D --> E["Verify Mutation"]
```

## Restore Flow

```mermaid
flowchart LR
    A["Trigger Restore ID"] --> B["Read Previous State from action_log"]
    B --> C["Overwrite queue Table with Previous State"]
```

## Project Tree

```text
docker-compose.yml
Dockerfile
.dockerignore
.env.example
.gitignore
requirements.txt
README.md
premortem.md
postmortem.md
src/__init__.py
src/database.py
src/operations.py
src/schemas.py
src/graph.py
src/agent.py
tests/__init__.py
tests/test_restore.py
tests/simulate_failure.py
```

## Quick Start (Docker)

```bash
docker compose up --build -d
docker compose exec app pytest tests/
```

Note: Docker image build and container execution were not run in this environment; only `docker compose config --quiet` was verified.

## Local Setup

```bash
uv python install 3.11
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python -r requirements.txt
cp .env.example .env
# Edit .env and set GROQ_API_KEY and LANGCHAIN_API_KEY
.venv/bin/python -m src.database
```

## CLI Examples

`seed`, `status`, `log`, and `restore` work with no API keys. `run` requires `GROQ_API_KEY`.

```bash
.venv/bin/python -m src.database
.venv/bin/python -m src.database --check
.venv/bin/python -m src.agent seed
.venv/bin/python -m src.agent status
.venv/bin/python -m src.agent run "Mark row-01 as posted."
.venv/bin/python -m src.agent log
.venv/bin/python -m src.agent restore <action_id>
.venv/bin/pytest tests/ -v
.venv/bin/python tests/simulate_failure.py
```

When `run` pauses for human review, enter `Y` or `y` to approve. Any other input (or EOF) rejects the proposed batch and sends the reason back to `plan_node`.

## Configuration

| Variable | Default | Purpose |
| --- | --- | --- |
| `LANGCHAIN_TRACING_V2` | `true` | Enables LangSmith tracing for LangGraph nodes and `@traceable` helpers. |
| `LANGCHAIN_API_KEY` | none | API key for uploading traces to LangSmith. |
| `LANGCHAIN_PROJECT` | `guardrail_agent` | LangSmith project name receiving traces. |
| `GROQ_API_KEY` | none | Groq API key required by `run` and live Scenario A in `tests/simulate_failure.py`. |
| `GROQ_MODEL` | `openai/gpt-oss-120b` | Groq chat model name passed to `ChatGroq`. |
| `TRUST_THRESHOLD` | `3` | Minimum `successful_executions` count required for autonomous execution (integer >= 1). |
| `DB_PATH` | `app.db` | Path to the SQLite database file. |

## Database Schema

### `content_queue`

| Column | Type | Constraints |
| --- | --- | --- |
| `id` | `TEXT` | `PRIMARY KEY` |
| `content` | `TEXT` | `NOT NULL` |
| `status` | `TEXT` | `NOT NULL` |
| `created_at` | `TIMESTAMP` | `DEFAULT CURRENT_TIMESTAMP` |

### `action_log` (append-only via triggers)

| Column | Type | Constraints |
| --- | --- | --- |
| `action_id` | `TEXT` | `PRIMARY KEY` |
| `action_type` | `TEXT` | `NOT NULL` |
| `target_row_id` | `TEXT` | `NOT NULL` |
| `previous_state_json` | `TEXT` | `NOT NULL` |
| `executed_at` | `TIMESTAMP` | `DEFAULT CURRENT_TIMESTAMP` |

Triggers `prevent_action_log_update` and `prevent_action_log_delete` abort any `UPDATE` or `DELETE` on `action_log`.

### `trust_metrics`

| Column | Type | Constraints |
| --- | --- | --- |
| `action_type` | `TEXT` | `PRIMARY KEY` |
| `successful_executions` | `INTEGER` | `DEFAULT 0` |

Initialization seeds `mark_posted`, `retry_row`, and `purge` at `0` using `INSERT OR IGNORE`, so reruns never reset accumulated trust.

## Trust Model

- `check_trust_node` reads `trust_metrics` in plain Python. Missing rows count as `0`.
- If any proposed action type in a batch has `successful_executions < TRUST_THRESHOLD`, the entire batch routes to `human_review_node` and pauses via `interrupt()`.
- `execute_node` independently rechecks trust or approval bound to the exact proposed batch before running mutations.
- Trust increments by exactly `1` per distinct action type per successful human-approved batch. It never increments per row, never increments for autonomous runs, and never increments on failure.
- Approval state is cleared at the start of every cycle in `perceive_node` and after execution or rejection.

## Requirements to Code

| # | Core Requirement | File | Symbol(s) |
| --- | --- | --- | --- |
| 1 | SQLite schema, idempotent seeding, closing connection manager, append-only triggers, `--check` flag | `src/database.py` | `SCHEMA_SQL`, `get_connection`, `init_db`, `check_db`, `main` |
| 2 | Undo-log-first committed mutation (`write_undo_log` before `apply_mutation`) with full snapshot matching | `src/operations.py` | `execute_mutation`, `_write_undo_log`, `_apply_mutation` |
| 3 | Strict action/column/transition validation raising specific exceptions with zero partial change | `src/operations.py` | `validate_mutation`, `UnknownActionError`, `RowNotFoundError`, `InvalidTransitionError`, `DisallowedColumnError`, `MutationConflictError` |
| 4 | Deterministic, idempotent state restoration from `action_log` | `src/operations.py` | `restore_from_log` |
| 5 | Validated Pydantic tool schemas rejecting empty, blank, and duplicate row IDs | `src/schemas.py` | `MarkPosted`, `RetryRow`, `PurgeStale`, `ProposedAction` |
| 6 | LangGraph workflow with exact node names, plain-dict state, bounded self-correction, and 429 backoff | `src/graph.py` | `AgentState`, `build_graph`, `perceive_node`, `plan_node`, `_invoke_with_backoff` |
| 7 | Deterministic trust gate with startup `TRUST_THRESHOLD` validation and whole-batch review | `src/graph.py` | `get_trust_threshold`, `check_trust_node` |
| 8 | Side-effect-free `interrupt()` review node, `Y`/`y`-only approval, bounded rejections, reverse rollback, and per-batch trust increment | `src/graph.py` | `human_review_node`, `execute_node` |
| 9 | LangSmith tracing on nodes, mutations, helpers, and restore | `src/graph.py`, `src/operations.py` | `@traceable` decorators |
| 10 | CLI with interrupt loop, unit/integration test suite, destructive failure simulation, and Docker configuration | `src/agent.py`, `tests/test_restore.py`, `tests/simulate_failure.py`, `Dockerfile`, `docker-compose.yml` | `main`, `test_*`, `run_scenario_a_live`, `run_scenario_b_scripted` |

Note: `~/queue-task.md` was not present on disk during this build, so this mapping aligns to the requirements stated in the build prompt.

## Design Decisions

- **Two separate transactions for undo log and mutation**: `_write_undo_log` commits in its own SQLite connection before `_apply_mutation` begins, guaranteeing the undo snapshot survives even if the mutation fails or the process crashes mid-flight. They are separate `@traceable` functions so LangSmith records the exact execution order.
- **Full-column optimistic matching**: `_apply_mutation` matches `WHERE id IS ? AND content IS ? AND status IS ? AND created_at IS ?` and verifies `cursor.rowcount == 1`, preventing stale overwrites if a row changed between read and write.
- **Prompt isolation**: `SYSTEM_PROMPT` treats queue content strictly as untrusted data and omits any mention of trust scores, thresholds, or approval mechanics.
- **Container runs as root**: `Dockerfile` intentionally runs as root so the `.:/app` bind mount in `docker-compose.yml` remains writable for SQLite files across host UID/GID setups.
- **No Llama models on Groq**: Defaults to `openai/gpt-oss-120b`, overridable via `GROQ_MODEL`.

## Limitations

- Trust is tracked per action type, not per row count or batch size; once `purge` reaches `TRUST_THRESHOLD`, a purge of any size runs without review.
- The default checkpointer (`MemorySaver`) stores interrupt state in memory, so pending approvals are lost if the process restarts.
- `sqlite3` is suited for single-node local execution; concurrent multi-host writers are not supported.
- In `tests/simulate_failure.py`, Scenario A depends on live Groq availability and key configuration; Scenario B uses a clearly labeled scripted planner.
