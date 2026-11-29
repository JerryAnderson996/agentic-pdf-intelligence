# AGENTS.md — Agentic PDF Intelligence System

## Engineering Standards
- Package manager: ALWAYS use `uv` (`uv init`, `uv add`, `uv run`). Never use `pip` directly.
- Python version: 3.12+. Strict type annotations everywhere (`mypy --strict` compatible).
- Data contracts: Pydantic v2 strictly (`ConfigDict(extra="forbid", strict=False)` where appropriate, custom `@model_validator` for domain invariants).
- Architecture: Clean/Hexagonal separation. Agents and API routes must depend on interfaces in `domain/ports.py`, never directly on raw SDK internals.
- Async first: FastAPI routes and I/O calls must be non-blocking (`async def`). CPU-bound PDF parsing must run via `asyncio.to_thread`.
- Observability: Use `structlog` for structured JSON logs. Log every agent tool call, token count, page range read, and Pydantic validation retry.
- Determinism & Safety: Every extracted field MUST carry source provenance (`page_number`, `section_id`). Never fabricate field codes.

## Workflow & Verification Rules
1. Always produce a phased Implementation Plan before modifying or creating files, and wait for approval on Phase 1.
2. After implementing each phase, run `uv run ruff check .`, `uv run mypy src`, and `uv run pytest`.
3. Never leave placeholder `# TODO` implementations in core domain, parsing, or validation modules.
4. Keep LLM calls mockable via `LLMProviderPort` so the entire unit and integration test suite runs deterministically without requiring live API keys.
