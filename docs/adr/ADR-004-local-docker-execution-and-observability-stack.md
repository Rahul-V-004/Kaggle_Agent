# ADR-004: Local Docker Execution Sandbox and Day-1 Observability Stack

**Status:** Accepted  
**Date:** 2026-12-12  
**Supersedes / Refines:** `Plan_Draft.md` Sections 3, 5, 9, 10, 15

---

## Context

`Plan_Draft.md` originally listed a full production infrastructure stack (FastAPI, PostgreSQL, Redis, MinIO/S3, Qdrant, Langfuse, OpenTelemetry, MLflow, Docker) alongside a 10-stage waterfall roadmap. However, two priorities were clarified:
1. Build and prove the AI agents **first** before building backend web APIs or Kaggle API integration.
2. Track **tokens, prompts, latencies, and MCP tool calls from Day 1** using a **local Docker stack**, while keeping the ML execution environment isolated in Docker from Day 0 (once planning and initial code are ready).

## Options Considered

1. **Full Production Infra Upfront (FastAPI + Redis + Postgres + MinIO + Qdrant + OTel + Langfuse + MLflow):**
   - *Pros:* Matches eventual target deployment.
   - *Cons:* Violates `Plan_Draft.md` Risk #12 ("Avoid infrastructure complexity before there is a real requirement"); slows agent iteration and consumes excessive local Mac RAM.
2. **Pure Local Scripts Without Tracking UI:**
   - *Pros:* Fastest initial coding.
   - *Cons:* Poor visibility into prompt quality, token usage, and tool-call failures when debugging the agent.
3. **Lean Local Docker Compose Stack (ML Sandbox + MLflow + Lightweight Langfuse + Local JSONL Fallback) (Chosen):**
   - *Pros:* Delivers full Day-1 AI observability (Langfuse) and ML tracking (MLflow) plus isolated Docker execution (`ml-sandbox`) without FastAPI/Redis/MinIO/Qdrant overhead. Local JSONL trace logging ensures zero lost telemetry even when running offline unit/mock tests.
   - *Cons:* Async job queueing (Redis) and multi-user APIs (FastAPI) are deferred to Phase 2.

## Decision

1. **Local Docker Compose Stack (3 core service groups):**
   - `ml-sandbox`: Persistent isolated Python container running the FastMCP Streamable HTTP server (`pandas`, `duckdb`, `scikit-learn`, `lightgbm`, `catboost`, `xgboost`, `optuna`, `mlflow` client), mounting `/datasets` read-only and `/artifacts` read-write, with no outbound internet access.
   - `mlflow`: Local MLflow tracking server recording CV metrics, hyperparameters, recipes, OOF predictions, and models.
   - `langfuse` (+ backing Postgres): Local self-hosted Langfuse (targeting lightweight v2 compose footprint for Mac ergonomics) capturing all LLM prompts, completions, tokens, latencies, and MCP tool-call spans.
2. **Host / CLI Agent Runner + Local Fallback:**
   - The LangGraph agent runs via CLI/library first, logging to Langfuse **and** writing structured local traces to `artifacts/runs/<run_id>/traces.jsonl`.
   - `SandboxRunner` and `StateStore` sit behind clean Python interfaces so FastAPI, Redis, and remote cloud deployment can wrap the same core package in Phase 2.

## Consequences

- **Positive:** Day-1 visibility into every token and MCP tool call; reproducible MLflow runs; strict host/sandbox isolation; reasonable Mac resource footprint.
- **Negative:** Requires Docker Desktop running for end-to-end sandbox + UI tracking runs (mitigated for unit tests via mocked `SandboxRunner` and local JSONL tracing).
