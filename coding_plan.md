# Coding & Build Plan (V1 Agent-First Execution)

**Goal:** Build, test, and benchmark the V1 Autonomous ML Research Agent (Tabular & Time-Series / Grouped Tabular) using stage-scoped Pydantic MCP tools, LiteLLM (NVIDIA Build), and a local Docker execution + observability stack—before adding Kaggle API integration or cloud deployment.

**Reference Spec:** [architecture.md](./architecture.md) · **Decisions:** [decision.md](./decision.md) · **ADRs:** [docs/adr/](./docs/adr/)

---

## Milestone 0: Architecture Patch & Repository Scaffold
1. *(Done)* Patched the 2 audit fixes into [architecture.md](./architecture.md):
   - Register datasets at run startup (`AgentRunner` → `ml-sandbox`) so `dataset_id` is populated before `problem_intake` / `eda`.
   - Enforce `value_col != target_col` in `add_lag_rolling_features` and specify train-tail carry-over for `test.csv` feature lags.
2. Create project configuration & directory skeleton:
   - `pyproject.toml`, `.env.example`, `.gitignore`, `configs/models.yaml`
   - `src/` (`agent/`, `tui/`, `llm/`, `mcp_client/`, `observability/`, `cli.py`)
   - `sandbox_server/` (`server.py`, `session.py`, `inspection.py`, `recipes.py`, `engine.py`, `Dockerfile`)
   - `tests/unit/` and `tests/integration/`

---

## Milestone 1: Deterministic `sandbox_server` + FastMCP Tools + Unit Tests
*Built and tested independently before wiring any LLM calls.*

1. `sandbox_server/session.py` — Dataset registration/cache (`train.csv` + optional `test.csv`), versioned `Recipe` registry.
2. `sandbox_server/inspection.py` — Category A (4 read-only EDA functions with sanitized sample rows to prevent prompt injection).
3. `sandbox_server/recipes.py` — Category B (9 fold-safe preprocessing & FE steps returning `RecipeStepResult` with schema diff and 5-row preview).
4. `sandbox_server/engine.py` — Category C & D:
   - `lock_cv_strategy` (freezes `folds.parquet` & `recipe_v0_raw`)
   - `run_cv_experiment` (strict per-fold fit/transform, `test.csv` parity check, MLflow logging, saves `oof.npy` & `test_preds.npy`)
   - `run_optuna_tuning`
   - `inspect_experiment_errors` & `blend_oof_predictions`
5. `sandbox_server/server.py` — FastMCP **Streamable HTTP** server exposing all 18 Pydantic-typed tools.
- **Test Gate:** `pytest tests/unit/` proving zero train/val leakage, `GroupKFold`/`TimeSeriesSplit` correctness, `test.csv` transform parity, and OOF blending on synthetic datasets.

---

## Milestone 2: LangGraph Agent Core + LiteLLM + Day-1 Observability
1. `src/agent/state.py` — Pointer-only Pydantic `AgentState` and sub-models (`ProblemSpec`, `EDAReport`, `CVContract`, `RecipeSummary`, `ExperimentPlan`, `ExperimentRecord`, `AgentBudget`).
2. `src/llm/` — `LiteLLM` wrapper configured for NVIDIA Build + per-node model routing + Pydantic structured output validation.
3. `src/observability/tracer.py` — Dual Day-1 emitter logging nested spans, prompts, tokens, latencies, and MCP tool calls to **Langfuse** and local `artifacts/runs/<run_id>/traces.jsonl`.
4. `src/mcp_client/sandbox_client.py` — Async Streamable HTTP MCP client + per-node stage-scoped tool binding.
5. `src/agent/nodes/`, `src/agent/prompts/`, `src/agent/graph.py`, `src/agent/runner.py` — All 9 nodes (`problem_intake` → `eda` → `lock_cv_contract` → `[HITL review gate]` → `baseline` → `plan_and_fe` ↔ `execute_experiment`/`repair` → `reflect_and_decide` → `ensemble_and_report`) with SQLite checkpointing and `--approval auto | review`.
6. `src/tui/` & `src/cli.py` — **Textual TUI** (live stage pipeline, CV progression leaderboard, token/tool log, interactive `CVContract` review modal) + `--headless` CLI flag.
- **Test Gate:** `pytest tests/integration/` using mocked LLM/sandbox verifying state transitions, `--approval review` interrupt/resume, tactical `Repair` retry caps (`<= 2`), budget stopping, and valid `traces.jsonl` emission.

---

## Milestone 3: Local Docker Stack & Live Benchmark Runs
1. Add `sandbox_server/Dockerfile` and `docker-compose.yml` (`ml-sandbox` + `mlflow` + lightweight `langfuse` + Postgres).
2. Start Docker Desktop locally and configure NVIDIA Build API key in `.env`.
3. Run the agent end-to-end on **2 local benchmark datasets** (1 standard tabular + 1 grouped/time-series tabular).
4. Review **Langfuse traces + `traces.jsonl` + MLflow runs** together to evaluate reasoning quality, spot missing MCP tools, build new tools as needed, and iterate.
