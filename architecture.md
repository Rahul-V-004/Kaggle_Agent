# Autonomous ML Research Agent — V1 Architecture Specification

**Status:** V1 Architecture Blueprint (Ready for Implementation)  
**Scope:** Standard Tabular & Time-Series / Grouped Tabular ML Agent + Local Docker Execution & Tracking Stack  
**Related Docs:** [Plan_Draft.md](./Plan_Draft.md) (frozen initial vision) · [decision.md](./decision.md) (evolution log) · [coding_plan.md](./coding_plan.md) · [docs/adr/](./docs/adr/) (ADRs `001`–`006`)

---

## 1. System Overview & Core Boundaries

The V1 system implements one core rule: **decisions are made by the LLM using narrow Pydantic schemas; execution is performed deterministically by MCP tools inside an isolated Docker container.**

### 1.1 V1 Scope Boundaries

| Included in V1 | Deferred to Phase 2 / V2 |
|---|---|
| Standard Tabular & Time-Series / Grouped Tabular (CSV, Parquet) | Computer Vision, Audio, Transformer NLP (GPU/PyTorch) |
| Single-dataset (`train.csv`) and competition (`train.csv` + `test.csv`) modes | Kaggle API integration & automated submissions |
| 9-node LangGraph workflow with checkpointing, tactical repair & `--approval auto \| review` HITL | Multi-agent swarms / dynamic subagent spawning |
| Textual TUI (live terminal dashboard) + `--headless` CLI | Browser UI (FastAPI + React/Next.js) in V1 |
| 18 stage-scoped Pydantic MCP tools + fold-safe `Recipe` pipeline | Arbitrary Python code synthesis by the LLM |
| LiteLLM gateway configured for NVIDIA Build + per-node routing | FastAPI web server, Redis queue, Qdrant vector memory |
| Local Docker stack: `ml-sandbox` (MCP) + `mlflow` + `langfuse` + local `traces.jsonl` | Production Kubernetes/cloud deployment & OTel collector |

### 1.2 Runtime Topology (Host Agent + Isolated Docker Stack)

```text
┌────────────────────────────────────────────────────────────────────────────┐
│ HOST / AGENT RUNNER (Textual TUI or --headless CLI)                        │
│                                                                            │
│  LangGraph State Machine (9 Nodes, SQLite/Memory Checkpointer)             │
│   ├── Per-node System Prompts & Pydantic Structured Outputs                │
│   ├── LiteLLM Router (NVIDIA Build NIM / swappable provider config)        │
│   └── Dual AI Telemetry: Langfuse SDK + artifacts/runs/<run_id>/traces.jsonl│
└───────────────────────────────┬──────────────────────────┬─────────────────┘
                                │ MCP (Streamable HTTP)    │ HTTP (Traces)
                                ▼                          ▼
┌─────────────────────────────────────────┐   ┌──────────────────────────────┐
│ DOCKER: ml-sandbox (Isolated Network)   │   │ DOCKER: Local Tracking Stack │
│                                         │   │                              │
│  FastMCP Server (:8001/mcp)             │   │  • Langfuse v2 (:3000)       │
│   ├── Session & Recipe Registry         │   │    + Postgres                │
│   ├── Fold-Safe CV & FE Engine          │   │  • MLflow Server (:5000)     │
│   ├── Stack: pandas, duckdb, sklearn,   │   │    (Experiment metrics,      │
│   │   lightgbm, catboost, xgboost,      │   │     params, OOF & models)    │
│   │   optuna, mlflow                    │   └──────────────▲───────────────┘
│   ├── /datasets   (mounted :ro)         │                  │
│   └── /artifacts  (mounted :rw)         ├──────────────────┘
│   (No outbound internet access)         │  Logs ML runs & artifacts
└─────────────────────────────────────────┘
```

---

## 2. LangGraph Workflow Topology

The workflow uses **one controlled LangGraph state machine** with strict engineering gates before iterative experimentation begins.

```text
  [problem_intake]
         │
         ▼
       [eda]  ◀──(loops internally up to max tool turns on 4 inspection MCP tools)
         │
         ▼
  [lock_cv_contract]  ──(freezes folds, metric, target, dropped leak/ID cols)
         │
         ▼  [HITL Checkpoint when --approval review: inspect/approve/override CVContract]
     [baseline]  ──(runs recipe_v0_raw + LightGBM on locked CV)
         │
         ▼
   [plan_and_fe] ◀──────────────────────────────────────────────────────┐
         │  (creates recipe_vN via FE MCP tools + selects model/HPO)    │
         ▼                                                              │
 [execute_experiment]                                                   │
     │           │                                                      │
     │ error     │ success                                              │
     ▼           ▼                                                      │
  [repair]   [reflect_and_decide]                                       │
   (<=2x)      │        │                                               │
     │         │        └── continue (budget left & improving) ─────────┘
     └─────────┘ (exhausted retries -> log failed exp -> reflect)
               │
               │ stop (budget reached OR early-stop patience hit)
               ▼
     [ensemble_and_report]  ──(blends diverse OOFs if CV improves + final report)
               │
               ▼
              END
```

### 2.1 Node-by-Node Responsibilities & Tool Bindings

| # | Node | Execution Mode | Bound MCP Tools | Core Responsibility |
|---|---|---|---|---|
| 1 | `problem_intake` | LLM (`StructuredOutput`) | None | Parses prompt & file paths into `ProblemSpec`. Leaves ambiguous `problem_type`/`metric` as `unknown` for `eda` to resolve. |
| 2 | `eda` | LLM + Tool Loop | **4 Inspection Tools** | Inspects shape, missingness, cardinality, leakage candidates, target distribution, and time/group keys -> emits `EDAReport`. |
| 3 | `lock_cv_contract` | LLM + Deterministic Tool | `lock_cv_strategy` (1) | Confirms `problem_type` & `metric`, selects CV splitter (`stratified`/`kfold`/`group`/`time_series`), drops ID/leak cols, freezes exact fold indices. |
| 4 | `baseline` | Deterministic / Tool Call | `run_cv_experiment` (1) | Runs `recipe_v0_raw` + default LightGBM on locked CV, sets baseline score, verifies `test.csv` parity & MLflow logging. |
| 5 | `plan_and_fe` | LLM + Tool Loop | **9 Prep/FE Tools** | Selects `base_recipe_id` (usually best prior recipe), applies 1–3 targeted FE/prep steps to build `recipe_vN`, sets `pending_experiment`. |
| 6 | `execute_experiment` | Deterministic / Tool Calls | `run_cv_experiment`, `run_optuna_tuning`, `inspect_experiment_errors` (3) | Executes `pending_experiment` inside locked CV folds, collects OOFs, feature importances & error slices. Routes to `repair` on error. |
| 7 | `repair` | LLM + Tool Loop | **9 Prep/FE Tools** (optional) | Diagnoses exact execution traceback (e.g., bad column name, incompatible dtype), fixes `pending_experiment` / recipe (max 2 retries per exp). |
| 8 | `reflect_and_decide` | LLM (`StructuredOutput`) | None | Compares latest CV against `best_score`, records `lesson_learned`, updates `no_improve_streak`, decides `continue` vs. `stop`. |
| 9 | `ensemble_and_report` | Tool Call + LLM Report | `blend_oof_predictions` (1) | Blends top diverse OOF runs (adopted only if CV strictly beats best single model) and generates final Markdown/JSON report. |

---

## 3. Shared Pydantic State Schema (`AgentState`)

**Design Rule ([ADR-003](./docs/adr/ADR-003-langgraph-macro-guardrails-and-repair-loop.md)):** `AgentState` stores **lightweight Pydantic summaries, IDs, and artifact URIs—never raw DataFrames, correlation matrices, or OOF arrays.**

```python
from datetime import datetime
from typing import Literal, Optional
from pydantic import BaseModel, Field


class ProblemSpec(BaseModel):
    run_id: str
    user_prompt: str
    train_path: str
    test_path: Optional[str] = None
    dataset_id: str  # registered with ml-sandbox by AgentRunner at startup
    approval_mode: Literal["auto", "review"] = "auto"
    target_col: str
    id_cols: list[str] = Field(default_factory=list)
    problem_type: Literal["binary", "multiclass", "regression", "unknown"] = "unknown"
    metric: str = "unknown"  # e.g. "roc_auc", "rmse", "mae", "logloss", "f1"
    metric_direction: Literal["maximize", "minimize", "unknown"] = "unknown"
    time_col_hint: Optional[str] = None
    group_col_hint: Optional[str] = None


class EDAReport(BaseModel):
    n_rows_train: int
    n_rows_test: Optional[int] = None
    n_features: int
    numeric_cols: list[str]
    categorical_cols: list[str]
    datetime_cols: list[str]
    high_missing_cols: dict[str, float]  # col -> missing_ratio
    constant_or_id_cols: list[str]
    suspected_leakage_cols: list[str]
    time_col_candidate: Optional[str] = None
    group_col_candidate: Optional[str] = None
    target_summary: dict[str, float | int | str]
    drift_warnings: list[str] = Field(default_factory=list)
    key_findings: list[str]


class CVContract(BaseModel):
    contract_id: str
    problem_type: Literal["binary", "multiclass", "regression"]
    metric: str
    metric_direction: Literal["maximize", "minimize"]
    cv_strategy: Literal["stratified_kfold", "kfold", "group_kfold", "time_series_split"]
    n_splits: int = 5
    seed: int = 42
    target_col: str
    group_col: Optional[str] = None
    time_col: Optional[str] = None
    dropped_cols: list[str] = Field(default_factory=list)
    fold_artifact_path: str  # persisted fold indices inside /artifacts
    locked_at: datetime


class RecipeStep(BaseModel):
    step_id: str
    tool_name: str
    params: dict


class RecipeSummary(BaseModel):
    recipe_id: str
    parent_recipe_id: Optional[str] = None
    steps: list[RecipeStep]
    output_columns: list[str]
    created_at: datetime


class ExperimentPlan(BaseModel):
    experiment_id: str
    hypothesis: str
    recipe_id: str
    model_family: Literal["lightgbm", "catboost", "xgboost", "ridge", "logistic"]
    execution_mode: Literal["cv_train", "optuna_hpo"] = "cv_train"
    model_params: dict = Field(default_factory=dict)
    optuna_trials: int = 20
    optuna_timeout_sec: int = 300


class ExperimentRecord(BaseModel):
    experiment_id: str
    iteration: int
    recipe_id: str
    model_family: str
    hypothesis: str
    status: Literal["success", "failed"]
    cv_score_mean: Optional[float] = None
    cv_score_std: Optional[float] = None
    fold_scores: list[float] = Field(default_factory=list)
    delta_vs_best: Optional[float] = None
    top_features: list[tuple[str, float]] = Field(default_factory=list)
    error_slices_summary: Optional[str] = None
    mlflow_run_id: Optional[str] = None
    oof_path: Optional[str] = None
    test_preds_path: Optional[str] = None
    duration_sec: float = 0.0
    error_message: Optional[str] = None


class AgentBudget(BaseModel):
    max_iterations: int = 8
    current_iteration: int = 0
    max_llm_calls: int = 60
    llm_calls_used: int = 0
    max_repair_retries: int = 2
    current_repair_retries: int = 0
    early_stop_patience: int = 3
    no_improve_streak: int = 0
    max_wall_clock_sec: int = 1800


class AgentState(BaseModel):
    run_id: str
    problem_spec: ProblemSpec
    eda_report: Optional[EDAReport] = None
    cv_contract: Optional[CVContract] = None
    recipes: dict[str, RecipeSummary] = Field(default_factory=dict)
    experiments: list[ExperimentRecord] = Field(default_factory=list)
    pending_experiment: Optional[ExperimentPlan] = None
    best_experiment_id: Optional[str] = None
    best_score: Optional[float] = None
    lessons_learned: list[str] = Field(default_factory=list)
    budget: AgentBudget = Field(default_factory=AgentBudget)
    next_action: Literal["continue", "repair", "stop"] = "continue"
    final_report_md: Optional[str] = None
```

---

## 4. MCP Tool Contracts (18 Stage-Scoped Tools)

All 18 tools run inside `ml-sandbox` via **FastMCP (Streamable HTTP)** and validate arguments strictly via Pydantic.

### Category A: Dataset Inspection — Read-Only (`eda` node, 4 tools)

1. **`inspect_dataset_overview(dataset_id: str, sample_rows: int = 5)`**
   - Returns: row/column counts, column dtypes, memory MB, target summary (`dtype`, `nunique`, class counts or quantiles), and **sanitized** sample rows (truncated strings, stripped control chars to mitigate prompt injection).
2. **`analyze_missing_and_cardinality(dataset_id: str)`**
   - Returns: per-column missing count & %, unique count & ratio, constant columns, candidate ID columns.
3. **`analyze_correlations_and_leakage(dataset_id: str, target_col: str, top_k: int = 20)`**
   - Returns: top target correlations (Pearson/Spearman/mutual-info summary), high-collinearity feature pairs (`|r| > 0.95`), suspected target-leakage flags, and train-vs-test missingness/distribution drift alerts.
4. **`inspect_time_and_group_candidates(dataset_id: str)`**
   - Returns: detected/parseable datetime columns, date min/max/monotonicity check, repeated entity ID columns with group-size stats (informs `TimeSeriesSplit` vs. `GroupKFold`).

### Category B: Preprocessing & Feature Engineering — Fold-Safe Recipes (`plan_and_fe` & `repair`, 9 tools)

Every tool takes `base_recipe_id: str` (e.g., `"recipe_v0_raw"` or `"recipe_v2"`) + `new_recipe_id: str` (or appends cleanly in a staged draft) and returns **`RecipeStepResult`** containing `{recipe_id, added_columns, removed_columns, preview_rows (5), validation_warnings}`:

5. **`drop_columns(base_recipe_id: str, new_recipe_id: str, columns: list[str], reason: str)`**
6. **`cast_column_types(base_recipe_id: str, new_recipe_id: str, casts: dict[str, Literal["int", "float", "str", "category", "datetime"]])`**
7. **`add_imputation_step(base_recipe_id: str, new_recipe_id: str, columns: list[str], strategy: Literal["median", "mean", "most_frequent", "constant"], fill_value: Optional[str | float] = None, add_indicator: bool = False)`**
   - *Fold-safe:* fit on `X_train_fold` only.
8. **`add_categorical_encoding(base_recipe_id: str, new_recipe_id: str, columns: list[str], method: Literal["onehot", "ordinal", "frequency", "target_oof"], max_categories: int = 30)`**
   - *Fold-safe:* `onehot`, `ordinal`, `frequency`, and `target_oof` (smoothed out-of-fold target encoding) fit strictly inside training folds; unseen test/val categories map safely.
9. **`add_scaling_or_transform(base_recipe_id: str, new_recipe_id: str, columns: list[str], method: Literal["standard", "robust", "minmax", "log1p", "clip_quantiles"])`**
   - *Fold-safe:* `standard`, `robust`, `minmax`, `clip_quantiles` fit on `X_train_fold` only.
10. **`add_math_interaction(base_recipe_id: str, new_recipe_id: str, output_col: str, col_a: str, op: Literal["add", "sub", "mul", "div_safe"], col_b: Optional[str] = None, scalar: Optional[float] = None)`**
    - *Stateless:* `div_safe` handles division by zero (`np.nan` or epsilon guard).
11. **`add_datetime_features(base_recipe_id: str, new_recipe_id: str, column: str, parts: list[Literal["year", "month", "day", "dayofweek", "hour", "is_weekend", "dayofyear"]], cyclical: bool = False)`**
12. **`add_groupby_aggregation(base_recipe_id: str, new_recipe_id: str, group_cols: list[str], value_col: str, aggs: list[Literal["mean", "std", "min", "max", "count", "nunique"]], scope: Literal["within_split", "train_only_lookup"] = "train_only_lookup")`**
    - *Leak-safe:* `train_only_lookup` computes group statistics strictly on `X_train_fold` and maps onto val/test (prevents target/future distribution leakage); `within_split` only allowed for pure entity-local aggregations.
13. **`add_lag_rolling_features(base_recipe_id: str, new_recipe_id: str, time_col: str, value_col: str, group_cols: list[str] = [], lags: list[int] = [1, 7], rolling_windows: list[int] = [], agg: Literal["mean", "std", "min", "max"] = "mean")`**
    - *Leak-safe:* forbids `value_col == target_col` in V1 (rejects target-lagging); sorts by `(group_cols, time_col)`, strictly shifts (`shift(1)` before rolling), and carries over only the tail of `train` feature columns when computing initial `test.csv` lag windows.

### Category C: Validation, Training & HPO (`lock_cv_contract`, `baseline`, `execute_experiment`, 3 tools)

14. **`lock_cv_strategy(dataset_id: str, target_col: str, problem_type: Literal["binary", "multiclass", "regression"], metric: str, cv_strategy: Literal["stratified_kfold", "kfold", "group_kfold", "time_series_split"], n_splits: int = 5, group_col: Optional[str] = None, time_col: Optional[str] = None, drop_cols: list[str] = [], seed: int = 42)`**
    - Validates columns, checks group/time constraints, persists immutable fold indices (`folds.parquet`) and baseline `recipe_v0_raw`, and returns `CVContract`.
15. **`run_cv_experiment(contract_id: str, recipe_id: str, model_family: Literal["lightgbm", "catboost", "xgboost", "ridge", "logistic"], model_params: dict = {}, hypothesis: str = "")`**
    - Executes the recipe inside each locked CV fold, validates `test.csv` transform + prediction parity, computes CV mean/std, logs to MLflow, saves `oof.npy` & `test_preds.npy`, and returns `ExperimentRecord`.
16. **`run_optuna_tuning(contract_id: str, recipe_id: str, model_family: Literal["lightgbm", "catboost", "xgboost"], n_trials: int = 20, timeout_sec: int = 300, seed: int = 42)`**
    - Runs Optuna inside the locked CV folds with pruning/budget caps, logs best trial + full OOF/test predictions to MLflow.

### Category D: Diagnosis & Ensembling (`execute_experiment`, `ensemble_and_report`, 2 tools)

17. **`inspect_experiment_errors(experiment_id: str, top_n_features: int = 15, top_n_slices: int = 5)`**
    - Returns top feature importances + worst validation residual/misclassification slices (grouped by key categoricals or error quantiles) to guide the next `plan_and_fe` hypothesis.
18. **`blend_oof_predictions(contract_id: str, experiment_ids: list[str], method: Literal["optuna_weights", "ridge_meta", "rank_average"] = "optuna_weights")`**
    - Evaluates ensemble CV score on exact same locked folds, fits final test blend, and logs ensemble run to MLflow.

---

## 5. Fold-Safe Recipe Execution Lifecycle

Inside `ml-sandbox`, every `run_cv_experiment` executes this deterministic sequence:

1. **Load Frozen Contract:** Reads `folds.parquet`, `dropped_cols`, `target_col`, `metric`, and `seed`.
2. **Apply Stateless Pre-Split Steps:** Executes deterministic row-independent steps (e.g., `cast_column_types`, `add_math_interaction`, `add_datetime_features`) consistently on train and test.
3. **Per-Fold Loop (`fold = 0 .. n_splits - 1`):**
   - Split `(X_train_f, y_train_f)` and `(X_val_f, y_val_f)`.
   - **Fit stateful recipe steps ONLY on `(X_train_f, y_train_f)`** (`add_imputation_step`, `add_categorical_encoding`, `add_scaling_or_transform`, `train_only_lookup` group aggs).
   - Transform `X_train_f`, `X_val_f`, and `X_test` using those fold-fitted transformers.
   - Assert schema parity (same columns & dtypes between `X_train_f`, `X_val_f`, `X_test`) and zero `Inf` explosions.
   - Train `model_family`, record validation fold predictions into `oof_preds`, accumulate `test_preds` across folds.
4. **Score & Persist:** Compute overall & per-fold CV metrics, log parameters/metrics/recipe JSON/artifacts to **MLflow**, save `oof.npy` and `test_preds.npy` to `/artifacts`.

---

## 6. LLM Infrastructure & Day-1 Observability

### 6.1 LiteLLM + NVIDIA Build Routing ([ADR-005](./docs/adr/ADR-005-litellm-gateway-and-nvidia-build-routing.md))
- `configs/models.yaml` maps node roles to LiteLLM model identifiers and fallbacks:
  - `intake`, `repair`: fast structured-output model (e.g., `nvidia_nim/...` or configured OpenAI-compatible NIM endpoint)
  - `eda`, `planner`, `reflector`: stronger reasoning + tool-calling model
- Switching models or adding OpenAI/Anthropic/Gemini/Ollama later requires **only config/env edits**, zero code changes.

### 6.2 Day-1 Dual Tracing ([ADR-004](./docs/adr/ADR-004-local-docker-execution-and-observability-stack.md))
- **Langfuse (Local Docker):** Captures nested trace per `run_id` → span per LangGraph node → generation per LiteLLM call (prompt version, input/output tokens, latency, model) → tool span per MCP call (args, duration, success/error).
- **Local JSONL Mirror (`artifacts/runs/<run_id>/traces.jsonl`):** Every LLM call and MCP tool call is simultaneously appended locally as structured JSONL so traces remain inspectable offline or during unit tests.
- **MLflow (Local Docker):** Exclusively tracks ML artifacts (CV fold scores, feature importances, Optuna trials, `recipe.json`, `oof.npy`, `test_preds.npy`, trained models).

---

## 7. Local Docker Compose Stack

Planned `docker-compose.yml` services (lightweight Mac footprint):
1. `ml-sandbox`: Custom Python 3.11/3.12 image running FastMCP on `:8001/mcp` (`mem_limit` & `cpus` bounded, `/datasets:/datasets:ro`, `/artifacts:/artifacts:rw`, internal network only).
2. `mlflow`: Local MLflow server on `:5000` backed by local SQLite/Postgres + `/artifacts/mlflow`.
3. `langfuse` + `langfuse-db` (Postgres): Lightweight self-hosted Langfuse UI on `:3000` for Day-1 prompt/token/tool tracing.

*(The Textual TUI and `--headless` CLI run on the host during V1 development, subscribing to `AgentRunner` events so we can iterate on prompts/graph code and inspect traces live without rebuilding the agent image every 2 minutes.)*

---

## 8. V1 Repository Layout

```text
Kaggle_Agent/
├── Plan_Draft.md                 # Frozen V1.0 initial vision (untouched)
├── architecture.md               # This document (living V1 spec)
├── decision.md                   # Chronological decision log
├── docs/
│   └── adr/
│       ├── ADR-001-v1-tabular-modality-scope.md
│       ├── ADR-002-stage-scoped-mcp-tools-and-fold-safe-recipes.md
│       ├── ADR-003-langgraph-macro-guardrails-and-repair-loop.md
│       ├── ADR-004-local-docker-execution-and-observability-stack.md
│       ├── ADR-005-litellm-gateway-and-nvidia-build-routing.md
│       └── ADR-006-tui-interface-and-hitl-approval-modes.md
├── src/
│   ├── agent/
│   │   ├── state.py              # Pydantic AgentState & sub-models
│   │   ├── graph.py              # 9-node LangGraph topology & HITL interrupts
│   │   ├── runner.py             # Async AgentRunner emitting structured UI events
│   │   ├── nodes/                # One module per node (intake, eda, lock_cv, ...)
│   │   └── prompts/              # Versioned per-node system prompts
│   ├── tui/                      # Textual + Rich live terminal dashboard & CV review modal
│   ├── llm/
│   │   ├── client.py             # LiteLLM wrapper + structured output retries
│   │   └── router.py             # Role-to-model config loader
│   ├── mcp_client/
│   │   └── sandbox_client.py     # Async MCP client wrapper + stage tool binding
│   ├── observability/
│   │   └── tracer.py             # Dual Langfuse + local JSONL trace emitter
│   └── cli.py                    # V1 entrypoint (launches TUI or --headless mode)
├── sandbox_server/               # Code packaged into ml-sandbox Docker image
│   ├── server.py                 # FastMCP server exposing the 18 tools
│   ├── session.py                # Dataset cache & recipe registry
│   ├── inspection.py             # Category A read-only EDA functions
│   ├── recipes.py                # Category B fold-safe transform implementations
│   ├── engine.py                 # Category C & D locked CV, Optuna, MLflow, OOF blend
│   └── Dockerfile
├── configs/
│   └── models.yaml               # LiteLLM / NVIDIA Build model routing
├── datasets/                     # Local benchmark datasets (gitignored)
├── artifacts/                    # Runs, traces.jsonl, OOFs, MLflow store (gitignored)
├── tests/
│   ├── unit/                     # Recipe fold-safety, leakage, schema, routing tests
│   └── integration/              # End-to-end mock + Docker MCP smoke tests
├── docker-compose.yml
├── pyproject.toml
└── .env.example
```
