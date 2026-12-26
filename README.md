# Kaggle_Agent: Autonomous ML Research Agent

An LLM agent that works a tabular ML problem the way a careful Kaggle competitor does:
it reads the task, explores the data, locks a validation strategy, gets a baseline,
then iterates on features and models before blending the best runs and writing a report.

The LLM **makes decisions but never writes code**. Every decision is returned as a
Pydantic schema, and every action is a call to one of 18 typed tools in an MCP sandbox
(pandas, scikit-learn, LightGBM, CatBoost, XGBoost, Optuna). This keeps runs reproducible
and blocks train/validation leakage by construction.

V1 scope: standard tabular and grouped / time-series tabular data (CSV or Parquet).
See [`decision.md`](decision.md) and [`docs/adr/`](docs/adr/) for why.

## How it works

A 9-node [LangGraph](https://github.com/langchain-ai/langgraph) graph
(`src/agent/graph.py`). Purple nodes ask the LLM for a typed decision; teal nodes only
call sandbox tools.

```mermaid
flowchart LR
    A[problem_intake] --> B[eda] --> C[lock_cv_contract]
    C -. "--approval review pauses here" .-> D[baseline]
    D --> E[plan_and_fe] --> F[execute_experiment]
    F -- error --> G[repair] -- retry, max 2 --> F
    F -- ok --> H[reflect_and_decide]
    H -- continue --> E
    H -- stop --> I[ensemble_and_report]

    classDef llm fill:#EEEDFE,stroke:#534AB7,color:#26215C
    classDef tool fill:#E1F5EE,stroke:#0F6E56,color:#04342C
    class A,B,C,E,G,H,I llm
    class D,F tool
```

| Node | What it does |
|---|---|
| `problem_intake` | Turns the prompt and column names into a tentative `ProblemSpec` (target, metric, ID / time / group hints) |
| `eda` | Calls read-only inspection tools, then summarises them into an `EDAReport` |
| `lock_cv_contract` | Fixes CV folds and leak columns once, so every experiment is compared on the same splits |
| `baseline` | LightGBM on the raw recipe, with no LLM call |
| `plan_and_fe` | Builds feature recipes with fold-safe tools and picks the next experiment |
| `execute_experiment` | Runs CV or Optuna tuning, with no LLM call |
| `repair` | Fixes a failed recipe (at most 2 retries per plan) |
| `reflect_and_decide` | Checks the budget (iterations, LLM calls, patience, wall clock) and decides whether to continue |
| `ensemble_and_report` | Blends up to 4 experiments from saved out-of-fold predictions and writes `report.md` |

LLM calls go through [LiteLLM](https://github.com/BerriAI/litellm) with a model per role in
[`configs/models.yaml`](configs/models.yaml) (NVIDIA Build by default). To switch provider,
edit that file; no code change is needed.

## Quickstart: in-process mode (no Docker)

The sandbox runs inside the same Python process. This is the easiest way to develop.

**Requirements:** Python 3.12+, [uv](https://docs.astral.sh/uv/), and an
[NVIDIA Build](https://build.nvidia.com) API key (or another provider set in `configs/models.yaml`).

```bash
git clone https://github.com/Rahul-V-004/Kaggle_Agent.git
cd Kaggle_Agent
uv venv -p 3.12
source .venv/bin/activate
uv pip install -e ".[dev]"

cp .env.example .env          # then set NVIDIA_NIM_API_KEY in .env
```

Put your data in `datasets/` (git-ignored), then run:

```bash
kaggle-agent \
  --prompt "Predict the 'target' column. Binary classification, optimise roc_auc." \
  --train datasets/train.csv \
  --test datasets/test.csv \
  --in-process --headless
```

Useful flags (`kaggle-agent --help` lists them all):

- Drop `--headless` to get the Textual TUI, with a live pipeline view and CV leaderboard.
- `--approval review` pauses after `lock_cv_contract` so you can approve or edit the CV plan.
- `--max-iterations N` sets the number of feature/model iterations (default 6).

**macOS:** if LightGBM or XGBoost fail to import with a `libomp.dylib` error, run
`brew install libomp`.

## Quickstart: Docker mode

The sandbox runs in its own container, alongside MLflow and a local Langfuse.

```bash
cp .env.example .env          # set NVIDIA_NIM_API_KEY
docker compose up -d --build
```

| Service | URL |
|---|---|
| ML sandbox (MCP over Streamable HTTP) | http://localhost:8001/mcp |
| MLflow UI | http://localhost:5001 |
| Langfuse UI | http://localhost:3000 (local dev login is in `docker-compose.yml`) |

Then run the agent from your host venv, without `--in-process`:

```bash
kaggle-agent --prompt "..." --train datasets/train.csv --test datasets/test.csv
```

In this mode dataset files **must be under `./datasets/`**. The container mounts that
folder read-only and refuses paths outside it.

> Status: the Docker stack has not yet been verified with a full end-to-end run.

## Troubleshooting

### TUI terminal driver crash

If the Textual TUI crashes with `ZeroDivisionError: float division by zero`
(on piped stdin, headless shells, or zero-size terminals), the agent
automatically falls back to `--headless` mode and continues the run:

```bash
kaggle-agent --train ./datasets/rates.csv --prompt "..."  # falls back to headless if needed
```

To force headless mode explicitly:

```bash
kaggle-agent --headless --train ./datasets/rates.csv --prompt "..."
```

### Sandbox engine: missing values

The sandbox engine now imputes missing values so runs don't crash on real-world
datasets with blank cells:

- **Regression target:** missing target values are imputed with the column median before encoding.
- **Feature matrix:** missing feature values are imputed with the train-fold median for all model families (LightGBM, XGBoost, CatBoost, ridge, logistic).
- **OOF blending:** blends experiments whose out-of-fold predictions contain NaN at different positions by intersecting valid rows across all sources.
- **Logistic `C=0`:** guarded against division-by-zero when computing `alpha = 1/C`.

## Where outputs go

Everything lands in `artifacts/` (git-ignored):

| Path | Contents |
|---|---|
| `artifacts/runs/<run_id>/traces.jsonl` | Every node, LLM call (prompt, tokens, latency) and tool call, one JSON line each |
| `artifacts/runs/<run_id>/report.md` | Final report: best experiment, blend result and the agent's summary |
| `artifacts/experiments/*.json` | One record per experiment (recipe, model, CV score) |
| `artifacts/recipes/*.json` | Versioned feature-engineering recipes |
| `artifacts/oofs/<exp_id>_oof.npy`, `<exp_id>_test.npy` | Out-of-fold and test predictions |
| `artifacts/mlruns/` | MLflow runs when no MLflow server is reachable (Docker mode uses `artifacts/mlflow/`) |
| `artifacts/checkpoints.sqlite` | LangGraph checkpoints (used to resume after a review pause) |

Langfuse tracing is optional. It turns on only when `LANGFUSE_*` is set in `.env` and the
host is reachable. `traces.jsonl` is always written.

## Development

```bash
.venv/bin/python -m pytest -q   # 16 tests, all mocked: no API key or Docker needed
.venv/bin/ruff check .
.venv/bin/ruff format --check .
.venv/bin/python benchmarks/smoke_sandbox.py   # sandbox end to end, no LLM, ~5s
```

Use `python -m pytest` from the venv rather than bare `pytest`. If conda's `base`
environment is active, bare `pytest` can resolve to conda's Python and fail with
`ModuleNotFoundError`.

CI runs all four of these on Python 3.12 for every pull request and every push to `main`.

The `main` branch is protected:
- Direct pushes are blocked; all changes must come through a pull request.
- At least one approval is required before merging.
- CI status checks (`lint-and-test`) must pass.

### Evals

`benchmarks/` measures the live agent against datasets with known right answers:

```bash
.venv/bin/python -m benchmarks.evals        # print the no-LLM baselines (no API key needed)
.venv/bin/python -m benchmarks.run_agent    # run the agent on every dataset (needs .env key)
.venv/bin/python -m benchmarks.run_agent --datasets grouped_synthetic --repeats 3
```

Each run appends one row to `artifacts/benchmarks/results.jsonl` (and `results.csv`):

- **Decisions** against the dataset's answer key: target, problem type, metric, CV
  strategy, group/time column, group column dropped, at least 2 model families.
- **Outcome**: the agent's score minus the no-LLM baseline (four model families plus a
  blend on the correct CV). It is left empty when the agent picked the wrong CV, because
  a leaky split inflates the score.
- **Cost**: LLM calls, tokens, wall time and rejected tool calls.

| Dataset | Tests | No-LLM baseline (ROC AUC) |
|---|---|---|
| `breast_cancer` | standard binary task | 0.9955 |
| `grouped_synthetic` | several visits per patient: needs `group_kfold` on `patient_id` | 0.8794 |

### Project layout

```
src/agent/          graph, nodes, prompts, state models
src/llm/            LiteLLM gateway and per-role router
src/mcp_client/     sandbox gateways (in-process and HTTP), stage-scoped tool binding
src/observability/  tracer (traces.jsonl + Langfuse)
src/tui/            Textual TUI
src/cli.py          kaggle-agent entry point
sandbox_server/     FastMCP server with the 18 ML tools
configs/            per-role model routing
docs/adr/           architecture decision records
benchmarks/         smoke benchmark and agent evals (datasets, scoring, runner)
tests/              unit (sandbox) and integration (graph, TUI) tests
```

## Status

Milestones 0 to 2 of [`coding_plan.md`](coding_plan.md) are built and tested: scaffold,
deterministic sandbox with leakage tests, and the agent core. Milestone 3 (live runs on
benchmark datasets) is next. Kaggle API submission and cloud hosting are deferred until V1
is validated.

## License

Licensed under the [Apache License 2.0](LICENSE). Copyright 2026 Rahul V and Aniruddha H D;
see [NOTICE](NOTICE). Contributions are accepted under the same licence.
