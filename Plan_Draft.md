# Autonomous ML Research Agent
## Project Architecture & Technical Decision Document

**Version:** 1.0  
**Status:** Architecture planning  
**Repository:** Public GitHub repository  
**Primary objective:** Build an autonomous AI agent capable of understanding ML problems, planning experiments, executing machine learning workflows, evaluating results, and improving its approach through measurable feedback.

---

# 1. Project Vision

Build a production-oriented autonomous ML research platform.

The system should be able to:

1. Understand a machine learning problem and its objectives.
2. Inspect and understand datasets.
3. Research suitable ML approaches.
4. Develop an experiment strategy.
5. Execute preprocessing and feature engineering.
6. Select appropriate ML algorithms.
7. Run experiments and hyperparameter optimization.
8. Evaluate and compare model performance.
9. Reflect on previous experiments and identify improvements.
10. Generate a final report containing results, metrics, and artifacts.

Kaggle competitions will be the initial use case and benchmark.

The architecture should eventually support other ML problem types without requiring a complete redesign.

## Current Scope

Included:
- Agent development.
- ML workflow automation.
- Agent reasoning and orchestration.
- Experiment execution.
- Memory and knowledge management.
- Prompt management.
- AI observability.
- Experiment tracking.
- Backend development.
- Deployment and CI/CD.

Explicitly excluded from the current development scope:
- Kaggle API integration.
- Kaggle submission limits.
- Automated competition submission.
- Competition-specific operational restrictions.

---

# 2. Core Engineering Principles

These principles will guide the implementation.

### 2.1 LLM for reasoning, deterministic tools for execution

The LLM should handle:
- Understanding requirements.
- Planning experiments.
- Selecting suitable approaches.
- Interpreting experiment results.
- Suggesting improvements.
- Coordinating workflow execution.

Deterministic libraries should handle:
- Data processing.
- Feature engineering.
- Model training.
- Hyperparameter optimization.
- Evaluation metrics.
- Validation.
- Artifact generation.

The LLM should not independently reinvent standard ML functionality.

### 2.2 Avoid unnecessary multi-agent complexity

We should not create multiple agents simply because multi-agent systems are popular.

Start with a controlled LangGraph workflow and introduce specialized agents only when independent reasoning provides measurable value.

### 2.3 Reproducibility

Every experiment should be reproducible.

Record:
- Dataset version.
- Code version.
- Prompt version.
- LLM model.
- Experiment configuration.
- Random seed.
- Evaluation strategy.
- Results.
- Generated artifacts.

### 2.4 Measurable improvement

The agent should not assume that reflection or self-improvement works.

Every improvement must be evaluated against previous results.

### 2.5 Modular architecture

LLM providers, prompts, ML algorithms, execution environments, and storage services should be replaceable without rewriting the entire application.

---

# 3. Technology Stack

The following stack has been agreed upon as our starting point.

| Component | Technology | Responsibility |
|---|---|---|
| Agent orchestration | LangGraph | Workflow and agent state |
| LLM gateway | LiteLLM | Unified LLM API and routing |
| Prompt management | Langfuse | Prompt versioning and management |
| AI observability | Langfuse | LLM traces and evaluation |
| System observability | OpenTelemetry | Distributed tracing and telemetry |
| Experiment tracking | MLflow | ML experiments and artifacts |
| Hyperparameter optimization | Optuna | Automated parameter search |
| Backend API | FastAPI | Application APIs |
| Primary database | PostgreSQL | Application data and metadata |
| Vector database | Qdrant | Future semantic memory |
| Execution isolation | Docker | Isolated Python execution |
| CI/CD | GitHub Actions | Testing and automation |
| ML libraries | scikit-learn, CatBoost, LightGBM | Deterministic ML execution |

Additional libraries under consideration:
- Pandas.
- DuckDB.
- XGBoost.
- AutoGluon.
- Featuretools.

These will be selected according to actual requirements.

### Important architectural distinction

Langfuse and MLflow serve different purposes:

- Langfuse: LLM prompts, traces, tokens, costs, latency and evaluations.
- MLflow: ML experiment parameters, metrics, models and artifacts.

They complement each other rather than replace each other.

---

# 4. Agent Architecture

## Proposed workflow

The initial design uses one LangGraph workflow containing specialized nodes.

### 4.1 Problem Intake

Responsibilities:
- Understand the ML problem.
- Identify the target variable.
- Understand the evaluation metric.
- Identify the dataset structure.
- Identify constraints.

### 4.2 Planner

Responsibilities:
- Understand the overall problem.
- Create an experiment plan.
- Decide which tools to invoke.
- Define the sequence of operations.

This component uses LLM reasoning.

### 4.3 Data Profiler

Responsibilities:
- Inspect dataset schema.
- Identify missing values.
- Detect categorical and numerical columns.
- Identify possible data leakage.
- Generate statistical summaries.

Primarily deterministic execution.

### 4.4 Research / Strategy

Responsibilities:
- Identify suitable algorithms.
- Suggest preprocessing strategies.
- Recommend feature engineering approaches.
- Consider similar previous experiments.

LLM-assisted reasoning.

### 4.5 Experiment Designer

Responsibilities:
- Convert the strategy into an executable experiment configuration.
- Select preprocessing pipelines.
- Define candidate algorithms.
- Define hyperparameter search spaces.

### 4.6 Execution Engine

Responsibilities:
- Execute Python code in an isolated environment.
- Run preprocessing pipelines.
- Train models.
- Execute Optuna optimization.
- Store generated artifacts.

Deterministic execution.

### 4.7 Evaluator

Responsibilities:
- Evaluate model performance.
- Compare experiments.
- Check for data leakage.
- Detect suspicious validation results.
- Identify whether improvements are statistically meaningful where appropriate.

### 4.8 Reflection and Decision

Responsibilities:
- Analyze previous experiments.
- Identify weaknesses.
- Suggest the next experiment.
- Decide whether another iteration is justified.
- Stop when the budget or stopping criteria are reached.

### 4.9 Final Report

Responsibilities:
- Present the best model.
- Summarize the experiment history.
- Report evaluation metrics.
- Include important decisions.
- Provide model and preprocessing artifacts.

## Architecture principle

The above components are initially workflow nodes, not necessarily separate autonomous LLM agents.

We will decide which components deserve independent agents during the detailed architecture discussion.

---

# 5. Execution Architecture

The execution engine must be separated from the reasoning layer.

The LLM should never execute arbitrary generated Python directly on the application host.

Proposed execution lifecycle:

1. Agent generates an experiment specification.
2. Specification is validated.
3. Execution service creates an isolated environment.
4. Required scripts and datasets are mounted.
5. Experiment executes.
6. Results and artifacts are collected.
7. Results are validated.
8. Execution environment is cleaned up.

Security requirements:
- CPU limits.
- RAM limits.
- Execution timeouts.
- Restricted filesystem access.
- Network restrictions.
- Dependency controls.
- Isolation between experiments.
- Protection of API keys and credentials.

Docker is the initial choice for execution isolation.

---

# 6. State Management and Memory

We need to distinguish between three types of information.

### 6.1 Workflow State

Temporary information required while a workflow is running.

Examples:
- Current task.
- Current execution step.
- Experiment configuration.
- Intermediate results.
- Current model.
- Retry count.
- Error information.

LangGraph state and checkpointing will manage workflow progression.

### 6.2 Long-Term Knowledge

Information worth reusing across different tasks.

Examples:
- Successful ML approaches.
- Previous experiment findings.
- Known preprocessing strategies.
- Common failure patterns.
- Useful feature engineering techniques.

PostgreSQL and eventually Qdrant can support this.

### 6.3 Experiment History

Historical records of experiments.

Examples:
- Model configurations.
- Validation scores.
- Hyperparameters.
- Execution duration.
- Dataset versions.
- Generated artifacts.

MLflow will manage ML experiment tracking.

Memory must be evidence-based. The agent should not treat every previous result as a universally successful strategy.

---

# 7. LLM Infrastructure

## LiteLLM

Use LiteLLM as the unified LLM gateway.

Objectives:
- Standardized API interface.
- Support multiple LLM providers.
- Model switching without application changes.
- Routing between models.
- Fallback providers.
- Cost tracking and budget controls.
- Centralized model configuration.

Potential providers:
- OpenAI.
- Anthropic.
- Google Gemini.
- DeepSeek.
- Mistral.
- Other compatible providers.

The application should communicate with the gateway rather than directly depending on individual providers.

## Model selection strategy

Different tasks may need different models.

For example:
- Planning: stronger reasoning model.
- Simple classification: smaller, cheaper model.
- Code review: coding-capable model.
- Result interpretation: cost-efficient model.

Model selection should be configurable rather than hardcoded.

---

# 8. Prompt Management

Langfuse will manage prompts and their versions.

Requirements:
- Separate prompts by responsibility.
- Version every important prompt.
- Track which prompt version produced each result.
- Evaluate prompt changes.
- Support rollback.
- Avoid embedding large prompts directly in Python files.

Prompt changes should be treated like code changes.

We should maintain a development workflow for testing prompts before promoting them to production.

Git should also retain the project configuration and relevant prompt definitions or deployment references for reproducibility.

---

# 9. AI Observability and Evaluation

Observability is a core part of this project, not an optional feature.

## Langfuse

Capture:
- LLM requests.
- Prompt versions.
- Model responses.
- Token consumption.
- Latency.
- Cost.
- Tool calls.
- Agent execution traces.
- Errors and retries.
- Evaluation results.

## OpenTelemetry

Capture:
- API latency.
- Worker execution time.
- Service-to-service traces.
- Resource utilization.
- Errors.
- Infrastructure telemetry.

## MLflow

Capture:
- Experiment parameters.
- Training metrics.
- Validation metrics.
- Model versions.
- Model artifacts.
- Dataset references.

## Evaluation metrics

Agent-level:
- Task completion rate.
- Tool execution success rate.
- Planning quality.
- Invalid action rate.
- Retry frequency.
- Cost per completed task.
- Time per completed task.

ML-level:
- Validation score.
- Cross-validation performance.
- Generalization performance.
- Training time.
- Inference time.
- Model complexity.

We should eventually develop a golden evaluation dataset containing known problems and expected outcomes to measure regressions in agent behavior.

---

# 10. Deployment Architecture

## Proposed application architecture

The API layer should not execute long-running ML experiments synchronously.

Proposed architecture:

Frontend / API Client  
↓  
FastAPI  
↓  
Background Job Queue  
↓  
LangGraph Worker  
↓  
Execution Service  
↓  
Isolated Python Containers

Supporting services:

- PostgreSQL: application records and metadata.
- MLflow: experiment tracking.
- Langfuse: LLM observability and prompt management.
- Artifact storage: datasets, models and generated outputs.
- LiteLLM: model access and routing.

Potential infrastructure components:
- Redis-backed job queue.
- MinIO or S3-compatible object storage.
- Docker Compose for initial deployment.

The exact queue and storage implementation remains to be finalized.

## Deployment requirements

- Long-running job support.
- Workflow checkpoint persistence.
- Recovery after worker crashes.
- Independent worker scaling.
- API authentication.
- Secure secret management.
- Health checks.
- Structured logging.
- Resource monitoring.

---

# 11. CI/CD and GitHub

The repository will be public.

GitHub Actions will be used for:
- Automated tests.
- Code quality checks.
- Formatting and linting.
- Docker image builds.
- Integration tests.
- Deployment automation.

GitHub Actions should not be used for long-running model training or expensive hyperparameter optimization.

Standard GitHub-hosted runners for public repositories are generally free, subject to GitHub's applicable usage policies.

---

# 12. Repository Design

Initial proposed structure:

```text
autonomous-ml-agent/
│
├── src/
│   ├── api/
│   ├── agents/
│   ├── graphs/
│   ├── state/
│   ├── tools/
│   ├── execution/
│   ├── memory/
│   ├── llm/
│   ├── evaluation/
│   └── services/
│
├── prompts/
│
├── configs/
│
├── experiments/
│
├── datasets/
│
├── artifacts/
│
├── tests/
│   ├── unit/
│   ├── integration/
│   └── evaluation/
│
├── deployment/
│   ├── docker/
│   └── compose/
│
├── scripts/
│
├── docs/
│
├── .github/
│   └── workflows/
│
├── pyproject.toml
├── docker-compose.yml
├── Makefile
├── .env.example
└── README.md
```

This is a starting proposal, not the final folder structure.

Generated datasets, model artifacts, secrets and experiment outputs should not be committed directly to Git.

---

# 13. Important Risks and Engineering Considerations

1. Avoid unnecessary multi-agent communication.
2. Prevent data leakage during model evaluation.
3. Ensure reproducibility of experiments.
4. Isolate generated code execution.
5. Prevent prompt injection through untrusted datasets and external content.
6. Control LLM costs and experiment budgets.
7. Implement workflow checkpointing and recovery.
8. Avoid duplicate experiment execution after retries.
9. Track prompt and model versions.
10. Establish automated evaluation before introducing self-improvement.
11. Keep application state separate from ML artifacts.
12. Avoid infrastructure complexity before there is a real requirement.

---

# 14. Architecture Decisions: Current Status

## Agreed decisions

- Public GitHub repository.
- LangGraph as the orchestration framework.
- LiteLLM as the LLM gateway.
- Langfuse for prompt management and LLM observability.
- OpenTelemetry for system observability.
- MLflow for experiment tracking.
- Optuna for hyperparameter optimization.
- FastAPI for the backend.
- PostgreSQL as the primary database.
- Qdrant as a future vector memory component.
- Docker for execution isolation.
- GitHub Actions for CI/CD.
- LLM reasoning with deterministic ML execution.

## Proposed but not yet finalized

- Exact number of LLM agents.
- LangGraph graph topology.
- Shared state schema.
- Memory architecture.
- Background job queue.
- Artifact storage implementation.
- Model selection and routing policies.
- Frontend technology.
- Deployment infrastructure.
- Authentication and user management.

## Explicitly deferred

- Kaggle API integration.
- Automated competition submissions.
- Submission limits.
- Hermes Agent integration.
- Advanced multi-agent delegation.
- Vector memory implementation until a concrete retrieval requirement exists.

---

# 15. Development Roadmap

We will finalize the architecture in the following order:

| Stage | Topic | Expected outcome |
|---|---|---|
| 1 | Agent architecture | Agent responsibilities and graph topology |
| 2 | State management | Shared state, checkpoints and persistence |
| 3 | Tool architecture | Tool interfaces and execution contracts |
| 4 | Memory | Short-term and long-term memory |
| 5 | LLM infrastructure | Model routing, fallbacks and token budgets |
| 6 | Evaluation | Agent evaluation and ML evaluation |
| 7 | Observability | Traces, metrics and dashboards |
| 8 | Deployment | Services, workers and infrastructure |
| 9 | Repository | Final structure and implementation plan |
| 10 | Implementation | Build, test and deploy incrementally |

---

# 16. Definition of Success

The first meaningful version should demonstrate that:

- A user can provide an ML problem.
- The agent can understand the problem and create a plan.
- It can inspect a dataset.
- It can select and execute appropriate ML workflows.
- It can run multiple experiments.
- It can evaluate and compare models.
- It can use previous experiment results to plan improvements.
- It can persist its progress and recover from failures.
- Every important LLM interaction and experiment is traceable.
- The application can run through a deployed API.
- Results can be reproduced from recorded configurations and artifacts.

**Final engineering principle:**

We are not trying to build an LLM that knows how to solve every ML problem.

We are building an engineering system that uses LLM reasoning, deterministic ML tools, controlled execution, measurable evaluation, and persistent knowledge to solve ML problems reliably.

The priority is reliability, reproducibility, maintainability and measurable performance—not the number of agents or technologies used.