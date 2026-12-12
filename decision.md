# Architecture Evolution & Decision Log

This document records **how we got from the initial draft ([Plan_Draft.md](./Plan_Draft.md)) to the current V1 architecture ([architecture.md](./architecture.md))**, why each key decision was made, and which alternatives were rejected.

> **Document Boundaries:**
> - [Plan_Draft.md](./Plan_Draft.md) — Frozen V1.0 initial vision and principles (kept intact as historical baseline).
> - [architecture.md](./architecture.md) — Current living V1 architecture specification (schemas, graph, MCP contracts, Docker stack).
> - `decision.md` *(this file)* — Narrative journey and decision index.
> - [docs/adr/](./docs/adr/) — Atomic Architecture Decision Records (`ADR-001` to `ADR-006`) capturing detailed trade-offs.

---

## 1. Starting Point (`Plan_Draft.md` Baseline)

The initial draft established strong foundational engineering principles that remain unchanged:
- **LLM for reasoning, deterministic tools for execution** (`Plan_Draft.md` §2.1).
- **Avoid unnecessary multi-agent complexity**—start with one controlled LangGraph workflow (§2.2).
- **Reproducibility & measurable improvement**—every hypothesis must be evaluated against locked prior results (§2.3, §2.4).
- **Dual tracking separation**—Langfuse for LLM traces/prompts vs. MLflow for ML metrics/artifacts (§3).
- **Explicit deferral of Kaggle API & submissions** until the autonomous ML agent itself is reliable (§1, §14).

However, reviewing `Plan_Draft.md` revealed **five major design tensions** that needed resolution before writing code:

1. **Modality Ambiguity:** The library list implied tabular ML, while the vision covered general Kaggle competitions (which include Vision, NLP, and Time-Series).
2. **Rigid JSON Configs vs. Creative Feature Engineering:** Pure JSON experiment configs limit domain feature engineering, while unconstrained Python generation risks silent leakage and syntax errors.
3. **Late Leakage Checks:** `Evaluator` checked for leakage *after* model training rather than locking the CV split contract *before* Experiment 1.
4. **Missing Operational Loops:** No explicit baseline-first gate, tactical error-repair loop, or OOF ensembling phase.
5. **Infra-First vs. Agent-First Tension:** Sections 3 & 10 listed 12+ production services (FastAPI, Redis, Postgres, MinIO, Qdrant, OTel, GitHub Actions) alongside a 10-stage waterfall roadmap, conflicting with Risk #12 (*"Avoid infrastructure complexity before there is a real requirement"*).

---

## 2. Chronological Decision Journey

### Decision 1: Scope V1 to Tabular & Time-Series / Grouped Tabular
- **Trigger:** Evaluating hardware, data loaders, and library dependencies across Kaggle modalities.
- **Change from `Plan_Draft.md`:** Explicitly scoped V1 to **Standard Tabular** and **Time-Series / Grouped Tabular** (CSV/Parquet) instead of general multi-modal ML.
- **Why:** Runs fast on local CPU Docker containers, avoids GPU/CUDA image bloat, and lets us nail grouped/temporal validation before tackling Vision/NLP in V2.
- **Record:** [ADR-001](./docs/adr/ADR-001-v1-tabular-modality-scope.md)

### Decision 2: Stage-Scoped Atomic MCP Tools + Fold-Safe Recipes (Pydantic-Typed)
- **Trigger:** Determining how the LLM should actually inspect data, engineer features, and run training without mutating dataframes into data leakage.
- **Alternatives Considered & Rejected:**
  - *Pure static JSON config:* Too rigid; reduces the agent to a slow AutoML wrapper.
  - *Raw Python training scripts per run:* High syntax failure rate and frequent CV leakage bugs.
  - *4 multiplexed facade tools (`inspect`, `fe`, `train`, `diagnose` with generic `params: dict`):* Rejected because generic `dict` schemas weaken Pydantic/JSON Schema validation and cause LLM argument-name hallucinations.
- **Decision:** Expose **18 atomic, flat-schema Pydantic MCP tools** inside Docker, but bind **only 1–9 relevant tools per LangGraph node** (e.g., 4 in EDA, 9 in Plan/FE). Preprocessing/FE tools append steps to a **versioned Recipe** (returning a preview + schema diff) rather than mutating global data; `run_cv_experiment` executes stateful transforms strictly inside each training fold.
- **Why:** Combines low per-step tool clutter with rock-solid argument validation, structural leakage prevention, and easy extensibility (*observe trace → build missing MCP tool → hand over to agent*).
- **Record:** [ADR-002](./docs/adr/ADR-002-stage-scoped-mcp-tools-and-fold-safe-recipes.md)

### Decision 3: 9-Node LangGraph Macro Guardrails + Early CV Lock + Tactical Repair
- **Trigger:** Clarifying what each workflow node owns (specifically whether `Problem Intake` alone decides classification vs. regression) and preventing unconstrained ReAct loops from invalidating CV comparisons.
- **Change from `Plan_Draft.md`:**
  - Refined `Problem Intake` to extract stated hints and leave ambiguous `problem_type`/`metric` tentative until `EDA` inspects actual target distributions.
  - Moved leakage prevention and split definition **upfront** into a dedicated `Lock CV Contract` node *before* any model runs.
  - Added mandatory `Baseline` (`recipe_v0_raw`), a tight `Repair` loop (max 2 retries) separate from strategic `Reflect & Decide`, and an `Ensemble & Final Report` node using saved OOF predictions.
- **Why:** Guarantees apples-to-apples CV comparisons, isolates per-node prompts/context/tools for easy debugging (e.g., improving EDA independently), and saves tokens on minor recipe errors.
- **Record:** [ADR-003](./docs/adr/ADR-003-langgraph-macro-guardrails-and-repair-loop.md)

### Decision 4: Agent-First Build with Local Docker Execution & Day-1 Observability
- **Trigger:** Balancing the priority of *"build the AI agents first, Kaggle API later"* against the requirement to *"track tokens, tool calls, and prompts from Day 1 in a local Docker stack."*
- **Change from `Plan_Draft.md`:**
  - Deferred FastAPI, Redis, MinIO/S3, Qdrant, and OpenTelemetry collector setup to Phase 2.
  - Locked a **3-part local Docker Compose stack** from Day 0 (once planning & initial code are ready): persistent `ml-sandbox` (FastMCP Streamable HTTP), `mlflow`, and lightweight `langfuse` (+ Postgres), backed by a dual local `traces.jsonl` writer.
  - Replaced the 9-stage paper-only waterfall with locking core architecture/contracts (`architecture.md`) first, then building a runnable vertical slice.
- **Why:** Gives full Day-1 visibility into tokens, prompts, and MCP tool calls and true Docker execution isolation without weeks of premature backend API plumbing.
- **Record:** [ADR-004](./docs/adr/ADR-004-local-docker-execution-and-observability-stack.md)

### Decision 5: LiteLLM Gateway with NVIDIA Build & Per-Node Model Routing
- **Trigger:** Supporting NVIDIA Build during initial development while preserving zero-code model switching across providers.
- **Decision:** Route all LLM calls through a config-driven `LLMClient` backed by **LiteLLM**, mapping models per node role (`intake`, `eda`, `planner`, `repair`, `reflector`) and emitting telemetry directly to Langfuse + local JSONL.
- **Record:** [ADR-005](./docs/adr/ADR-005-litellm-gateway-and-nvidia-build-routing.md)

### Decision 6: Terminal UI (Textual) & Explicit HITL Approval Modes (`auto` vs `review`)
- **Trigger:** Choosing the V1 user-facing interface without delaying agent work for a browser frontend, while protecting long runs from bad initial CV assumptions.
- **Decision:** Build an async **Textual TUI** (`src/tui/`) subscribed to `AgentRunner` events (plus a `--headless` CLI flag for scripts/CI), and add `--approval auto | review` using LangGraph's checkpoint interrupt right after `lock_cv_contract`.
- **Why:** Gives live multi-pane terminal visibility and interactive CV contract approval/override in V1 while keeping Phase 2 FastAPI + browser UI cleanly decoupled.
- **Record:** [ADR-006](./docs/adr/ADR-006-tui-interface-and-hitl-approval-modes.md)

---

## 3. Summary Comparison: Initial Draft vs. Current V1

| Area | `Plan_Draft.md` (Initial) | Current V1 Architecture |
|---|---|---|
| **Modality Scope** | General Kaggle (unspecified limits) | Standard Tabular + Time-Series / Grouped Tabular |
| **FE Mechanism** | Abstract "experiment specification" | 18 stage-scoped Pydantic MCP tools building fold-safe `Recipe` pipelines |
| **CV & Leakage** | Checked post-hoc in `Evaluator` | `Lock CV Contract` freezes folds & dropped leak cols *before* Baseline |
| **Error Recovery** | Generic retry/reflection | Dedicated `Repair` node (max 2 tactical retries) separate from `Reflect` |
| **Ensembling** | Not explicitly modeled in graph | Saved OOFs + `blend_oof_predictions` in final `Ensemble & Report` node |
| **Infra Pace** | FastAPI + Redis + Postgres + MinIO + OTel + Langfuse + MLflow | Agent TUI/CLI + Local Docker (`ml-sandbox`, `mlflow`, `langfuse`) + JSONL fallback |
| **User Interface** | Unspecified Frontend / API Client | Textual TUI (`--approval auto \| review`) + `--headless` CLI; browser UI deferred to Phase 2 |
| **LLM Provider** | Multi-provider conceptual list | LiteLLM configured for NVIDIA Build + per-node model routing |

---

## 4. Explicitly Deferred to Phase 2 / V2

- **Phase 2 (Platform & API):** FastAPI backend, Redis job queue, PostgreSQL application DB, Qdrant semantic memory, OpenTelemetry distributed tracing, CI/CD deployment pipelines.
- **Phase 3 (Kaggle Integration):** Kaggle API dataset fetch, submission quota/rules enforcement, automated competition submission.
- **V2 (Modalities & Tools):** GPU/PyTorch execution runners for Vision/NLP, constrained custom Python feature transform synthesis (if MCP tools prove insufficient during trace monitoring).
