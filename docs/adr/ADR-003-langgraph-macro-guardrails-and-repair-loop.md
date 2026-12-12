# ADR-003: LangGraph Macro Guardrails with Tactical Repair Loop

**Status:** Accepted  
**Date:** 2026-12-12  
**Supersedes / Refines:** `Plan_Draft.md` Section 4 & Section 13

---

## Context

In `Plan_Draft.md` Section 4, the proposed workflow moves through `Problem Intake -> Planner -> Data Profiler -> Strategy -> Experiment Designer -> Execution -> Evaluator -> Reflection -> Final Report`, with leakage checks placed inside `Evaluator` (after training).

When paired with LLM-driven MCP tool calls, two failure modes arise in pure unconstrained ReAct agent loops:
1. The LLM skips locking a proper CV split or changes CV splits mid-run, invalidating experiment comparisons.
2. Transient recipe/argument errors (e.g., typo in a column name or incompatible dtype) force a full strategic reflection turn or derail the experiment plan.

## Options Considered

1. **Single Unconstrained ReAct Agent Loop:**
   - *Pros:* Minimal graph boilerplate.
   - *Cons:* High risk of skipping baseline, altering CV splits, infinite loops, and poor debuggability across stages.
2. **Multi-Agent Swarm (Separate Planner, Coder, Critic Agents):**
   - *Pros:* Mirrors human team metaphors.
   - *Cons:* Violates `Plan_Draft.md` Principle 2.2 ("Avoid unnecessary multi-agent complexity"); adds message-passing overhead and latency.
3. **9-Node LangGraph Macro State Machine with Per-Node Context & Tactical Repair (Chosen):**
   - *Pros:* Enforces mandatory engineering gates (`EDA -> Lock CV Contract -> Baseline` before iterative experimentation), isolates prompts/context/tools per node for easy debugging, separates fast tactical `Repair` (max 2 retries) from strategic `Reflect & Decide`, and finishes with OOF ensembling.
   - *Cons:* Slightly more upfront state/edge modeling than a bare ReAct loop.

## Decision

Adopt a **9-node LangGraph workflow** with strict Pydantic `AgentState`:
1. `problem_intake` — Extracts `ProblemSpec`; leaves ambiguous `problem_type`/`metric` tentative for data confirmation.
2. `eda` — Runs read-only inspection MCP tools to produce `EDAReport`.
3. `lock_cv_contract` — Confirms task/metric and permanently freezes `CVContract` (split type, fold indices, seed, dropped/leakage cols) *before* any model runs.
4. `baseline` — Runs `recipe_v0_raw` + default LightGBM on locked CV to verify end-to-end execution and set the score floor.
5. `plan_and_fe` — Reviews history & errors, selects a `base_recipe_id`, builds a new `recipe_vN` via FE MCP tools, and proposes the next experiment.
6. `execute_experiment` — Runs CV training or Optuna HPO inside Docker and collects error slices/feature importances.
7. `repair` — Tactical fixer triggered on execution errors (max 2 retries per experiment) before falling back to `reflect_and_decide`.
8. `reflect_and_decide` — Compares new CV score against `best_score`, logs `lesson_learned`, and enforces budget/early-stop rules.
9. `ensemble_and_report` — Blends top diverse OOF predictions (kept only if CV improves) and produces the final report.

## Consequences

- **Positive:** Guaranteed apples-to-apples CV comparisons; per-node prompt & tool isolation makes debugging poor EDA or weak FE straightforward; checkpointing after every node supports crash recovery.
- **Negative:** Adding a new macro phase requires updating the graph edges and `AgentState` schema.
