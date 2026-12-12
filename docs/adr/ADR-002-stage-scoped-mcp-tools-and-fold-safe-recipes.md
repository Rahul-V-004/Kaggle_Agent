# ADR-002: Stage-Scoped Atomic MCP Tools with Fold-Safe Pipeline Recipes

**Status:** Accepted  
**Date:** 2026-12-12  
**Supersedes / Refines:** `Plan_Draft.md` Sections 2.1, 4.5, 4.6

---

## Context

`Plan_Draft.md` establishes the core principle: *"LLM for reasoning, deterministic tools for execution."* Two implementation questions emerged when designing how the LLM actually builds preprocessing and feature engineering pipelines:

1. **Execution Format:** Should the LLM output one monolithic JSON experiment spec, write raw free-form Python training scripts, or invoke structured tools?
2. **Tool Granularity & Leakage:** If the LLM invokes preprocessing/FE tools via Model Context Protocol (MCP), mutating a shared dataframe in-place before CV splitting causes train/validation data leakage and breaks `test.csv` consistency. Additionally, exposing dozens of tools simultaneously degrades LLM tool-calling accuracy.

## Options Considered

1. **Monolithic Static JSON Spec:**
   - *Pros:* Zero syntax errors.
   - *Cons:* Too rigid for Kaggle-style domain feature engineering (group aggregations, domain ratios, lag/rolling windows); reduces the agent to a slow AutoML wrapper.
2. **Free-Form Python Script Synthesis:**
   - *Pros:* Unlimited flexibility.
   - *Cons:* High failure rate on boilerplate, frequent silent CV/leakage bugs, hard to compare runs apples-to-apples.
3. **4 Coarse-Grained Multiplexed Tools (`inspect`, `fe`, `train`, `diagnose` with generic `params: dict`):**
   - *Pros:* Very few top-level tool names.
   - *Cons:* Generic `dict` parameters lose strict per-action JSON Schema validation, increasing hallucinated argument names across open-weights/LiteLLM models.
4. **Stage-Scoped Atomic MCP Tools + Fold-Safe Recipe Engine (Chosen):**
   - *Pros:* Every tool has a flat, Pydantic-validated schema (`columns`, `strategy`, `windows`). Because LangGraph binds only the tools relevant to the current node (`4` in EDA, `9` in Plan/FE, `3` in Execute, `1` in Lock CV, `1` in Ensemble), the LLM sees a small focused toolset per call.
   - *Cons:* Requires building explicit new MCP tools when monitoring reveals missing FE patterns (intentional iterative workflow).

## Decision

1. **MCP Execution Layer:** All data inspection, recipe construction, CV locking, training, HPO, error inspection, and OOF blending are exposed as **18 atomic, Pydantic-typed MCP tools** inside the isolated execution container.
2. **Stage-Scoped Tool Binding:** LangGraph nodes bind only the subset of MCP tools required for their stage.
3. **Fold-Safe Recipe Model:**
   - Read-only inspection tools never mutate datasets.
   - Preprocessing and FE tools append ordered, deterministic steps to a versioned `Recipe` (creating `recipe_v1`, `recipe_v2`, etc. from a chosen `base_recipe_id`) and return a schema diff + 5-row preview.
   - Stateful transforms (`impute`, `scale`, `target_encode`, `groupby_agg` where needed) **fit strictly on each training fold** inside `run_cv_experiment` and transform validation folds and `test.csv` identically.

## Consequences

- **Positive:** Structural prevention of preprocessing leakage; clean rollback by branching from any prior `recipe_id`; easy extensibility ("monitor traces -> build missing MCP tool -> hand over to agent"); test-set parity validated on every run.
- **Negative:** If a dataset needs an unsupported exotic transform, the agent cannot invent arbitrary Python code in V1 until we add a corresponding MCP tool (or a constrained sandboxed transform tool in a future ADR).
