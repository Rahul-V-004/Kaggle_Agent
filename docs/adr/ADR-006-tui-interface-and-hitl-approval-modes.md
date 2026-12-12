# ADR-006: Terminal UI (Textual) and Explicit Approval Modes (`auto` vs `review`)

**Status:** Accepted  
**Date:** 2026-12-12  
**Supersedes / Refines:** `architecture.md` §1, §2, §8 and `coding_plan.md`

---

## Context

In V1, we deferred FastAPI and a React/Next.js browser frontend to Phase 2 so we can focus on building and testing the autonomous ML agent first. However, a plain linear stdout CLI is hard to follow during multi-iteration ML runs (8+ iterations, live tool calls, CV progression, token budgets), and running autonomously without a checkpoint risks burning iterations on a misdetected `metric` or `CVContract`.

## Options Considered

1. **Plain Stdout CLI:**
   - *Pros:* Minimal code.
   - *Cons:* Hard to read concurrent node progress, experiment tables, and live tool logs; clunky for reviewing/editing a `CVContract` mid-run.
2. **Thin Browser UI (Streamlit):**
   - *Pros:* Familiar web widgets.
   - *Cons:* Adds a browser server + prototype UI state model early; unnecessary when developer dashboards already exist in Langfuse (`:3000`) and MLflow (`:5000`).
3. **Async TUI (`Textual` + `Rich`) + Headless CLI Flag + `--approval` Mode (Chosen):**
   - *Pros:* Runs directly in the terminal with multi-pane live dashboards (LangGraph stage pipeline, CV leaderboard, recipe diff, token/tool stream), shares `asyncio` cleanly with LangGraph and Streamable HTTP MCP, and provides a native modal/prompt to inspect and approve or override `CVContract` in `review` mode. Keeping a `--headless` CLI flag supports automated benchmarks and CI tests.
   - *Cons:* Requires a small TUI presentation layer over the core `AgentRunner` event stream.

## Decision

1. **V1 User Interface:** Build a **Textual TUI** (`src/tui/`) subscribed to structured runner events from the core LangGraph engine, alongside a `--headless` CLI mode (`src/cli.py`) for scripted runs.
2. **HITL Approval Modes (`--approval auto | review`):**
   - **`--approval auto`** *(default for automated benchmarks)*: Runs end-to-end without pausing.
   - **`--approval review`**: Uses LangGraph checkpointing (`interrupt_before=["baseline"]`, i.e., immediately after `lock_cv_contract`) to pause and present the `EDAReport` summary and locked `CVContract` (`problem_type`, `metric`, `cv_strategy`, `group_col`, `time_col`, `dropped_cols`). The user can **Approve** or **Override** before `baseline` and iterative experiments execute.
3. **Phase 2 Compatibility:** Because the TUI consumes an event stream from `AgentRunner` rather than embedding graph logic, FastAPI + React/Next.js can consume the exact same runner events in Phase 2.

## Consequences

- **Positive:** Great terminal UX for live monitoring and safe human oversight of CV/leakage contracts; zero browser/frontend build overhead in V1.
- **Negative:** No browser file-upload UI in V1 (datasets are passed via local path in `/datasets`).
