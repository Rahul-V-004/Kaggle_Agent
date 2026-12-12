# ADR-005: LiteLLM Gateway with NVIDIA Build and Per-Node Model Routing

**Status:** Accepted  
**Date:** 2026-12-12  
**Supersedes / Refines:** `Plan_Draft.md` Section 7

---

## Context

Different LangGraph nodes have different reasoning and cost profiles:
- `plan_and_fe` and `reflect_and_decide` benefit from strong reasoning and structured tool-calling models.
- `problem_intake` and `repair` perform narrower schema extraction or tactical argument fixing.

Additionally, the primary development LLM provider is **NVIDIA Build** (NIM endpoints), with a requirement to swap models easily via configuration without changing application code.

## Options Considered

1. **Direct Provider SDKs (e.g., `openai` client hardcoded to NVIDIA Build):**
   - *Pros:* Fewer dependencies.
   - *Cons:* Hard to switch later to Gemini, Anthropic, OpenAI, or local Ollama without code changes.
2. **LiteLLM Gateway + Config-Driven Per-Node Routing (Chosen):**
   - *Pros:* Single unified interface across NVIDIA Build (`nvidia_nim/...` or OpenAI-compatible base URL), Gemini, Anthropic, OpenAI, and Ollama; native callback integration for Langfuse token/latency tracking; supports per-node model aliases and fallback models in YAML/env config.
   - *Cons:* Slight wrapper layer to test for tool-calling edge cases across different open-weights models.

## Decision

1. All LLM calls in the agent will route through a thin `LLMClient` built on **LiteLLM** with **Pydantic structured outputs / tool-calling validation**.
2. Default development configuration targets **NVIDIA Build** via API key + configurable model profiles mapped by node role (`intake_model`, `eda_model`, `planner_model`, `repair_model`, `reflector_model`).
3. Every LiteLLM call emits token, latency, prompt-version, and node metadata to Langfuse and the local JSONL trace log.

## Consequences

- **Positive:** Zero code changes needed to benchmark or swap models on NVIDIA Build or switch providers later; centralized token/cost accounting per node.
- **Negative:** Must verify structured JSON/tool-calling reliability when swapping between different open-weights models (mitigated by flat Pydantic tool schemas per ADR-002 and Pydantic retry validation).
