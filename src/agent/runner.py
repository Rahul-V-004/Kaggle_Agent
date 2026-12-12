"""Async AgentRunner orchestrating dataset registration, LangGraph execution, and HITL resume."""

from __future__ import annotations

import uuid
from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal

from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from pydantic import BaseModel, Field

from sandbox_server.models import CVContract, RecipeSummary
from src.agent.graph import build_agent_graph
from src.agent.state import AgentBudget, AgentState, ProblemSpec
from src.llm.client import LLMGateway, LLMResult
from src.mcp_client.sandbox_client import SandboxGateway
from src.observability.tracer import AgentTracer


class RunnerEvent(BaseModel):
    """Structured event emitted by AgentRunner for Textual TUI or headless CLI."""

    kind: Literal[
        "run_started",
        "node_start",
        "node_end",
        "llm_call",
        "tool_call",
        "approval_required",
        "run_completed",
        "run_failed",
    ]
    node_name: str | None = None
    data: dict[str, Any] = Field(default_factory=dict)


class AgentRunner:
    """High-level controller running the LangGraph ML workflow with HITL support."""

    def __init__(
        self,
        *,
        llm: LLMGateway,
        sandbox: SandboxGateway,
        tracer: AgentTracer,
        checkpoint_db_path: str | Path | None = None,
        on_event: Callable[[RunnerEvent], None] | None = None,
    ) -> None:
        self.llm = llm
        self.sandbox = sandbox
        self.tracer = tracer
        self.checkpoint_db_path = Path(checkpoint_db_path) if checkpoint_db_path else None
        self.on_event = on_event

        self._graph: Any = None
        self._thread_config: dict[str, Any] = {}
        self._dataset_columns: list[str] = []
        self._cp_cm: Any = None

    def _emit(
        self, kind: Any, node_name: str | None = None, data: dict[str, Any] | None = None
    ) -> None:
        if self.on_event:
            self.on_event(RunnerEvent(kind=kind, node_name=node_name, data=data or {}))

    def make_llm_callback(self) -> Callable[[str, LLMResult], None]:
        def _cb(node: str, res: LLMResult) -> None:
            self._emit(
                "llm_call",
                node_name=node,
                data={
                    "model": res.model,
                    "input_tokens": res.input_tokens,
                    "output_tokens": res.output_tokens,
                    "latency_ms": res.latency_ms,
                },
            )

        return _cb

    def make_tool_callback(self) -> Callable[[str, str, dict[str, Any], bool], None]:
        def _cb(node: str, tool_name: str, payload: dict[str, Any], success: bool) -> None:
            self._emit(
                "tool_call",
                node_name=node,
                data={"tool_name": tool_name, "success": success, "payload": payload},
            )

        return _cb

    async def start(
        self,
        *,
        user_prompt: str,
        train_path: str,
        test_path: str | None = None,
        approval_mode: Literal["auto", "review"] = "auto",
        max_iterations: int = 6,
        run_id: str | None = None,
    ) -> tuple[AgentState, bool]:
        """Start a run. Returns (current_state, awaiting_approval)."""
        rid = run_id or self.tracer.run_id or f"run_{uuid.uuid4().hex[:8]}"
        reg = await self.sandbox.register_dataset(train_path=train_path, test_path=test_path)
        self._dataset_columns = reg.columns

        self.tracer.log_run_start(
            {
                "run_id": rid,
                "dataset_id": reg.dataset_id,
                "train_path": reg.train_path,
                "test_path": reg.test_path,
                "approval_mode": approval_mode,
            }
        )
        self._emit(
            "run_started",
            data={"run_id": rid, "dataset_id": reg.dataset_id, "approval_mode": approval_mode},
        )

        checkpointer: Any = None
        if self.checkpoint_db_path is not None:
            self.checkpoint_db_path.parent.mkdir(parents=True, exist_ok=True)
            self._cp_cm = AsyncSqliteSaver.from_conn_string(str(self.checkpoint_db_path))
            checkpointer = await self._cp_cm.__aenter__()

        def _on_node(node: str, phase: str, data: dict[str, Any]) -> None:
            self._emit("node_start" if phase == "start" else "node_end", node_name=node, data=data)

        self._graph = build_agent_graph(
            llm=self.llm,
            sandbox=self.sandbox,
            tracer=self.tracer,
            dataset_columns=reg.columns,
            approval_mode=approval_mode,
            checkpointer=checkpointer,
            on_node_event=_on_node,
        )
        self._thread_config = {"configurable": {"thread_id": rid}}

        initial_state = AgentState(
            run_id=rid,
            problem_spec=ProblemSpec(
                run_id=rid,
                user_prompt=user_prompt,
                train_path=reg.train_path,
                test_path=reg.test_path,
                dataset_id=reg.dataset_id,
                approval_mode=approval_mode,
                target_col="unknown",
            ),
            budget=AgentBudget(max_iterations=max_iterations),
        )

        return await self._invoke_and_check(initial_state)

    async def resume_after_review(
        self,
        override: dict[str, Any] | None = None,
    ) -> tuple[AgentState, bool]:
        """Resume a paused review-mode run with optional CVContract overrides."""
        assert self._graph is not None
        if override:
            snapshot = await self._graph.aget_state(self._thread_config)
            cur_state = AgentState.model_validate(snapshot.values)
            assert cur_state.cv_contract is not None
            old = cur_state.cv_contract

            args = {
                "dataset_id": old.dataset_id,
                "target_col": override.get("target_col", old.target_col),
                "problem_type": override.get("problem_type", old.problem_type),
                "metric": override.get("metric", old.metric),
                "cv_strategy": override.get("cv_strategy", old.cv_strategy),
                "n_splits": int(override.get("n_splits", old.n_splits)),
                "group_col": override.get("group_col", old.group_col),
                "time_col": override.get("time_col", old.time_col),
                "drop_cols": override.get("drop_cols", old.dropped_cols),
                "seed": old.seed,
            }
            raw_contract = await self.sandbox.call_tool(
                "cv_review_override", "lock_cv_strategy", args
            )
            new_contract = CVContract.model_validate(raw_contract)
            feature_cols = [
                c
                for c in self._dataset_columns
                if c != new_contract.target_col and c not in new_contract.dropped_cols
            ]
            recipes = dict(cur_state.recipes)
            recipes[new_contract.baseline_recipe_id] = RecipeSummary(
                recipe_id=new_contract.baseline_recipe_id,
                dataset_id=new_contract.dataset_id,
                parent_recipe_id=None,
                steps=[],
                output_columns=feature_cols,
            )
            await self._graph.aupdate_state(
                self._thread_config,
                {"cv_contract": new_contract, "recipes": recipes, "cv_override": override},
            )

        return await self._invoke_and_check(None)

    async def _invoke_and_check(self, input_state: AgentState | None) -> tuple[AgentState, bool]:
        try:
            raw_out = await self._graph.ainvoke(input_state, config=self._thread_config)
            snapshot = await self._graph.aget_state(self._thread_config)
            final_state = AgentState.model_validate(raw_out)
            awaiting = bool(snapshot.next)
            if awaiting:
                self._emit(
                    "approval_required",
                    node_name="lock_cv_contract",
                    data={
                        "cv_contract": (
                            final_state.cv_contract.model_dump(mode="json")
                            if final_state.cv_contract
                            else {}
                        ),
                        "eda_findings": (
                            final_state.eda_report.key_findings if final_state.eda_report else []
                        ),
                    },
                )
            else:
                self.tracer.log_run_end(
                    {
                        "best_experiment_id": final_state.best_experiment_id,
                        "best_score": final_state.best_score,
                        "report_path": final_state.report_path,
                        "total_tokens": final_state.budget.total_tokens_used,
                    }
                )
                self._emit(
                    "run_completed",
                    data={
                        "best_score": final_state.best_score,
                        "report_path": final_state.report_path,
                    },
                )
            return final_state, awaiting
        except Exception as exc:
            self._emit("run_failed", data={"error": str(exc)})
            raise

    async def close(self) -> None:
        if self._cp_cm is not None:
            await self._cp_cm.__aexit__(None, None, None)
            self._cp_cm = None
