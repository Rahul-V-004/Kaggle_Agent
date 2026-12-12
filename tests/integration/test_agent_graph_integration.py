"""End-to-end integration tests for the 9-node LangGraph workflow + FastMCP sandbox."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, TypeVar

import numpy as np
import pandas as pd
from pydantic import BaseModel

from sandbox_server.session import SandboxSessionManager
from src.agent.runner import AgentRunner
from src.agent.state import (
    CVContractDecision,
    EDAReport,
    IntakeDecision,
    PlanDecision,
    ReflectionDecision,
)
from src.llm.client import LLMResult, ToolCallRequest
from src.mcp_client.sandbox_client import InProcessSandboxGateway
from src.observability.tracer import AgentTracer

T = TypeVar("T", bound=BaseModel)


class ScriptedMockLLMGateway:
    """Deterministic LLMGateway mock that logs real traces to AgentTracer."""

    def __init__(self, tracer: AgentTracer, *, trigger_repair: bool = True) -> None:
        self.tracer = tracer
        self.trigger_repair = trigger_repair
        self.eda_turn = 0
        self.planner_calls = 0
        self.planner_tool_turn = 0
        self.reflect_calls = 0

    async def generate_structured(
        self,
        *,
        node_name: str,
        role: str,
        system_prompt: str,
        prompt_version: str,
        user_content: str,
        response_model: type[T],
    ) -> tuple[T, LLMResult]:
        if response_model is IntakeDecision:
            obj = IntakeDecision(
                target_col="target",
                id_cols=["row_id"],
                problem_type="binary",
                metric="roc_auc",
                metric_direction="maximize",
            )
        elif response_model is EDAReport:
            obj = EDAReport(
                n_rows_train=80,
                n_rows_test=16,
                n_features=4,
                numeric_cols=["x1", "x2"],
                categorical_cols=["cat"],
                datetime_cols=[],
                high_missing_cols={},
                constant_or_id_cols=["row_id"],
                suspected_leakage_cols=["leak_col"],
                target_summary={"nunique": 2},
                key_findings=["Detected row_id and leak_col; target is binary."],
            )
        elif response_model is CVContractDecision:
            obj = CVContractDecision(
                problem_type="binary",
                metric="roc_auc",
                cv_strategy="stratified_kfold",
                n_splits=4,
                drop_cols=["row_id", "leak_col"],
                rationale="Binary classification; drop ID and leakage columns.",
            )
        elif response_model is PlanDecision:
            if node_name == "repair":
                obj = PlanDecision(
                    hypothesis="Repaired: use logistic instead of ridge for binary task",
                    recipe_id="recipe_v1",
                    model_family="logistic",
                    execution_mode="cv_train",
                )
            elif self.planner_calls == 1:
                # First iteration intentionally picks 'ridge' on binary task to exercise Repair!
                model_fam = "ridge" if self.trigger_repair else "logistic"
                obj = PlanDecision(
                    hypothesis="Test linear model on scaled/interaction features",
                    recipe_id="recipe_v1",
                    model_family=model_fam,
                    execution_mode="cv_train",
                )
            else:
                obj = PlanDecision(
                    hypothesis="Test XGBoost on engineered recipe_v1",
                    recipe_id="recipe_v1",
                    model_family="xgboost",
                    execution_mode="cv_train",
                    model_params={"n_estimators": 30},
                )
        elif response_model is ReflectionDecision:
            self.reflect_calls += 1
            obj = ReflectionDecision(
                lesson_learned=f"Iteration {self.reflect_calls} evaluated.",
                should_continue=self.reflect_calls < 2,
                stop_reason="Completed planned diverse models" if self.reflect_calls >= 2 else None,
            )
        else:
            raise ValueError(f"Unexpected response_model: {response_model}")

        res = LLMResult(
            content=obj.model_dump_json(),
            input_tokens=120,
            output_tokens=60,
            model="mock-nim-model",
            latency_ms=5.0,
        )
        self.tracer.log_llm_call(
            node_name=node_name,
            role=role,
            model=res.model,
            prompt_version=prompt_version,
            messages=[{"role": "user", "content": user_content[:200]}],
            response_text=res.content,
            input_tokens=res.input_tokens,
            output_tokens=res.output_tokens,
            latency_ms=res.latency_ms,
        )
        return obj, res  # type: ignore[return-value]

    async def chat_with_tools(
        self,
        *,
        node_name: str,
        role: str,
        system_prompt: str,
        prompt_version: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
    ) -> LLMResult:
        tool_calls: list[ToolCallRequest] = []
        content = ""

        if node_name == "eda":
            self.eda_turn += 1
            if self.eda_turn == 1:
                ds_id = messages[0]["content"].split("dataset_id='")[1].split("'")[0]
                tool_calls = [
                    ToolCallRequest(
                        id="tc_eda_1",
                        name="inspect_dataset_overview",
                        arguments={"dataset_id": ds_id, "sample_rows": 3, "target_col": "target"},
                    ),
                    ToolCallRequest(
                        id="tc_eda_2",
                        name="analyze_missing_and_cardinality",
                        arguments={"dataset_id": ds_id},
                    ),
                ]
            else:
                content = "EDA inspection finished."

        elif node_name == "plan_and_fe":
            if self.planner_tool_turn == 0:
                self.planner_calls += 1
                self.planner_tool_turn += 1
                # Extract baseline recipe id from prompt text
                line = [
                    ln for ln in messages[0]["content"].splitlines() if "Available recipes:" in ln
                ][0]
                base_id = line.split("'")[1]
                tool_calls = [
                    ToolCallRequest(
                        id="tc_fe_1",
                        name="add_math_interaction",
                        arguments={
                            "base_recipe_id": base_id,
                            "new_recipe_id": "recipe_v1",
                            "output_col": "x1_plus_x2",
                            "col_a": "x1",
                            "op": "add",
                            "col_b": "x2",
                        },
                    )
                ]
            else:
                if len(messages) == 1:
                    self.planner_calls += 1
                content = "Recipe ready."

        elif node_name == "repair":
            content = "Switch model family from ridge to logistic for binary classification."

        elif node_name == "ensemble_and_report":
            content = "Baseline LightGBM, Logistic, and XGBoost were evaluated and blended cleanly."

        res = LLMResult(
            content=content,
            tool_calls=tool_calls,
            input_tokens=100,
            output_tokens=50,
            model="mock-nim-model",
            latency_ms=4.0,
        )
        self.tracer.log_llm_call(
            node_name=node_name,
            role=role,
            model=res.model,
            prompt_version=prompt_version,
            messages=messages,
            response_text=content or "tool_calls",
            input_tokens=res.input_tokens,
            output_tokens=res.output_tokens,
            latency_ms=res.latency_ms,
        )
        return res


def _write_synthetic_dataset(tmp_path: Path) -> tuple[Path, Path]:
    rng = np.random.default_rng(123)
    n = 80
    x1 = rng.normal(size=n)
    x2 = rng.normal(size=n)
    cat = rng.choice(["a", "b"], size=n)
    y = ((1.2 * x1 + 0.8 * x2 + (cat == "a").astype(float)) > 0.2).astype(int)

    train_df = pd.DataFrame(
        {
            "row_id": list(range(n)),
            "x1": x1,
            "x2": x2,
            "cat": cat,
            "leak_col": y * 10,
            "target": y,
        }
    )
    test_df = train_df.drop(columns=["target"]).iloc[:16].copy()
    tr_p = tmp_path / "train.csv"
    te_p = tmp_path / "test.csv"
    train_df.to_csv(tr_p, index=False)
    test_df.to_csv(te_p, index=False)
    return tr_p, te_p


async def test_full_auto_graph_with_repair_blend_and_traces(tmp_path: Path) -> None:
    tr_p, te_p = _write_synthetic_dataset(tmp_path)
    run_id = "run_test_auto"
    tracer = AgentTracer(run_id=run_id, artifacts_dir=tmp_path / "artifacts", enable_langfuse=False)
    sess = SandboxSessionManager(datasets_dir=tmp_path, artifacts_dir=tmp_path / "artifacts")
    sandbox = InProcessSandboxGateway(tracer=tracer, session=sess)
    llm = ScriptedMockLLMGateway(tracer=tracer, trigger_repair=True)

    runner = AgentRunner(
        llm=llm,
        sandbox=sandbox,
        tracer=tracer,
        checkpoint_db_path=tmp_path / "artifacts" / "cp.sqlite",
    )
    try:
        state, awaiting = await runner.start(
            user_prompt="Predict target using roc_auc.",
            train_path=str(tr_p),
            test_path=str(te_p),
            approval_mode="auto",
            max_iterations=4,
            run_id=run_id,
        )
    finally:
        await runner.close()

    assert awaiting is False
    assert state.cv_contract is not None
    assert state.cv_contract.dropped_cols == ["row_id", "leak_col"]
    assert len(state.experiments) == 3  # baseline LGBM + repaired Logistic + XGBoost
    assert state.budget.current_repair_retries == 0
    assert state.blend_result is not None
    assert state.report_path and Path(state.report_path).exists()
    assert "Ensemble Result" in (state.final_report_md or "")

    # Verify Day-1 trace log recorded nodes, LLM calls, and MCP tool calls
    events = [
        json.loads(line)
        for line in tracer.trace_file.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    event_types = {ev["event_type"] for ev in events}
    assert {
        "run_start",
        "node_start",
        "node_end",
        "llm_call",
        "tool_call",
        "run_end",
    } <= event_types
    tool_names = {ev["payload"]["tool_name"] for ev in events if ev["event_type"] == "tool_call"}
    assert "inspect_dataset_overview" in tool_names
    assert "add_math_interaction" in tool_names
    assert "blend_oof_predictions" in tool_names


async def test_review_mode_interrupts_and_applies_cv_override(tmp_path: Path) -> None:
    tr_p, te_p = _write_synthetic_dataset(tmp_path)
    run_id = "run_test_review"
    tracer = AgentTracer(run_id=run_id, artifacts_dir=tmp_path / "artifacts", enable_langfuse=False)
    sess = SandboxSessionManager(datasets_dir=tmp_path, artifacts_dir=tmp_path / "artifacts")
    sandbox = InProcessSandboxGateway(tracer=tracer, session=sess)
    llm = ScriptedMockLLMGateway(tracer=tracer, trigger_repair=False)

    runner = AgentRunner(
        llm=llm,
        sandbox=sandbox,
        tracer=tracer,
        checkpoint_db_path=tmp_path / "artifacts" / "cp_review.sqlite",
    )
    try:
        paused_state, awaiting = await runner.start(
            user_prompt="Predict target.",
            train_path=str(tr_p),
            test_path=str(te_p),
            approval_mode="review",
            max_iterations=3,
            run_id=run_id,
        )
        assert awaiting is True
        assert paused_state.cv_contract is not None
        assert paused_state.cv_contract.cv_strategy == "stratified_kfold"
        assert len(paused_state.experiments) == 0

        final_state, awaiting_after = await runner.resume_after_review(
            override={
                "cv_strategy": "kfold",
                "metric": "logloss",
                "drop_cols": ["row_id", "leak_col"],
            }
        )
    finally:
        await runner.close()

    assert awaiting_after is False
    assert final_state.cv_contract is not None
    assert final_state.cv_contract.cv_strategy == "kfold"
    assert final_state.cv_contract.metric == "logloss"
    assert len(final_state.experiments) >= 2
    assert final_state.report_path and Path(final_state.report_path).exists()
