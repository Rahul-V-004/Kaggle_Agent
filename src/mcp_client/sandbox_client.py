"""MCP Sandbox client gateways (Streamable HTTP for Docker + In-Process for tests)."""

from __future__ import annotations

import json
import os
import time
from collections.abc import Callable
from typing import Any, Protocol

import httpx
from fastmcp import Client

from sandbox_server.models import DatasetRegistrationResult
from sandbox_server.server import create_mcp_server
from sandbox_server.session import SandboxSessionManager
from src.observability.tracer import AgentTracer

STAGE_TOOL_GROUPS: dict[str, set[str]] = {
    "eda": {
        "inspect_dataset_overview",
        "analyze_missing_and_cardinality",
        "analyze_correlations_and_leakage",
        "inspect_time_and_group_candidates",
    },
    "lock_cv_contract": {"lock_cv_strategy"},
    "baseline": {"run_cv_experiment"},
    "plan_and_fe": {
        "drop_columns",
        "cast_column_types",
        "add_imputation_step",
        "add_categorical_encoding",
        "add_scaling_or_transform",
        "add_math_interaction",
        "add_datetime_features",
        "add_groupby_aggregation",
        "add_lag_rolling_features",
    },
    "execute_experiment": {
        "run_cv_experiment",
        "run_optuna_tuning",
        "inspect_experiment_errors",
    },
    "repair": {
        "drop_columns",
        "cast_column_types",
        "add_imputation_step",
        "add_categorical_encoding",
        "add_scaling_or_transform",
        "add_math_interaction",
        "add_datetime_features",
        "add_groupby_aggregation",
        "add_lag_rolling_features",
    },
    "ensemble_and_report": {"blend_oof_predictions"},
}


class SandboxGateway(Protocol):
    """Protocol abstracting Streamable HTTP Docker MCP vs. In-Process FastMCP."""

    async def register_dataset(
        self,
        train_path: str,
        test_path: str | None = None,
        dataset_id: str | None = None,
    ) -> DatasetRegistrationResult: ...

    async def list_tools_for_stage(self, stage: str) -> list[dict[str, Any]]: ...

    async def call_tool(
        self,
        node_name: str,
        tool_name: str,
        arguments: dict[str, Any],
    ) -> dict[str, Any]: ...


def _mcp_tool_to_openai_schema(tool: Any) -> dict[str, Any]:
    """Convert an MCP Tool definition to OpenAI/LiteLLM function-calling schema."""
    schema = getattr(tool, "input_schema", None) or getattr(tool, "inputSchema", None)
    return {
        "type": "function",
        "function": {
            "name": tool.name,
            "description": tool.description or "",
            "parameters": schema or {"type": "object", "properties": {}},
        },
    }


def _extract_tool_result_dict(result: Any) -> dict[str, Any]:
    """Normalize FastMCP CallToolResult into a plain Python dictionary."""
    if getattr(result, "structured_content", None) is not None:
        return dict(result.structured_content)
    data = getattr(result, "data", None)
    if data is not None:
        if hasattr(data, "model_dump"):
            return data.model_dump(mode="json")
        if isinstance(data, dict):
            return data
    for block in getattr(result, "content", []) or []:
        text = getattr(block, "text", None)
        if text:
            try:
                parsed = json.loads(text)
                if isinstance(parsed, dict):
                    return parsed
                return {"result": parsed}
            except json.JSONDecodeError:
                return {"text": text}
    return {}


class _BaseFastMCPGateway:
    """Shared stage-filtering and Day-1 traced tool execution over a FastMCP Client."""

    def __init__(
        self,
        tracer: AgentTracer,
        on_tool_event: Callable[[str, str, dict[str, Any], bool], None] | None = None,
    ) -> None:
        self.tracer = tracer
        self.on_tool_event = on_tool_event
        self._cached_tools: list[Any] | None = None

    def _build_client(self) -> Client:
        raise NotImplementedError

    async def list_tools_for_stage(self, stage: str) -> list[dict[str, Any]]:
        allowed = STAGE_TOOL_GROUPS.get(stage, set())
        if self._cached_tools is None:
            async with self._build_client() as client:
                self._cached_tools = await client.list_tools()
        return [_mcp_tool_to_openai_schema(t) for t in self._cached_tools if t.name in allowed]

    async def call_tool(
        self,
        node_name: str,
        tool_name: str,
        arguments: dict[str, Any],
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        try:
            async with self._build_client() as client:
                res = await client.call_tool(tool_name, arguments)
            payload = _extract_tool_result_dict(res)
            duration_ms = (time.perf_counter() - t0) * 1000.0
            self.tracer.log_tool_call(
                node_name=node_name,
                tool_name=tool_name,
                arguments=arguments,
                result_summary=payload,
                duration_ms=duration_ms,
                success=True,
            )
            if self.on_tool_event:
                self.on_tool_event(node_name, tool_name, payload, True)
            return payload
        except Exception as exc:
            duration_ms = (time.perf_counter() - t0) * 1000.0
            self.tracer.log_tool_call(
                node_name=node_name,
                tool_name=tool_name,
                arguments=arguments,
                result_summary={},
                duration_ms=duration_ms,
                success=False,
                error=str(exc),
            )
            if self.on_tool_event:
                self.on_tool_event(node_name, tool_name, {"error": str(exc)}, False)
            raise


class HttpMCPSandboxGateway(_BaseFastMCPGateway):
    """Connects to the ml-sandbox Docker container over Streamable HTTP."""

    def __init__(
        self,
        tracer: AgentTracer,
        mcp_url: str | None = None,
        on_tool_event: Callable[[str, str, dict[str, Any], bool], None] | None = None,
    ) -> None:
        super().__init__(tracer=tracer, on_tool_event=on_tool_event)
        self.mcp_url = (
            mcp_url or os.environ.get("SANDBOX_MCP_URL", "http://localhost:8001/mcp")
        ).rstrip("/")
        self.base_http_url = self.mcp_url.removesuffix("/mcp")

    def _build_client(self) -> Client:
        return Client(self.mcp_url)

    @staticmethod
    def _to_container_relative_path(raw_path: str) -> str:
        """Convert host ./datasets/... or <root>/datasets/... paths to container-relative."""
        from pathlib import Path

        datasets_root = Path(os.environ.get("SANDBOX_DATASETS_DIR", "./datasets")).resolve()
        candidate = Path(raw_path).resolve()
        try:
            return str(candidate.relative_to(datasets_root))
        except ValueError:
            return raw_path

    async def register_dataset(
        self,
        train_path: str,
        test_path: str | None = None,
        dataset_id: str | None = None,
    ) -> DatasetRegistrationResult:
        container_train = self._to_container_relative_path(train_path)
        container_test = self._to_container_relative_path(test_path) if test_path else None
        async with httpx.AsyncClient(timeout=30.0) as http:
            resp = await http.post(
                f"{self.base_http_url}/datasets/register",
                json={
                    "train_path": container_train,
                    "test_path": container_test,
                    "dataset_id": dataset_id,
                },
            )
            resp.raise_for_status()
            return DatasetRegistrationResult.model_validate(resp.json())


class InProcessSandboxGateway(_BaseFastMCPGateway):
    """Runs FastMCP tools in-process for integration tests without Docker daemon."""

    def __init__(
        self,
        tracer: AgentTracer,
        session: SandboxSessionManager,
        on_tool_event: Callable[[str, str, dict[str, Any], bool], None] | None = None,
    ) -> None:
        super().__init__(tracer=tracer, on_tool_event=on_tool_event)
        self.session = session
        self.mcp = create_mcp_server(session=session)

    def _build_client(self) -> Client:
        return Client(self.mcp)

    async def register_dataset(
        self,
        train_path: str,
        test_path: str | None = None,
        dataset_id: str | None = None,
    ) -> DatasetRegistrationResult:
        return self.session.register_dataset(
            train_path=train_path, test_path=test_path, dataset_id=dataset_id
        )
