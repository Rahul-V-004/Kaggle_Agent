"""Day-1 dual AI observability: local JSONL trace mirror + optional Langfuse backend."""

from __future__ import annotations

import json
import os
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field


class TraceEvent(BaseModel):
    """Structured trace event written to traces.jsonl for every node, LLM call, and tool call."""

    timestamp: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())
    run_id: str
    event_type: Literal["run_start", "run_end", "node_start", "node_end", "llm_call", "tool_call"]
    node_name: str | None = None
    payload: dict[str, Any] = Field(default_factory=dict)


class AgentTracer:
    """Emits structured traces to local traces.jsonl and (when configured) Langfuse."""

    def __init__(
        self,
        run_id: str,
        artifacts_dir: str | Path | None = None,
        enable_langfuse: bool = True,
    ) -> None:
        self.run_id = run_id
        base = Path(artifacts_dir or os.environ.get("SANDBOX_ARTIFACTS_DIR", "./artifacts"))
        self.run_dir = (base / "runs" / run_id).resolve()
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.trace_file = self.run_dir / "traces.jsonl"

        self._langfuse: Any = None
        self._lf_trace: Any = None
        if enable_langfuse:
            self._init_langfuse()

    def _init_langfuse(self) -> None:
        pk = os.environ.get("LANGFUSE_PUBLIC_KEY")
        sk = os.environ.get("LANGFUSE_SECRET_KEY")
        host = os.environ.get("LANGFUSE_HOST")
        if not (pk and sk and host):
            return
        try:
            import urllib.request

            urllib.request.urlopen(host, timeout=0.8)
            from langfuse import Langfuse

            self._langfuse = Langfuse(public_key=pk, secret_key=sk, host=host)
            self._lf_trace = self._langfuse.trace(id=self.run_id, name="kaggle-agent-run")
        except Exception:
            self._langfuse = None
            self._lf_trace = None

    def _write_jsonl(self, event: TraceEvent) -> None:
        with self.trace_file.open("a", encoding="utf-8") as fh:
            fh.write(event.model_dump_json() + "\n")

    def log_run_start(self, metadata: dict[str, Any]) -> None:
        self._write_jsonl(TraceEvent(run_id=self.run_id, event_type="run_start", payload=metadata))
        if self._lf_trace is not None:
            try:
                self._lf_trace.update(metadata=metadata)
            except Exception:
                pass

    def log_run_end(self, summary: dict[str, Any]) -> None:
        self._write_jsonl(TraceEvent(run_id=self.run_id, event_type="run_end", payload=summary))
        if self._langfuse is not None:
            try:
                self._langfuse.flush()
            except Exception:
                pass

    def log_node(
        self,
        node_name: str,
        phase: Literal["start", "end"],
        payload: dict[str, Any] | None = None,
    ) -> None:
        ev_type: Literal["node_start", "node_end"] = (
            "node_start" if phase == "start" else "node_end"
        )
        self._write_jsonl(
            TraceEvent(
                run_id=self.run_id,
                event_type=ev_type,
                node_name=node_name,
                payload=payload or {},
            )
        )
        if self._lf_trace is not None and phase == "end":
            try:
                self._lf_trace.span(name=f"node:{node_name}", output=payload or {})
            except Exception:
                pass

    def log_llm_call(
        self,
        node_name: str,
        role: str,
        model: str,
        prompt_version: str,
        messages: list[dict[str, Any]],
        response_text: str,
        input_tokens: int,
        output_tokens: int,
        latency_ms: float,
        reasoning_content: str | None = None,
        error: str | None = None,
    ) -> None:
        payload = {
            "role": role,
            "model": model,
            "prompt_version": prompt_version,
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "total_tokens": input_tokens + output_tokens,
            "latency_ms": round(latency_ms, 2),
            "error": error,
            "response_preview": response_text[:500],
            "has_reasoning": bool(reasoning_content),
        }
        self._write_jsonl(
            TraceEvent(
                run_id=self.run_id,
                event_type="llm_call",
                node_name=node_name,
                payload=payload,
            )
        )
        if self._lf_trace is not None:
            try:
                self._lf_trace.generation(
                    name=f"{node_name}:{role}",
                    model=model,
                    input=messages[-2:] if messages else [],
                    output=response_text,
                    usage={"input": input_tokens, "output": output_tokens},
                    metadata={"prompt_version": prompt_version, "latency_ms": latency_ms},
                )
            except Exception:
                pass

    def log_tool_call(
        self,
        node_name: str,
        tool_name: str,
        arguments: dict[str, Any],
        result_summary: Any,
        duration_ms: float,
        success: bool,
        error: str | None = None,
    ) -> None:
        serialized_res = (
            json.dumps(result_summary, default=str)[:800]
            if not isinstance(result_summary, str)
            else result_summary[:800]
        )
        payload = {
            "tool_name": tool_name,
            "arguments": arguments,
            "duration_ms": round(duration_ms, 2),
            "success": success,
            "error": error,
            "result_preview": serialized_res,
        }
        self._write_jsonl(
            TraceEvent(
                run_id=self.run_id,
                event_type="tool_call",
                node_name=node_name,
                payload=payload,
            )
        )
        if self._lf_trace is not None:
            try:
                self._lf_trace.span(
                    name=f"mcp:{tool_name}",
                    input=arguments,
                    output={"success": success, "result": serialized_res, "error": error},
                    metadata={"node": node_name, "duration_ms": duration_ms},
                )
            except Exception:
                pass
