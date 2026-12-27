"""LiteLLM gateway client supporting structured Pydantic outputs, tool calling, and tracing."""

from __future__ import annotations

import json
import os
import re
import time
from collections.abc import Callable
from typing import Any, Protocol, TypeVar

os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")
import litellm  # noqa: E402
from pydantic import BaseModel, Field

from src.llm.router import ModelRouter, RoleModelConfig
from src.observability.tracer import AgentTracer

T = TypeVar("T", bound=BaseModel)

_CODE_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.DOTALL)


class ToolCallRequest(BaseModel):
    """Normalized tool call emitted by an LLM response."""

    id: str
    name: str
    arguments: dict[str, Any] = Field(default_factory=dict)


class LLMResult(BaseModel):
    """Normalized LLM completion output with token and latency accounting."""

    content: str = ""
    tool_calls: list[ToolCallRequest] = Field(default_factory=list)
    reasoning_content: str | None = None
    input_tokens: int = 0
    output_tokens: int = 0
    model: str = ""
    latency_ms: float = 0.0
    # Provider calls behind this result. generate_structured() retries on invalid JSON,
    # so one result can cost several calls; nodes add this to budget.llm_calls_used.
    llm_calls: int = 1


class LLMGateway(Protocol):
    """Protocol implemented by LiteLLMGateway and test mocks."""

    async def generate_structured(
        self,
        *,
        node_name: str,
        role: str,
        system_prompt: str,
        prompt_version: str,
        user_content: str,
        response_model: type[T],
    ) -> tuple[T, LLMResult]: ...

    async def chat_with_tools(
        self,
        *,
        node_name: str,
        role: str,
        system_prompt: str,
        prompt_version: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
    ) -> LLMResult: ...


def _extract_json_payload(text: str) -> str:
    """Strip markdown code fences and isolate JSON object from LLM text."""
    stripped = text.strip()
    match = _CODE_FENCE_RE.search(stripped)
    if match:
        stripped = match.group(1).strip()
    start = stripped.find("{")
    end = stripped.rfind("}")
    if start != -1 and end != -1 and end >= start:
        return stripped[start : end + 1]
    return stripped


class LiteLLMGateway:
    """Production LLM gateway backed by LiteLLM + ModelRouter + Day-1 AgentTracer."""

    def __init__(
        self,
        router: ModelRouter,
        tracer: AgentTracer,
        on_llm_event: Callable[[str, LLMResult], None] | None = None,
    ) -> None:
        self.router = router
        self.tracer = tracer
        self.on_llm_event = on_llm_event

    async def _acomplete(
        self,
        *,
        node_name: str,
        role: str,
        prompt_version: str,
        cfg: RoleModelConfig,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        response_format: dict[str, Any] | None = None,
    ) -> LLMResult:
        candidates = [cfg.model, *cfg.fallbacks]
        last_exc: Exception | None = None

        for model_name in candidates:
            t0 = time.perf_counter()
            kwargs: dict[str, Any] = {
                "model": model_name,
                "messages": messages,
                "temperature": cfg.temperature,
                "max_tokens": cfg.max_tokens,
                "timeout": cfg.timeout_sec,
            }
            if cfg.api_base:
                kwargs["api_base"] = cfg.api_base
            if cfg.extra_body:
                kwargs["extra_body"] = cfg.extra_body
            if tools:
                kwargs["tools"] = tools
                kwargs["tool_choice"] = "auto"
            if response_format:
                kwargs["response_format"] = response_format

            try:
                resp = await litellm.acompletion(**kwargs)
                latency_ms = (time.perf_counter() - t0) * 1000.0
                choice = resp.choices[0]
                msg = choice.message
                content = msg.content or ""
                reasoning = getattr(msg, "reasoning_content", None)

                parsed_tools: list[ToolCallRequest] = []
                for tc in getattr(msg, "tool_calls", None) or []:
                    raw_args = tc.function.arguments or "{}"
                    try:
                        args = json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args)
                    except json.JSONDecodeError:
                        args = {}
                    parsed_tools.append(
                        ToolCallRequest(
                            id=tc.id or f"call_{len(parsed_tools)}",
                            name=tc.function.name,
                            arguments=args,
                        )
                    )

                usage = getattr(resp, "usage", None)
                in_tok = int(getattr(usage, "prompt_tokens", 0) or 0)
                out_tok = int(getattr(usage, "completion_tokens", 0) or 0)

                result = LLMResult(
                    content=content,
                    tool_calls=parsed_tools,
                    reasoning_content=reasoning,
                    input_tokens=in_tok,
                    output_tokens=out_tok,
                    model=model_name,
                    latency_ms=round(latency_ms, 2),
                )
                self.tracer.log_llm_call(
                    node_name=node_name,
                    role=role,
                    model=model_name,
                    prompt_version=prompt_version,
                    messages=messages,
                    response_text=content or json.dumps([t.model_dump() for t in parsed_tools]),
                    input_tokens=in_tok,
                    output_tokens=out_tok,
                    latency_ms=latency_ms,
                    reasoning_content=reasoning,
                )
                if self.on_llm_event:
                    self.on_llm_event(node_name, result)
                return result
            except Exception as exc:
                latency_ms = (time.perf_counter() - t0) * 1000.0
                last_exc = exc
                self.tracer.log_llm_call(
                    node_name=node_name,
                    role=role,
                    model=model_name,
                    prompt_version=prompt_version,
                    messages=messages,
                    response_text="",
                    input_tokens=0,
                    output_tokens=0,
                    latency_ms=latency_ms,
                    error=str(exc),
                )
                # Retry without response_format if provider rejects json_object
                if response_format is not None and "response_format" in str(exc).lower():
                    response_format = None
                    try:
                        kwargs.pop("response_format", None)
                        resp = await litellm.acompletion(**kwargs)
                        choice = resp.choices[0]
                        msg = choice.message
                        usage = getattr(resp, "usage", None)
                        in_tok = int(getattr(usage, "prompt_tokens", 0) or 0)
                        out_tok = int(getattr(usage, "completion_tokens", 0) or 0)
                        res = LLMResult(
                            content=msg.content or "",
                            input_tokens=in_tok,
                            output_tokens=out_tok,
                            model=model_name,
                            latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                        )
                        if self.on_llm_event:
                            self.on_llm_event(node_name, res)
                        return res
                    except Exception as inner_exc:
                        last_exc = inner_exc

        raise RuntimeError(f"All candidate models failed for role '{role}': {last_exc}")

    @staticmethod
    def _format_field_spec(response_model: type[BaseModel]) -> str:
        lines: list[str] = []
        for fname, finfo in response_model.model_fields.items():
            ann = finfo.annotation
            ann_str = getattr(ann, "__name__", str(ann)).replace("typing.", "")
            req = "required" if finfo.is_required() else f"default={finfo.default!r}"
            lines.append(f"- {fname}: {ann_str} ({req})")
        return "\n".join(lines)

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
        """Request JSON conforming to response_model with Pydantic retry validation."""
        cfg = self.router.get_role_config(role)
        field_spec = self._format_field_spec(response_model)
        sys_msg = (
            f"{system_prompt}\n\n"
            f"Respond ONLY with a single JSON object containing actual values for these fields "
            f"(do NOT return a JSON Schema with 'properties' or 'type'):\n{field_spec}"
        )
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": sys_msg},
            {"role": "user", "content": user_content},
        ]

        total_in = 0
        total_out = 0
        last_err = ""
        for attempt in range(cfg.max_retries + 1):
            if attempt > 0:
                messages.append(
                    {
                        "role": "user",
                        "content": (
                            f"Your previous output failed JSON/Pydantic validation:\n{last_err}\n"
                            "Return ONLY a corrected valid JSON object."
                        ),
                    }
                )
            res = await self._acomplete(
                node_name=node_name,
                role=role,
                prompt_version=prompt_version,
                cfg=cfg,
                messages=messages,
                response_format={"type": "json_object"},
            )
            total_in += res.input_tokens
            total_out += res.output_tokens
            raw_json = _extract_json_payload(res.content)
            try:
                parsed = response_model.model_validate_json(raw_json)
                res.input_tokens = total_in
                res.output_tokens = total_out
                res.llm_calls = attempt + 1
                return parsed, res
            except Exception as exc:
                last_err = str(exc)
                messages.append({"role": "assistant", "content": res.content})

        raise ValueError(
            f"Failed to parse {response_model.__name__} after {cfg.max_retries + 1} attempts: "
            f"{last_err}"
        )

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
        """Execute one tool-enabled chat turn."""
        cfg = self.router.get_role_config(role)
        full_messages = [{"role": "system", "content": system_prompt}, *messages]
        return await self._acomplete(
            node_name=node_name,
            role=role,
            prompt_version=prompt_version,
            cfg=cfg,
            messages=full_messages,
            tools=tools,
        )
