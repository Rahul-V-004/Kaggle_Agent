"""Integration tests for Textual TUI, HITL modal, and NVIDIA Build router."""

from __future__ import annotations

import os
import time
from collections.abc import Callable
from pathlib import Path

from sandbox_server.session import SandboxSessionManager
from src.agent.runner import AgentRunner
from src.llm.router import ModelRouter
from src.mcp_client.sandbox_client import InProcessSandboxGateway
from src.observability.tracer import AgentTracer
from src.tui.app import CVReviewModal, KaggleAgentTUI
from tests.integration.test_agent_graph_integration import (
    ScriptedMockLLMGateway,
    _write_synthetic_dataset,
)


async def _wait_until(
    pilot, condition: Callable[[], bool], timeout: float = 60.0, interval: float = 0.05
) -> bool:
    """Poll ``condition`` until it is true or ``timeout`` seconds pass.

    Uses a wall-clock deadline instead of a fixed number of loop iterations, so
    slow machines (busy laptops, CI runners) get enough time while fast runs
    still return as soon as the condition holds.
    """
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if condition():
            return True
        await pilot.pause(interval)
    return condition()


def test_model_router_normalizes_nvidia_api_key(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.delenv("NVIDIA_NIM_API_KEY", raising=False)
    monkeypatch.setenv("NVIDIA_API_KEY", "nvapi-test-token")
    cfg = tmp_path / "models.yaml"
    cfg.write_text(
        "defaults:\n  temperature: 0.1\nroles:\n  planner:\n"
        "    model: nvidia_nim/nvidia/nemotron\n",
        encoding="utf-8",
    )
    router = ModelRouter(config_path=cfg, load_env=False)
    assert os.environ["NVIDIA_NIM_API_KEY"] == "nvapi-test-token"
    assert router.get_role_config("planner").model == "nvidia_nim/nvidia/nemotron"


async def test_textual_tui_review_mode_approves_and_completes(tmp_path: Path) -> None:
    tr_p, te_p = _write_synthetic_dataset(tmp_path)
    run_id = "run_tui_review"
    tracer = AgentTracer(run_id=run_id, artifacts_dir=tmp_path / "artifacts", enable_langfuse=False)
    sess = SandboxSessionManager(datasets_dir=tmp_path, artifacts_dir=tmp_path / "artifacts")
    sandbox = InProcessSandboxGateway(tracer=tracer, session=sess)
    llm = ScriptedMockLLMGateway(tracer=tracer, trigger_repair=False)

    runner = AgentRunner(
        llm=llm,
        sandbox=sandbox,
        tracer=tracer,
        checkpoint_db_path=tmp_path / "artifacts" / "cp_tui.sqlite",
    )
    llm_cb = runner.make_llm_callback()
    sandbox.on_tool_event = runner.make_tool_callback()
    _ = llm_cb  # callback verified via runner.on_event stream

    app = KaggleAgentTUI(
        runner=runner,
        user_prompt="Predict binary target using roc_auc.",
        train_path=str(tr_p),
        test_path=str(te_p),
        approval_mode="review",
        max_iterations=3,
    )

    async with app.run_test() as pilot:
        # Wait until CVReviewModal appears and its buttons are mounted
        modal_ready = await _wait_until(
            pilot,
            lambda: (
                isinstance(app.screen, CVReviewModal) and bool(app.screen.query("#btn_approve"))
            ),
            timeout=30.0,
        )
        assert modal_ready, "CVReviewModal did not appear within 30s"

        await pilot.click("#btn_approve")

        # The full run (baseline, 3 iterations, blend) trains real models, so
        # allow up to 120s on slow CI runners; the helper returns as soon as the run finishes.
        finished = await _wait_until(pilot, lambda: app.final_state is not None, timeout=120.0)
        assert finished, "agent run did not finish within 120s after approval"
        assert app.final_state.best_score is not None
        assert len(app.final_state.experiments) >= 2
