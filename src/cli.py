"""Typer CLI entrypoint launching Textual TUI or --headless mode."""

from __future__ import annotations

import asyncio
import uuid
from pathlib import Path
from typing import Annotated, Literal

import typer
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from sandbox_server.session import SandboxSessionManager
from src.agent.runner import AgentRunner, RunnerEvent
from src.agent.state import AgentState
from src.llm.client import LiteLLMGateway
from src.llm.router import ModelRouter
from src.mcp_client.sandbox_client import HttpMCPSandboxGateway, InProcessSandboxGateway
from src.observability.tracer import AgentTracer
from src.tui.app import KaggleAgentTUI

app = typer.Typer(name="kaggle-agent", help="Autonomous ML Research Agent CLI & TUI.")
console = Console()


def _build_runner(
    *,
    run_id: str,
    mcp_url: str | None,
    in_process: bool,
    artifacts_dir: str,
    datasets_dir: str,
    checkpoint_db: str | None,
) -> AgentRunner:
    tracer = AgentTracer(run_id=run_id, artifacts_dir=artifacts_dir)
    router = ModelRouter()

    # Create runner first, then wire callbacks cleanly
    llm = LiteLLMGateway(router=router, tracer=tracer)
    if in_process:
        sess = SandboxSessionManager(datasets_dir=datasets_dir, artifacts_dir=artifacts_dir)
        sandbox = InProcessSandboxGateway(tracer=tracer, session=sess)
    else:
        sandbox = HttpMCPSandboxGateway(tracer=tracer, mcp_url=mcp_url)

    runner = AgentRunner(
        llm=llm,
        sandbox=sandbox,
        tracer=tracer,
        checkpoint_db_path=checkpoint_db,
    )
    llm.on_llm_event = runner.make_llm_callback()
    sandbox.on_tool_event = runner.make_tool_callback()
    return runner


async def _run_headless(
    *,
    runner: AgentRunner,
    user_prompt: str,
    train_path: str,
    test_path: str | None,
    approval_mode: Literal["auto", "review"],
    max_iterations: int,
) -> AgentState:
    def _print_event(ev: RunnerEvent) -> None:
        if ev.kind == "node_start":
            console.print(f"[yellow]→ {ev.node_name}[/yellow]")
        elif ev.kind == "node_end":
            console.print(f"[green]✓ {ev.node_name}[/green] {ev.data}")
        elif ev.kind == "tool_call":
            console.print(
                f"  [dim]MCP[/dim] {ev.data.get('tool_name')} ok={ev.data.get('success')}"
            )

    runner.on_event = _print_event
    try:
        state, awaiting = await runner.start(
            user_prompt=user_prompt,
            train_path=train_path,
            test_path=test_path,
            approval_mode=approval_mode,
            max_iterations=max_iterations,
        )
        while awaiting:
            assert state.cv_contract is not None
            console.print(
                Panel(
                    state.cv_contract.model_dump_json(indent=2),
                    title="HITL Review: Proposed CVContract",
                )
            )
            override = None
            if not typer.confirm("Approve this CVContract and proceed to baseline?", default=True):
                cv_strat = typer.prompt("cv_strategy", default=state.cv_contract.cv_strategy)
                metric = typer.prompt("metric", default=state.cv_contract.metric)
                drops = typer.prompt(
                    "drop_cols (comma-separated)",
                    default=",".join(state.cv_contract.dropped_cols),
                )
                override = {
                    "cv_strategy": cv_strat,
                    "metric": metric,
                    "drop_cols": [c.strip() for c in drops.split(",") if c.strip()],
                }
            state, awaiting = await runner.resume_after_review(override=override)
        return state
    finally:
        await runner.close()


@app.command()
def run(
    prompt: Annotated[
        str, typer.Option("--prompt", "-p", help="ML problem brief and target goal.")
    ],
    train: Annotated[Path, typer.Option("--train", "-t", help="Path to training CSV/Parquet.")],
    test: Annotated[
        Path | None, typer.Option("--test", help="Optional path to test CSV/Parquet.")
    ] = None,
    approval: Annotated[
        Literal["auto", "review"],
        typer.Option(
            "--approval",
            help="auto: run end-to-end; review: pause after lock_cv_contract for approval.",
        ),
    ] = "auto",
    max_iterations: Annotated[
        int, typer.Option("--max-iterations", help="Max FE/model iterations.")
    ] = 6,
    headless: Annotated[bool, typer.Option("--headless", help="Run without Textual TUI.")] = False,
    in_process: Annotated[
        bool,
        typer.Option(
            "--in-process", help="Run FastMCP in-process instead of Docker Streamable HTTP."
        ),
    ] = False,
    mcp_url: Annotated[
        str | None, typer.Option("--mcp-url", help="Override SANDBOX_MCP_URL.")
    ] = None,
    artifacts_dir: Annotated[str, typer.Option("--artifacts-dir")] = "./artifacts",
    datasets_dir: Annotated[str, typer.Option("--datasets-dir")] = "./datasets",
    checkpoint_db: Annotated[
        str | None, typer.Option("--checkpoint-db")
    ] = "./artifacts/checkpoints.sqlite",
) -> None:
    """Launch the Autonomous ML Research Agent on a tabular dataset."""
    run_id = f"run_{uuid.uuid4().hex[:8]}"
    runner = _build_runner(
        run_id=run_id,
        mcp_url=mcp_url,
        in_process=in_process,
        artifacts_dir=artifacts_dir,
        datasets_dir=datasets_dir,
        checkpoint_db=checkpoint_db,
    )

    if headless:
        state = asyncio.run(
            _run_headless(
                runner=runner,
                user_prompt=prompt,
                train_path=str(train),
                test_path=str(test) if test else None,
                approval_mode=approval,
                max_iterations=max_iterations,
            )
        )
    else:
        # Patch Textual internals to prevent ZeroDivisionError in the background
        # input thread when the terminal reports zero dimensions or zero pixel
        # dimensions (piped stdin, headless shells, etc.). The crash happens in
        # XTermParser.parse_mouse_code at x /= x_ratio where x_ratio can be 0.0,
        # which our try/except around tui.run() cannot catch because it occurs
        # in a separate thread.
        try:
            from textual.driver import Driver as _Driver

            if hasattr(_Driver, "terminal_size"):
                _orig_ts = _Driver.terminal_size.fget

                @property
                def _safe_terminal_size(self) -> tuple[int, int]:
                    w, h = _orig_ts(self)
                    return max(1, w), max(1, h)

                _Driver.terminal_size = _safe_terminal_size
        except Exception:
            pass

        try:
            from textual import _xterm_parser

            _orig_parse_mouse_code = _xterm_parser.XTermParser.parse_mouse_code

            def _safe_parse_mouse_code(self, code: str):
                try:
                    return _orig_parse_mouse_code(self, code)
                except ZeroDivisionError:
                    # Drop the offending mouse event; safe to ignore.
                    return None

            _xterm_parser.XTermParser.parse_mouse_code = _safe_parse_mouse_code
        except Exception:
            pass

        tui = KaggleAgentTUI(
            runner=runner,
            user_prompt=prompt,
            train_path=str(train),
            test_path=str(test) if test else None,
            approval_mode=approval,
            max_iterations=max_iterations,
        )
        try:
            tui.run()
        except (ZeroDivisionError, OSError) as exc:
            # Textual terminal driver can crash on zero-size terminals
            # (e.g. piped stdin, headless shells). Fall back to headless.
            console.print(
                "[yellow]TUI terminal driver error; falling back to "
                f"headless mode ({exc}).[/yellow]"
            )
            if tui.final_state is not None:
                state = tui.final_state
            else:
                fallback_runner = _build_runner(
                    run_id=f"run_{uuid.uuid4().hex[:8]}",
                    mcp_url=mcp_url,
                    in_process=in_process,
                    artifacts_dir=artifacts_dir,
                    datasets_dir=datasets_dir,
                    checkpoint_db=checkpoint_db,
                )
                state = asyncio.run(
                    _run_headless(
                        runner=fallback_runner,
                        user_prompt=prompt,
                        train_path=str(train),
                        test_path=str(test) if test else None,
                        approval_mode=approval,
                        max_iterations=max_iterations,
                    )
                )
        else:
            state = tui.final_state

    if state is not None:
        table = Table(title=f"Run Complete ({state.run_id})")
        table.add_column("Best Experiment")
        table.add_column("Best CV Score")
        table.add_column("Total Tokens")
        table.add_column("Report")
        table.add_row(
            str(state.best_experiment_id or "-"),
            f"{state.best_score:.6f}" if state.best_score is not None else "-",
            str(state.budget.total_tokens_used),
            str(state.report_path or "-"),
        )
        console.print(table)


if __name__ == "__main__":
    app()
