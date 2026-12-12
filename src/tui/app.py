"""Textual TUI dashboard for live agent monitoring and HITL CV contract approval."""

from __future__ import annotations

import asyncio
from typing import Any, Literal

from textual.app import App, ComposeResult
from textual.containers import Container, Horizontal, Vertical
from textual.screen import ModalScreen
from textual.widgets import Button, DataTable, Footer, Header, Input, Label, RichLog, Static

from src.agent.runner import AgentRunner, RunnerEvent
from src.agent.state import AgentState

PIPELINE_NODES: list[str] = [
    "problem_intake",
    "eda",
    "lock_cv_contract",
    "baseline",
    "plan_and_fe",
    "execute_experiment",
    "repair",
    "reflect_and_decide",
    "ensemble_and_report",
]


class CVReviewModal(ModalScreen[dict[str, Any] | None]):
    """Modal screen displayed in --approval review mode after lock_cv_contract."""

    CSS = """
    CVReviewModal {
        align: center middle;
    }
    #review_dialog {
        width: 78;
        height: auto;
        border: thick $accent;
        background: $surface;
        padding: 1 2;
    }
    .field_label {
        margin-top: 1;
        color: $text-muted;
    }
    #review_buttons {
        margin-top: 1;
        height: auto;
        align: right middle;
    }
    Button {
        margin-left: 1;
    }
    """

    def __init__(self, contract: dict[str, Any], eda_findings: list[str]) -> None:
        super().__init__()
        self.contract = contract
        self.eda_findings = eda_findings

    def compose(self) -> ComposeResult:
        findings_txt = "\n".join(f"• {f}" for f in self.eda_findings[:5]) or "• (none)"
        with Container(id="review_dialog"):
            yield Label("[b]HITL Checkpoint: Review CV Contract[/b]")
            yield Static(f"EDA Key Findings:\n{findings_txt}")
            yield Label(
                "CV Strategy (stratified_kfold | kfold | group_kfold | time_series_split):",
                classes="field_label",
            )
            yield Input(value=str(self.contract.get("cv_strategy", "")), id="in_cv_strategy")
            yield Label("Metric:", classes="field_label")
            yield Input(value=str(self.contract.get("metric", "")), id="in_metric")
            yield Label("Dropped Columns (comma-separated):", classes="field_label")
            yield Input(
                value=", ".join(self.contract.get("dropped_cols", [])),
                id="in_drop_cols",
            )
            with Horizontal(id="review_buttons"):
                yield Button("Approve & Run Baseline", variant="success", id="btn_approve")
                yield Button("Apply Overrides", variant="primary", id="btn_override")

    def on_button_pressed(self, event: Button.Pressed) -> None:
        if event.button.id == "btn_approve":
            self.dismiss(None)
            return
        if event.button.id == "btn_override":
            cv_strategy = self.query_one("#in_cv_strategy", Input).value.strip()
            metric = self.query_one("#in_metric", Input).value.strip()
            raw_drops = self.query_one("#in_drop_cols", Input).value.strip()
            drop_cols = [c.strip() for c in raw_drops.split(",") if c.strip()] if raw_drops else []
            self.dismiss(
                {
                    "cv_strategy": cv_strategy or self.contract.get("cv_strategy"),
                    "metric": metric or self.contract.get("metric"),
                    "drop_cols": drop_cols,
                }
            )


class KaggleAgentTUI(App[AgentState | None]):
    """Live Textual terminal dashboard for Autonomous ML Research Agent."""

    TITLE = "Autonomous ML Research Agent (V1)"
    BINDINGS = [("q", "quit", "Quit")]
    CSS = """
    #body {
        height: 1fr;
    }
    #sidebar {
        width: 34;
        border: solid $primary;
        padding: 1;
    }
    #main_pane {
        width: 1fr;
        padding: 0 1;
    }
    #experiments_table {
        height: 12;
        border: solid $secondary;
    }
    #event_log {
        height: 1fr;
        border: solid $surface-lighten-2;
    }
    .panel_title {
        text-style: bold;
        margin-bottom: 1;
    }
    """

    def __init__(
        self,
        *,
        runner: AgentRunner,
        user_prompt: str,
        train_path: str,
        test_path: str | None = None,
        approval_mode: Literal["auto", "review"] = "auto",
        max_iterations: int = 6,
    ) -> None:
        super().__init__()
        self.runner = runner
        self.user_prompt = user_prompt
        self.train_path = train_path
        self.test_path = test_path
        self.approval_mode = approval_mode
        self.max_iterations = max_iterations

        self._node_status: dict[str, str] = {n: "pending" for n in PIPELINE_NODES}
        self._total_tokens = 0
        self._llm_calls = 0
        self._best_score: float | None = None
        self.final_state: AgentState | None = None

    def compose(self) -> ComposeResult:
        yield Header()
        with Horizontal(id="body"):
            with Vertical(id="sidebar"):
                yield Label("Workflow Pipeline", classes="panel_title")
                yield Static(self._render_pipeline(), id="pipeline_view")
                yield Label("\nTelemetry", classes="panel_title")
                yield Static(self._render_telemetry(), id="telemetry_view")
            with Vertical(id="main_pane"):
                yield Label("CV Experiment Leaderboard", classes="panel_title")
                yield DataTable(id="experiments_table")
                yield Label("Live Trace & MCP Tool Stream", classes="panel_title")
                yield RichLog(id="event_log", highlight=True, markup=True)
        yield Footer()

    def on_mount(self) -> None:
        table = self.query_one("#experiments_table", DataTable)
        table.add_columns("Iter", "Experiment", "Model", "Recipe", "Status", "CV Mean", "Delta")
        self.runner.on_event = self.handle_runner_event
        self.run_worker(self._execute_workflow(), exclusive=True)

    def _render_pipeline(self) -> str:
        icons = {
            "pending": "[dim][ ][/dim]",
            "running": "[yellow][>][/yellow]",
            "done": "[green][x][/green]",
        }
        return "\n".join(f"{icons.get(self._node_status[n], '[ ]')} {n}" for n in PIPELINE_NODES)

    def _render_telemetry(self) -> str:
        score_str = f"{self._best_score:.6f}" if self._best_score is not None else "-"
        return (
            f"Mode: [b]{self.approval_mode}[/b]\n"
            f"LLM Calls: {self._llm_calls}\n"
            f"Tokens: {self._total_tokens}\n"
            f"Best CV: [b]{score_str}[/b]"
        )

    def handle_runner_event(self, event: RunnerEvent) -> None:
        log = self.query_one("#event_log", RichLog)
        if event.kind == "run_started":
            log.write(
                f"[bold cyan]Run started[/bold cyan] "
                f"id={event.data.get('run_id')} ds={event.data.get('dataset_id')}"
            )
        elif event.kind == "node_start" and event.node_name:
            self._node_status[event.node_name] = "running"
            self.query_one("#pipeline_view", Static).update(self._render_pipeline())
            log.write(f"[yellow]→ Entering {event.node_name}[/yellow]")
        elif event.kind == "node_end" and event.node_name:
            self._node_status[event.node_name] = "done"
            self.query_one("#pipeline_view", Static).update(self._render_pipeline())
            log.write(f"[green]✓ Finished {event.node_name}[/green] {event.data or ''}")
        elif event.kind == "llm_call":
            self._llm_calls += 1
            self._total_tokens += int(event.data.get("input_tokens", 0)) + int(
                event.data.get("output_tokens", 0)
            )
            self.query_one("#telemetry_view", Static).update(self._render_telemetry())
        elif event.kind == "tool_call":
            status = "[green]OK[/green]" if event.data.get("success") else "[red]ERR[/red]"
            log.write(f"  [dim]MCP[/dim] {event.data.get('tool_name')} -> {status}")
        elif event.kind == "run_completed":
            log.write(
                f"[bold green]Run completed![/bold green] "
                f"best_score={event.data.get('best_score')} "
                f"report={event.data.get('report_path')}"
            )
        elif event.kind == "run_failed":
            log.write(f"[bold red]Run failed:[/bold red] {event.data.get('error')}")

    def _sync_experiments_table(self, state: AgentState) -> None:
        table = self.query_one("#experiments_table", DataTable)
        table.clear()
        for exp in state.experiments:
            cv_str = f"{exp.cv_score_mean:.6f}" if exp.cv_score_mean is not None else "FAILED"
            d_str = f"{exp.delta_vs_best:+.6f}" if exp.delta_vs_best is not None else "-"
            table.add_row(
                str(exp.iteration),
                exp.experiment_id,
                exp.model_family,
                exp.recipe_id,
                exp.status,
                cv_str,
                d_str,
            )
        self._best_score = state.best_score
        self.query_one("#telemetry_view", Static).update(self._render_telemetry())

    async def _execute_workflow(self) -> None:
        try:
            state, awaiting = await self.runner.start(
                user_prompt=self.user_prompt,
                train_path=self.train_path,
                test_path=self.test_path,
                approval_mode=self.approval_mode,
                max_iterations=self.max_iterations,
            )
            self._sync_experiments_table(state)

            while awaiting:
                contract_dict = (
                    state.cv_contract.model_dump(mode="json") if state.cv_contract else {}
                )
                findings = state.eda_report.key_findings if state.eda_report else []
                fut: asyncio.Future[dict[str, Any] | None] = (
                    asyncio.get_running_loop().create_future()
                )

                def _on_dismiss(
                    res: dict[str, Any] | None,
                    target_fut: asyncio.Future[dict[str, Any] | None] = fut,
                ) -> None:
                    if not target_fut.done():
                        target_fut.set_result(res)

                self.push_screen(CVReviewModal(contract_dict, findings), callback=_on_dismiss)
                override = await fut
                state, awaiting = await self.runner.resume_after_review(override=override)
                self._sync_experiments_table(state)

            self.final_state = state
        finally:
            await self.runner.close()
