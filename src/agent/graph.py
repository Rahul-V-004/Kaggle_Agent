"""9-node LangGraph StateGraph topology with conditional routing and HITL interrupt."""

from __future__ import annotations

from typing import Any, Literal

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph

from src.agent.nodes.workflow import NodeEventCallback, build_nodes
from src.agent.state import AgentState
from src.llm.client import LLMGateway
from src.mcp_client.sandbox_client import SandboxGateway
from src.observability.tracer import AgentTracer


def _route_after_execute(state: AgentState) -> Literal["repair", "reflect_and_decide"]:
    if state.next_action == "repair":
        return "repair"
    return "reflect_and_decide"


def _route_after_reflect(state: AgentState) -> Literal["plan_and_fe", "ensemble_and_report"]:
    if state.next_action == "stop":
        return "ensemble_and_report"
    return "plan_and_fe"


def build_agent_graph(
    *,
    llm: LLMGateway,
    sandbox: SandboxGateway,
    tracer: AgentTracer,
    dataset_columns: list[str],
    approval_mode: Literal["auto", "review"] = "auto",
    checkpointer: Any | None = None,
    on_node_event: NodeEventCallback = None,
) -> Any:
    """Compile the 9-node LangGraph workflow with optional HITL pause before baseline."""
    nodes = build_nodes(
        llm=llm,
        sandbox=sandbox,
        tracer=tracer,
        dataset_columns=dataset_columns,
        on_node_event=on_node_event,
    )

    builder = StateGraph(AgentState)
    for name, fn in nodes.items():
        builder.add_node(name, fn)

    builder.add_edge(START, "problem_intake")
    builder.add_edge("problem_intake", "eda")
    builder.add_edge("eda", "lock_cv_contract")
    builder.add_edge("lock_cv_contract", "baseline")
    builder.add_edge("baseline", "plan_and_fe")
    builder.add_edge("plan_and_fe", "execute_experiment")
    builder.add_conditional_edges(
        "execute_experiment",
        _route_after_execute,
        {"repair": "repair", "reflect_and_decide": "reflect_and_decide"},
    )
    builder.add_edge("repair", "execute_experiment")
    builder.add_conditional_edges(
        "reflect_and_decide",
        _route_after_reflect,
        {"plan_and_fe": "plan_and_fe", "ensemble_and_report": "ensemble_and_report"},
    )
    builder.add_edge("ensemble_and_report", END)

    cp = checkpointer if checkpointer is not None else MemorySaver()
    interrupt_before = ["baseline"] if approval_mode == "review" else []
    return builder.compile(checkpointer=cp, interrupt_before=interrupt_before)
