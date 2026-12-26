"""Autonomous ML Research Agent host package."""

import os

# Turn on LangGraph's strict checkpoint deserialization (#6). In strict mode,
# StateGraph.compile() builds the msgpack allowlist from AgentState's typed fields, so
# our Pydantic models (ProblemSpec, CVContract, ExperimentRecord, ...) load without the
# "Deserializing unregistered type" warning, and anything untyped is refused. LangGraph
# reads this once at import, and this file runs before any src module imports langgraph.
# setdefault: a value already in the environment wins.
os.environ.setdefault("LANGGRAPH_STRICT_MSGPACK", "true")
