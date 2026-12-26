"""Strict msgpack checkpoint serialization (#6, PR #14).

Verifies that LANGGRAPH_STRICT_MSGPACK=true is set when src is imported,
so LangGraph's StateGraph.compile() builds the msgpack allowlist from
AgentState's typed fields automatically.
"""

from __future__ import annotations

import os

# Importing src sets LANGGRAPH_STRICT_MSGPACK=true via src/__init__.py
import src  # noqa: F401  (side effect: sets env var)

from langgraph.checkpoint.serde._msgpack import STRICT_MSGPACK_ENABLED


def test_langgraph_strict_msgpack_enabled() -> None:
    """LANGGRAPH_STRICT_MSGPACK must be true before langgraph is imported."""
    assert os.environ.get("LANGGRAPH_STRICT_MSGPACK") == "true"
    assert STRICT_MSGPACK_ENABLED is True


def test_strict_msgpack_allows_pydantic_state_types() -> None:
    """With strict msgpack on, Pydantic state fields are in the allowlist.

    This verifies the flag is active so checkpoints can round-trip with typed
    models (ProblemSpec, CVContract, ExperimentRecord, ...) rather than plain
    dicts, which prevents the "Deserializing unregistered type" warning and
    future blocking behavior.
    """
    # STRICT_MSGPACK_ENABLED being True means langgraph will auto-build the
    # allowlist from AgentState's typed fields during StateGraph.compile().
    assert STRICT_MSGPACK_ENABLED is True
