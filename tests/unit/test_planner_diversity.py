"""Planner model-family diversity (#4): what the planner is told it has and hasn't tried."""

from __future__ import annotations

from types import SimpleNamespace
from typing import get_args

from src.agent.nodes.workflow import MODEL_FAMILIES, _model_family_status
from src.agent.prompts.templates import PLANNER_TOOL_SYSTEM_PROMPT, PROMPT_VERSIONS
from src.agent.state import PlanDecision


def _exps(*families: str) -> list:
    return [SimpleNamespace(model_family=f) for f in families]


def test_families_match_plan_decision_schema() -> None:
    schema_families = get_args(PlanDecision.model_fields["model_family"].annotation)
    assert set(MODEL_FAMILIES) == set(schema_families)


def test_untried_families_for_classification_exclude_ridge() -> None:
    tried, untried = _model_family_status(_exps("lightgbm", "lightgbm"), "binary")
    assert tried == ["lightgbm"]
    assert "ridge" not in untried and "logistic" in untried
    assert set(untried) == {"catboost", "xgboost", "logistic"}


def test_untried_families_for_regression_exclude_logistic() -> None:
    _, untried = _model_family_status(_exps("lightgbm"), "regression")
    assert "logistic" not in untried and "ridge" in untried


def test_no_experiments_yet() -> None:
    tried, untried = _model_family_status([], "multiclass")
    assert tried == [] and "lightgbm" in untried


def test_planner_prompt_version_and_rule() -> None:
    assert PROMPT_VERSIONS["planner"] == "v1.1"
    assert "Model diversity" in PLANNER_TOOL_SYSTEM_PROMPT
