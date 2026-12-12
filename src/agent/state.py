"""Pointer-only Pydantic state schema and structured LLM decision models for LangGraph."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any, Literal

from pydantic import BaseModel, Field

from sandbox_server.models import BlendResult, CVContract, ExperimentRecord, RecipeSummary


def utc_now() -> datetime:
    """Return timezone-aware UTC timestamp."""
    return datetime.now(UTC)


class ProblemSpec(BaseModel):
    """Structured problem specification produced during startup and Problem Intake."""

    run_id: str
    user_prompt: str
    train_path: str
    test_path: str | None = None
    dataset_id: str
    approval_mode: Literal["auto", "review"] = "auto"
    target_col: str
    id_cols: list[str] = Field(default_factory=list)
    problem_type: Literal["binary", "multiclass", "regression", "unknown"] = "unknown"
    metric: str = "unknown"
    metric_direction: Literal["maximize", "minimize", "unknown"] = "unknown"
    time_col_hint: str | None = None
    group_col_hint: str | None = None


class IntakeDecision(BaseModel):
    """Structured LLM extraction output for Problem Intake."""

    target_col: str
    id_cols: list[str] = Field(default_factory=list)
    problem_type: Literal["binary", "multiclass", "regression", "unknown"] = "unknown"
    metric: str = "unknown"
    metric_direction: Literal["maximize", "minimize", "unknown"] = "unknown"
    time_col_hint: str | None = None
    group_col_hint: str | None = None


class EDAReport(BaseModel):
    """Compact factual EDA summary emitted by the EDA node."""

    n_rows_train: int
    n_rows_test: int | None = None
    n_features: int
    numeric_cols: list[str] = Field(default_factory=list)
    categorical_cols: list[str] = Field(default_factory=list)
    datetime_cols: list[str] = Field(default_factory=list)
    high_missing_cols: dict[str, float] = Field(default_factory=dict)
    constant_or_id_cols: list[str] = Field(default_factory=list)
    suspected_leakage_cols: list[str] = Field(default_factory=list)
    time_col_candidate: str | None = None
    group_col_candidate: str | None = None
    target_summary: dict[str, Any] = Field(default_factory=dict)
    drift_warnings: list[str] = Field(default_factory=list)
    key_findings: list[str] = Field(default_factory=list)


class CVContractDecision(BaseModel):
    """Structured LLM decision for locking the CV contract."""

    problem_type: Literal["binary", "multiclass", "regression"]
    metric: str
    cv_strategy: Literal["stratified_kfold", "kfold", "group_kfold", "time_series_split"]
    n_splits: int = 5
    group_col: str | None = None
    time_col: str | None = None
    drop_cols: list[str] = Field(default_factory=list)
    rationale: str = ""


class ExperimentPlan(BaseModel):
    """Planned experiment specification produced by Plan & FE (or updated by Repair)."""

    experiment_id: str
    hypothesis: str
    recipe_id: str
    model_family: Literal["lightgbm", "catboost", "xgboost", "ridge", "logistic"]
    execution_mode: Literal["cv_train", "optuna_hpo"] = "cv_train"
    model_params: dict[str, Any] = Field(default_factory=dict)
    optuna_trials: int = 15
    optuna_timeout_sec: int = 300


class PlanDecision(BaseModel):
    """Structured LLM decision emitted after building a recipe in Plan & FE."""

    hypothesis: str
    recipe_id: str
    model_family: Literal["lightgbm", "catboost", "xgboost", "ridge", "logistic"]
    execution_mode: Literal["cv_train", "optuna_hpo"] = "cv_train"
    model_params: dict[str, Any] = Field(default_factory=dict)
    optuna_trials: int = 15


class ReflectionDecision(BaseModel):
    """Structured LLM reflection decision evaluating the latest experiment."""

    lesson_learned: str
    should_continue: bool
    stop_reason: str | None = None


class AgentBudget(BaseModel):
    """Execution, LLM call, repair, and early-stopping budget guardrails."""

    max_iterations: int = 8
    current_iteration: int = 0
    max_llm_calls: int = 60
    llm_calls_used: int = 0
    total_tokens_used: int = 0
    max_repair_retries: int = 2
    current_repair_retries: int = 0
    early_stop_patience: int = 3
    no_improve_streak: int = 0
    max_wall_clock_sec: int = 1800
    started_at: datetime = Field(default_factory=utc_now)


class AgentState(BaseModel):
    """Top-level LangGraph state holding compact summaries and artifact pointers."""

    run_id: str
    problem_spec: ProblemSpec
    eda_report: EDAReport | None = None
    cv_contract: CVContract | None = None
    cv_override: dict[str, Any] | None = None
    recipes: dict[str, RecipeSummary] = Field(default_factory=dict)
    experiments: list[ExperimentRecord] = Field(default_factory=list)
    pending_experiment: ExperimentPlan | None = None
    last_error: str | None = None
    best_experiment_id: str | None = None
    best_score: float | None = None
    lessons_learned: list[str] = Field(default_factory=list)
    budget: AgentBudget = Field(default_factory=AgentBudget)
    next_action: Literal["continue", "repair", "stop"] = "continue"
    blend_result: BlendResult | None = None
    final_report_md: str | None = None
    report_path: str | None = None
