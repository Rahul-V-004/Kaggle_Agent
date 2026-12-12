"""Pydantic models for sandbox_server tools, recipes, CV contracts, and experiments."""

from datetime import UTC, datetime
from typing import Any, Literal

from pydantic import BaseModel, Field


def utc_now() -> datetime:
    """Return timezone-aware UTC timestamp."""
    return datetime.now(UTC)


class DatasetRegistrationResult(BaseModel):
    """Metadata returned when a dataset pair is registered with the sandbox."""

    dataset_id: str
    train_path: str
    test_path: str | None = None
    n_rows_train: int
    n_rows_test: int | None = None
    columns: list[str]


class DatasetOverviewResult(BaseModel):
    """Output of inspect_dataset_overview."""

    dataset_id: str
    n_rows_train: int
    n_rows_test: int | None = None
    n_columns: int
    memory_mb: float
    dtypes: dict[str, str]
    target_summary: dict[str, Any] = Field(default_factory=dict)
    sample_rows: list[dict[str, Any]] = Field(default_factory=list)


class ColumnMissingCardinality(BaseModel):
    """Per-column missingness and cardinality statistics."""

    column: str
    dtype: str
    missing_count: int
    missing_pct: float
    nunique: int
    unique_ratio: float
    is_constant: bool
    is_id_candidate: bool


class MissingCardinalityResult(BaseModel):
    """Output of analyze_missing_and_cardinality."""

    dataset_id: str
    n_rows_train: int
    constant_columns: list[str]
    id_candidate_columns: list[str]
    high_missing_columns: dict[str, float]
    columns: list[ColumnMissingCardinality]


class CorrelationsLeakageResult(BaseModel):
    """Output of analyze_correlations_and_leakage."""

    dataset_id: str
    target_col: str
    top_target_correlations: list[tuple[str, float]]
    high_collinearity_pairs: list[tuple[str, str, float]]
    suspected_leakage_columns: list[str]
    train_test_drift_warnings: list[str] = Field(default_factory=list)


class TimeCandidate(BaseModel):
    """Detected datetime or parseable date column."""

    column: str
    source_dtype: str
    min_value: str | None = None
    max_value: str | None = None
    is_monotonic_increasing: bool = False
    parse_success_rate: float


class GroupCandidate(BaseModel):
    """Detected repeated entity ID column suitable for GroupKFold."""

    column: str
    dtype: str
    n_groups: int
    min_group_size: int
    median_group_size: float
    max_group_size: int
    test_overlap_ratio: float | None = None


class TimeGroupCandidatesResult(BaseModel):
    """Output of inspect_time_and_group_candidates."""

    dataset_id: str
    time_candidates: list[TimeCandidate]
    group_candidates: list[GroupCandidate]


class RecipeStep(BaseModel):
    """Single deterministic preprocessing or feature engineering step."""

    step_id: str
    tool_name: str
    params: dict[str, Any]


class RecipeSummary(BaseModel):
    """Versioned recipe definition stored in sandbox artifacts."""

    recipe_id: str
    dataset_id: str
    parent_recipe_id: str | None = None
    steps: list[RecipeStep] = Field(default_factory=list)
    output_columns: list[str] = Field(default_factory=list)
    created_at: datetime = Field(default_factory=utc_now)


class RecipeStepResult(BaseModel):
    """Result returned to the LLM after appending a recipe step."""

    recipe_id: str
    parent_recipe_id: str
    step_applied: RecipeStep
    added_columns: list[str]
    removed_columns: list[str]
    output_columns: list[str]
    preview_rows: list[dict[str, Any]]
    validation_warnings: list[str] = Field(default_factory=list)


class CVContract(BaseModel):
    """Immutable cross-validation contract locked before model training."""

    contract_id: str
    dataset_id: str
    problem_type: Literal["binary", "multiclass", "regression"]
    metric: str
    metric_direction: Literal["maximize", "minimize"]
    cv_strategy: Literal["stratified_kfold", "kfold", "group_kfold", "time_series_split"]
    n_splits: int = 5
    seed: int = 42
    target_col: str
    group_col: str | None = None
    time_col: str | None = None
    dropped_cols: list[str] = Field(default_factory=list)
    fold_artifact_path: str
    baseline_recipe_id: str = "recipe_v0_raw"
    locked_at: datetime = Field(default_factory=utc_now)


class ExperimentRecord(BaseModel):
    """Recorded CV experiment or Optuna HPO result."""

    experiment_id: str
    iteration: int = 0
    contract_id: str
    recipe_id: str
    model_family: str
    hypothesis: str = ""
    status: Literal["success", "failed"]
    cv_score_mean: float | None = None
    cv_score_std: float | None = None
    fold_scores: list[float] = Field(default_factory=list)
    delta_vs_best: float | None = None
    top_features: list[tuple[str, float]] = Field(default_factory=list)
    error_slices_summary: str | None = None
    mlflow_run_id: str | None = None
    oof_path: str | None = None
    test_preds_path: str | None = None
    duration_sec: float = 0.0
    error_message: str | None = None


class ErrorSlice(BaseModel):
    """High-error validation slice for diagnostic guidance."""

    slice_name: str
    n_samples: int
    mean_error: float


class ExperimentErrorsResult(BaseModel):
    """Output of inspect_experiment_errors."""

    experiment_id: str
    metric: str
    cv_score_mean: float
    top_features: list[tuple[str, float]]
    worst_slices: list[ErrorSlice]
    summary: str


class BlendResult(BaseModel):
    """Output of blend_oof_predictions."""

    blend_experiment_id: str
    contract_id: str
    source_experiment_ids: list[str]
    method: str
    weights: dict[str, float]
    cv_score: float
    best_single_cv_score: float
    improved_over_best_single: bool
    oof_path: str
    test_preds_path: str | None = None
    mlflow_run_id: str | None = None
