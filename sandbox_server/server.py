"""FastMCP Streamable HTTP server exposing the 18 stage-scoped ML tools."""

from __future__ import annotations

import os
from typing import Any, Literal

from fastmcp import FastMCP
from starlette.requests import Request
from starlette.responses import JSONResponse

from sandbox_server import engine, inspection, recipes
from sandbox_server.models import (
    BlendResult,
    CorrelationsLeakageResult,
    CVContract,
    DatasetOverviewResult,
    ExperimentErrorsResult,
    ExperimentRecord,
    MissingCardinalityResult,
    RecipeStepResult,
    TimeGroupCandidatesResult,
)
from sandbox_server.session import SandboxSessionManager


def create_mcp_server(session: SandboxSessionManager | None = None) -> FastMCP:
    """Create and configure the FastMCP server with all 18 ML execution tools."""
    sess = session or SandboxSessionManager(
        enforce_datasets_root=os.environ.get("SANDBOX_ENFORCE_DATASETS_ROOT", "false").lower()
        == "true"
    )

    mcp = FastMCP("ml-sandbox")

    @mcp.custom_route("/health", methods=["GET"])
    async def health(_: Request) -> JSONResponse:
        return JSONResponse({"status": "ok", "service": "ml-sandbox"})

    @mcp.custom_route("/datasets/register", methods=["POST"])
    async def register_dataset_http(request: Request) -> JSONResponse:
        payload = await request.json()
        meta = sess.register_dataset(
            train_path=payload["train_path"],
            test_path=payload.get("test_path"),
            dataset_id=payload.get("dataset_id"),
        )
        return JSONResponse(meta.model_dump(mode="json"))

    # === Category A: Dataset Inspection (Read-Only, 4 tools) ===

    @mcp.tool()
    def inspect_dataset_overview(
        dataset_id: str,
        sample_rows: int = 5,
        target_col: str | None = None,
    ) -> DatasetOverviewResult:
        """Inspect dataset dimensions, dtypes, memory, optional target stats, and sample rows."""
        return inspection.inspect_dataset_overview(
            sess, dataset_id=dataset_id, sample_rows=sample_rows, target_col=target_col
        )

    @mcp.tool()
    def analyze_missing_and_cardinality(dataset_id: str) -> MissingCardinalityResult:
        """Analyze missing value counts/rates, cardinality, constants, and ID candidates."""
        return inspection.analyze_missing_and_cardinality(sess, dataset_id=dataset_id)

    @mcp.tool()
    def analyze_correlations_and_leakage(
        dataset_id: str,
        target_col: str,
        top_k: int = 20,
    ) -> CorrelationsLeakageResult:
        """Check target correlations, collinearity pairs, leakage suspects, and train/test drift."""
        return inspection.analyze_correlations_and_leakage(
            sess, dataset_id=dataset_id, target_col=target_col, top_k=top_k
        )

    @mcp.tool()
    def inspect_time_and_group_candidates(dataset_id: str) -> TimeGroupCandidatesResult:
        """Detect datetime columns and entity ID columns for TimeSeriesSplit or GroupKFold."""
        return inspection.inspect_time_and_group_candidates(sess, dataset_id=dataset_id)

    # === Category B: Preprocessing & Feature Engineering Recipes (9 tools) ===

    @mcp.tool()
    def drop_columns(
        base_recipe_id: str,
        new_recipe_id: str,
        columns: list[str],
        reason: str = "",
    ) -> RecipeStepResult:
        """Drop specified columns from base_recipe_id and save as new_recipe_id."""
        return recipes.drop_columns(
            sess,
            base_recipe_id=base_recipe_id,
            new_recipe_id=new_recipe_id,
            columns=columns,
            reason=reason,
        )

    @mcp.tool()
    def cast_column_types(
        base_recipe_id: str,
        new_recipe_id: str,
        casts: dict[str, Literal["int", "float", "str", "category", "datetime"]],
    ) -> RecipeStepResult:
        """Cast specified columns to target dtypes and save as new_recipe_id."""
        return recipes.cast_column_types(
            sess, base_recipe_id=base_recipe_id, new_recipe_id=new_recipe_id, casts=casts
        )

    @mcp.tool()
    def add_imputation_step(
        base_recipe_id: str,
        new_recipe_id: str,
        columns: list[str],
        strategy: Literal["median", "mean", "most_frequent", "constant"],
        fill_value: str | float | None = None,
        add_indicator: bool = False,
    ) -> RecipeStepResult:
        """Add fold-safe missing value imputation step (fitted strictly on each training fold)."""
        return recipes.add_imputation_step(
            sess,
            base_recipe_id=base_recipe_id,
            new_recipe_id=new_recipe_id,
            columns=columns,
            strategy=strategy,
            fill_value=fill_value,
            add_indicator=add_indicator,
        )

    @mcp.tool()
    def add_categorical_encoding(
        base_recipe_id: str,
        new_recipe_id: str,
        columns: list[str],
        method: Literal["onehot", "ordinal", "frequency", "target_oof"],
        max_categories: int = 30,
    ) -> RecipeStepResult:
        """Add fold-safe categorical encoding (onehot, ordinal, frequency, or OOF target enc)."""
        return recipes.add_categorical_encoding(
            sess,
            base_recipe_id=base_recipe_id,
            new_recipe_id=new_recipe_id,
            columns=columns,
            method=method,
            max_categories=max_categories,
        )

    @mcp.tool()
    def add_scaling_or_transform(
        base_recipe_id: str,
        new_recipe_id: str,
        columns: list[str],
        method: Literal["standard", "robust", "minmax", "log1p", "clip_quantiles"],
    ) -> RecipeStepResult:
        """Add numeric scaling or transform step (stateful methods fit on training folds)."""
        return recipes.add_scaling_or_transform(
            sess,
            base_recipe_id=base_recipe_id,
            new_recipe_id=new_recipe_id,
            columns=columns,
            method=method,
        )

    @mcp.tool()
    def add_math_interaction(
        base_recipe_id: str,
        new_recipe_id: str,
        output_col: str,
        col_a: str,
        op: Literal["add", "sub", "mul", "div_safe"],
        col_b: str | None = None,
        scalar: float | None = None,
    ) -> RecipeStepResult:
        """Create a deterministic arithmetic feature combining col_a with col_b or scalar."""
        return recipes.add_math_interaction(
            sess,
            base_recipe_id=base_recipe_id,
            new_recipe_id=new_recipe_id,
            output_col=output_col,
            col_a=col_a,
            op=op,
            col_b=col_b,
            scalar=scalar,
        )

    @mcp.tool()
    def add_datetime_features(
        base_recipe_id: str,
        new_recipe_id: str,
        column: str,
        parts: list[
            Literal["year", "month", "day", "dayofweek", "hour", "is_weekend", "dayofyear"]
        ],
        cyclical: bool = False,
    ) -> RecipeStepResult:
        """Extract calendar parts (and optional sin/cos cyclical features) from a datetime col."""
        return recipes.add_datetime_features(
            sess,
            base_recipe_id=base_recipe_id,
            new_recipe_id=new_recipe_id,
            column=column,
            parts=parts,
            cyclical=cyclical,
        )

    @mcp.tool()
    def add_groupby_aggregation(
        base_recipe_id: str,
        new_recipe_id: str,
        group_cols: list[str],
        value_col: str,
        aggs: list[Literal["mean", "std", "min", "max", "count", "nunique"]],
        scope: Literal["within_split", "train_only_lookup"] = "train_only_lookup",
    ) -> RecipeStepResult:
        """Add group-by aggregation features of a value column.

        scope='train_only_lookup': aggregates fit on the training fold, looked up by key for
        validation/test rows (for keys that repeat across rows in every split, e.g. a store).
        scope='within_split': each split aggregates its own rows (features only, no target).
        Use it for group/ID keys that never repeat across folds, e.g. patient_id under
        group_kfold; dropped group columns can be used as group_cols.
        """
        return recipes.add_groupby_aggregation(
            sess,
            base_recipe_id=base_recipe_id,
            new_recipe_id=new_recipe_id,
            group_cols=group_cols,
            value_col=value_col,
            aggs=aggs,
            scope=scope,
        )

    @mcp.tool()
    def add_lag_rolling_features(
        base_recipe_id: str,
        new_recipe_id: str,
        time_col: str,
        value_col: str,
        group_cols: list[str] | None = None,
        lags: list[int] | None = None,
        rolling_windows: list[int] | None = None,
        agg: Literal["mean", "std", "min", "max"] = "mean",
    ) -> RecipeStepResult:
        """Add past-shifted lag/rolling features sorted by time (forbids target_col)."""
        return recipes.add_lag_rolling_features(
            sess,
            base_recipe_id=base_recipe_id,
            new_recipe_id=new_recipe_id,
            time_col=time_col,
            value_col=value_col,
            group_cols=group_cols,
            lags=lags,
            rolling_windows=rolling_windows,
            agg=agg,
        )

    # === Category C: Validation, Training & HPO (3 tools) ===

    @mcp.tool()
    def lock_cv_strategy(
        dataset_id: str,
        target_col: str,
        problem_type: Literal["binary", "multiclass", "regression"],
        metric: str,
        cv_strategy: Literal["stratified_kfold", "kfold", "group_kfold", "time_series_split"],
        n_splits: int = 5,
        group_col: str | None = None,
        time_col: str | None = None,
        drop_cols: list[str] | None = None,
        seed: int = 42,
    ) -> CVContract:
        """Freeze immutable CV split indices, dropped cols, metric, and recipe_v0_raw."""
        return engine.lock_cv_strategy(
            sess,
            dataset_id=dataset_id,
            target_col=target_col,
            problem_type=problem_type,
            metric=metric,
            cv_strategy=cv_strategy,
            n_splits=n_splits,
            group_col=group_col,
            time_col=time_col,
            drop_cols=drop_cols,
            seed=seed,
        )

    @mcp.tool()
    def run_cv_experiment(
        contract_id: str,
        recipe_id: str,
        model_family: Literal["lightgbm", "catboost", "xgboost", "ridge", "logistic"],
        model_params: dict[str, Any] | None = None,
        hypothesis: str = "",
    ) -> ExperimentRecord:
        """Execute a recipe + model strictly in locked CV folds and save OOF/test preds."""
        return engine.run_cv_experiment(
            sess,
            contract_id=contract_id,
            recipe_id=recipe_id,
            model_family=model_family,
            model_params=model_params,
            hypothesis=hypothesis,
        )

    @mcp.tool()
    def run_optuna_tuning(
        contract_id: str,
        recipe_id: str,
        model_family: Literal["lightgbm", "catboost", "xgboost"],
        n_trials: int = 15,
        timeout_sec: int = 300,
        seed: int = 42,
    ) -> ExperimentRecord:
        """Tune hyperparameters with Optuna inside locked CV folds and record the best full run."""
        return engine.run_optuna_tuning(
            sess,
            contract_id=contract_id,
            recipe_id=recipe_id,
            model_family=model_family,
            n_trials=n_trials,
            timeout_sec=timeout_sec,
            seed=seed,
        )

    # === Category D: Diagnosis & Ensembling (2 tools) ===

    @mcp.tool()
    def inspect_experiment_errors(
        experiment_id: str,
        top_n_features: int = 15,
        top_n_slices: int = 5,
    ) -> ExperimentErrorsResult:
        """Inspect top feature importances and highest-error validation slices."""
        return engine.inspect_experiment_errors(
            sess,
            experiment_id=experiment_id,
            top_n_features=top_n_features,
            top_n_slices=top_n_slices,
        )

    @mcp.tool()
    def blend_oof_predictions(
        contract_id: str,
        experiment_ids: list[str],
        method: Literal["optuna_weights", "ridge_meta", "rank_average"] = "optuna_weights",
    ) -> BlendResult:
        """Blend saved OOF predictions across diverse experiments on the locked CV folds."""
        return engine.blend_oof_predictions(
            sess,
            contract_id=contract_id,
            experiment_ids=experiment_ids,
            method=method,
        )

    return mcp


def main() -> None:
    """Run FastMCP Streamable HTTP server."""
    host = os.environ.get("SANDBOX_HOST", "0.0.0.0")
    port = int(os.environ.get("SANDBOX_PORT", "8001"))
    mcp = create_mcp_server()
    mcp.run(transport="streamable-http", host=host, port=port)


if __name__ == "__main__":
    main()
