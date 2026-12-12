"""Unit tests for Category B fold-safe preprocessing and feature engineering recipes."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from sandbox_server import engine, recipes
from sandbox_server.recipes import FoldSafeRecipeExecutor
from sandbox_server.session import SandboxSessionManager


def _make_session_with_data(tmp_path) -> tuple[SandboxSessionManager, str, str]:
    train_df = pd.DataFrame(
        {
            "date": pd.date_range("2025-01-01", periods=20, freq="D").astype(str),
            "group": ["A"] * 10 + ["B"] * 10,
            "num": [float(i) if i % 4 != 0 else np.nan for i in range(1, 21)],
            "denom": [float(i % 3) for i in range(20)],
            "cat": ["x", "y", "x", "z"] * 5,
            "target": [0, 1] * 10,
        }
    )
    test_df = pd.DataFrame(
        {
            "date": pd.date_range("2025-01-21", periods=4, freq="D").astype(str),
            "group": ["A", "B", "C", "A"],
            "num": [100.0, np.nan, 200.0, 300.0],
            "denom": [1.0, 0.0, 2.0, 3.0],
            "cat": ["x", "unseen_cat", "y", "z"],
        }
    )
    tr_p = tmp_path / "train.csv"
    te_p = tmp_path / "test.csv"
    train_df.to_csv(tr_p, index=False)
    test_df.to_csv(te_p, index=False)

    sess = SandboxSessionManager(datasets_dir=tmp_path, artifacts_dir=tmp_path / "artifacts")
    meta = sess.register_dataset(str(tr_p), str(te_p))
    contract = engine.lock_cv_strategy(
        sess,
        dataset_id=meta.dataset_id,
        target_col="target",
        problem_type="binary",
        metric="roc_auc",
        cv_strategy="stratified_kfold",
        n_splits=4,
    )
    return sess, meta.dataset_id, contract.baseline_recipe_id


def test_stateful_steps_fit_strictly_on_train_fold_without_leakage() -> None:
    X_tr = pd.DataFrame({"num": [10.0, 20.0, np.nan], "cat": ["A", "A", "B"]})
    y_tr = pd.Series([0.0, 1.0, 0.0])
    # Drastically different validation distribution to expose any leakage
    X_va = pd.DataFrame({"num": [1000.0, np.nan], "cat": ["A", "UNSEEN"]})
    X_te = pd.DataFrame({"num": [np.nan], "cat": ["UNSEEN"]})

    steps = [
        recipes.RecipeStep(
            step_id="s1",
            tool_name="add_imputation_step",
            params={"columns": ["num"], "strategy": "mean", "add_indicator": True},
        ),
        recipes.RecipeStep(
            step_id="s2",
            tool_name="add_scaling_or_transform",
            params={"columns": ["num"], "method": "standard"},
        ),
        recipes.RecipeStep(
            step_id="s3",
            tool_name="add_groupby_aggregation",
            params={
                "group_cols": ["cat"],
                "value_col": "num",
                "aggs": ["mean"],
                "scope": "train_only_lookup",
            },
        ),
        recipes.RecipeStep(
            step_id="s4",
            tool_name="add_categorical_encoding",
            params={"columns": ["cat"], "method": "target_oof"},
        ),
    ]
    executor = FoldSafeRecipeExecutor(steps, target_col="target")
    tr_out, va_out, te_out = executor.transform_fold(X_tr, y_tr, X_va, X_te, seed=42)

    assert te_out is not None
    # Train mean before scaling: (10 + 20 + 15) / 3 = 15.0; val NaN gets 15.0 -> scaled 0.0
    assert np.isclose(va_out["num"].iloc[1], 0.0)
    assert np.isclose(te_out["num"].iloc[0], 0.0)
    assert va_out["num_isna"].tolist() == [0, 1]
    # Unseen category in val/test gets global train mean (1/3) for target encoding
    assert np.isclose(va_out["cat_te"].iloc[1], 1.0 / 3.0)
    assert np.isclose(te_out["cat_te"].iloc[0], 1.0 / 3.0)


def test_lag_rolling_rejects_target_and_carries_over_train_tail(tmp_path) -> None:
    sess, _, base_id = _make_session_with_data(tmp_path)

    with pytest.raises(ValueError, match="Target leakage guard"):
        recipes.add_lag_rolling_features(
            sess,
            base_recipe_id=base_id,
            new_recipe_id="bad_lag",
            time_col="date",
            value_col="target",
            group_cols=["group"],
            lags=[1],
        )

    res = recipes.add_lag_rolling_features(
        sess,
        base_recipe_id=base_id,
        new_recipe_id="recipe_lag",
        time_col="date",
        value_col="denom",
        group_cols=["group"],
        lags=[1],
        rolling_windows=[2],
        agg="mean",
    )
    assert "denom_lag_1" in res.added_columns
    assert "denom_roll2_mean" in res.added_columns

    # Verify prepare_pre_split carries train tail for group A/B into test row 0/1
    train_df, test_df = sess.get_dataset(sess.get_recipe("recipe_lag").dataset_id)
    executor = FoldSafeRecipeExecutor(sess.get_recipe("recipe_lag").steps, target_col="target")
    X_tr_pre, X_te_pre = executor.prepare_pre_split(train_df.drop(columns=["target"]), test_df)
    assert X_te_pre is not None
    # Group A last train row denom = 9 % 3 = 0.0; Group B last train row denom = 19 % 3 = 1.0
    assert X_te_pre.loc[0, "denom_lag_1"] == 0.0
    assert X_te_pre.loc[1, "denom_lag_1"] == 1.0
    # Unseen group C has no history -> NaN
    assert pd.isna(X_te_pre.loc[2, "denom_lag_1"])
    # Second Group A row in test (index 3) sees first Group A row in test (denom=1.0)
    assert X_te_pre.loc[3, "denom_lag_1"] == 1.0


def test_math_and_datetime_recipe_chain(tmp_path) -> None:
    sess, _, base_id = _make_session_with_data(tmp_path)
    r1 = recipes.add_math_interaction(
        sess,
        base_recipe_id=base_id,
        new_recipe_id="r1",
        output_col="num_per_denom",
        col_a="num",
        op="div_safe",
        col_b="denom",
    )
    assert "num_per_denom" in r1.added_columns
    r2 = recipes.add_datetime_features(
        sess,
        base_recipe_id="r1",
        new_recipe_id="r2",
        column="date",
        parts=["dayofweek", "is_weekend"],
        cyclical=True,
    )
    assert "date_dayofweek_sin" in r2.added_columns
    assert "date_is_weekend" in r2.added_columns
