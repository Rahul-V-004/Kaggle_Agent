"""Dropped group columns: usable as recipe groupby keys, never model features (#13).

Tests verify that dropped columns (e.g. patient_id under group_kfold) can be used
as recipe groupby keys but never reach the model as features.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from sandbox_server import engine, recipes
from sandbox_server.session import SandboxSessionManager


def _grouped_session(tmp_path):
    """40 patients x 4 visits, label fixed per patient; 30 train patients, 10 test."""
    rng = np.random.default_rng(0)
    rows = []
    for pid in range(40):
        level = rng.normal()
        for visit in range(4):
            rows.append(
                {
                    "patient_id": f"P{pid:03d}",
                    "visit": visit,
                    "x": level + rng.normal(scale=0.3),
                    "target": int(level > 0),
                }
            )
    df = pd.DataFrame(rows)
    is_test = df["patient_id"] >= "P030"
    df[~is_test].to_csv(tmp_path / "train.csv", index=False)
    df[is_test].drop(columns=["target"]).to_csv(tmp_path / "test.csv", index=False)

    sess = SandboxSessionManager(datasets_dir=tmp_path, artifacts_dir=tmp_path / "artifacts")
    reg = sess.register_dataset(str(tmp_path / "train.csv"), str(tmp_path / "test.csv"))
    contract = engine.lock_cv_strategy(
        sess,
        dataset_id=reg.dataset_id,
        target_col="target",
        problem_type="binary",
        metric="roc_auc",
        cv_strategy="group_kfold",
        n_splits=3,
        group_col="patient_id",
        drop_cols=["patient_id"],
    )
    return sess, contract


def _feature_names(rec) -> list[str]:
    return [name for name, _ in rec.top_features]


def test_groupby_on_dropped_group_col_within_split(tmp_path) -> None:
    sess, contract = _grouped_session(tmp_path)

    res = recipes.add_groupby_aggregation(
        sess,
        base_recipe_id=contract.baseline_recipe_id,
        new_recipe_id="recipe_patient_mean",
        group_cols=["patient_id"],
        value_col="x",
        aggs=["mean"],
        scope="within_split",
    )
    assert "patient_id" not in res.output_columns
    assert any(c.startswith("x_by_patient_id") for c in res.added_columns)
    assert not any("within_split" in w for w in res.validation_warnings)

    for recipe_id in (contract.baseline_recipe_id, res.recipe_id):
        rec = engine.run_cv_experiment(
            sess, contract_id=contract.contract_id, recipe_id=recipe_id, model_family="lightgbm"
        )
        assert rec.status == "success", rec.error_message
        assert "patient_id" not in _feature_names(rec)


def test_lookup_scope_on_dropped_group_col_warns(tmp_path) -> None:
    sess, contract = _grouped_session(tmp_path)

    res = recipes.add_groupby_aggregation(
        sess,
        base_recipe_id=contract.baseline_recipe_id,
        new_recipe_id="recipe_patient_lookup",
        group_cols=["patient_id"],
        value_col="x",
        aggs=["mean"],
        scope="train_only_lookup",
    )
    assert any("within_split" in w for w in res.validation_warnings)


def test_groupby_dropped_col_then_scale_and_train(tmp_path) -> None:
    """Group by dropped patient_id, then scale the aggregated feature, then train."""
    sess, contract = _grouped_session(tmp_path)

    # Group by dropped patient_id with within_split
    res = recipes.add_groupby_aggregation(
        sess,
        base_recipe_id=contract.baseline_recipe_id,
        new_recipe_id="recipe_patient_mean",
        group_cols=["patient_id"],
        value_col="x",
        aggs=["mean"],
        scope="within_split",
    )
    assert "patient_id" not in res.output_columns
    assert any(c.startswith("x_by_patient_id_mean") for c in res.added_columns)

    # Scale the new aggregated feature
    res2 = recipes.add_scaling_or_transform(
        sess,
        base_recipe_id="recipe_patient_mean",
        new_recipe_id="recipe_patient_mean_scaled",
        columns=["x_by_patient_id_mean"],
        method="standard",
    )
    assert "x_by_patient_id_mean" in res2.output_columns
    assert "patient_id" not in res2.output_columns

    # Train: patient_id must never appear as a model feature
    rec = engine.run_cv_experiment(
        sess,
        contract_id=contract.contract_id,
        recipe_id="recipe_patient_mean_scaled",
        model_family="lightgbm",
    )
    assert rec.status == "success", rec.error_message
    assert not any(name == "patient_id" for name, _ in rec.top_features)


def test_prepare_model_matrices_removes_dropped_cols(tmp_path) -> None:
    """_prepare_model_matrices must drop contract.dropped_cols from the model matrix."""
    sess, contract = _grouped_session(tmp_path)

    # Build a recipe with patient_id as groupby key, then train
    recipes.add_groupby_aggregation(
        sess,
        base_recipe_id=contract.baseline_recipe_id,
        new_recipe_id="recipe_patient_mean",
        group_cols=["patient_id"],
        value_col="x",
        aggs=["mean"],
        scope="within_split",
    )

    # Get the fold split to inspect _prepare_model_matrices output
    train_df, test_df = sess.get_dataset(contract.dataset_id)
    folds_df = pd.read_parquet(contract.fold_artifact_path)

    roles = folds_df["fold_0"].values
    tr_idx = roles == "train"
    va_idx = roles == "val"

    # Prepare pre-split matrices (recipe applied)
    X_raw = train_df[[c for c in train_df.columns if c != contract.target_col]].copy()
    X_test_raw = (
        test_df[[c for c in test_df.columns if c != contract.target_col]].copy()
        if test_df is not None
        else None
    )

    executor = recipes.FoldSafeRecipeExecutor(
        sess.get_recipe("recipe_patient_mean").steps, target_col=contract.target_col
    )
    X_pre, X_test_pre = executor.prepare_pre_split(X_raw, X_test_raw)

    # Transform one fold through _prepare_model_matrices with drop_cols
    from sandbox_server.engine import _prepare_model_matrices

    X_tr_f = X_pre.iloc[tr_idx]
    X_va_f = X_pre.iloc[va_idx]
    X_te_f = X_test_pre

    tr_m, va_m, te_m, feat_names = _prepare_model_matrices(
        X_tr_f, X_va_f, X_te_f, model_family="lightgbm", drop_cols=contract.dropped_cols
    )

    assert "patient_id" not in feat_names
    assert "patient_id" not in tr_m.columns
    assert "patient_id" not in va_m.columns
    if te_m is not None:
        assert "patient_id" not in te_m.columns
