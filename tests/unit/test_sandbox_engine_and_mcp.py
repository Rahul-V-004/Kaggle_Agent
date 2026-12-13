"""Unit tests for CV locking, training, HPO, error inspection, OOF blending, and FastMCP tools."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from sandbox_server import engine, recipes
from sandbox_server.server import create_mcp_server
from sandbox_server.session import SandboxSessionManager


def _make_binary_data(tmp_path: Path, with_test: bool = True) -> tuple[SandboxSessionManager, str]:
    rng = np.random.default_rng(42)
    n = 120
    x1 = rng.normal(size=n)
    x2 = rng.normal(size=n)
    cat = rng.choice(["a", "b", "c"], size=n)
    group = np.repeat(np.arange(24), 5)
    date = pd.date_range("2025-01-01", periods=n, freq="D").astype(str)
    logits = 1.6 * x1 - 0.9 * x2 + (cat == "a").astype(float) * 0.8
    probs = 1.0 / (1.0 + np.exp(-logits))
    target = (probs > 0.5).astype(int)

    train_df = pd.DataFrame(
        {"x1": x1, "x2": x2, "cat": cat, "group_id": group, "date": date, "target": target}
    )
    tr_p = tmp_path / "train.csv"
    train_df.to_csv(tr_p, index=False)

    te_p = None
    if with_test:
        test_df = train_df.drop(columns=["target"]).iloc[:20].copy()
        te_p = tmp_path / "test.csv"
        test_df.to_csv(te_p, index=False)

    sess = SandboxSessionManager(datasets_dir=tmp_path, artifacts_dir=tmp_path / "artifacts")
    meta = sess.register_dataset(str(tr_p), str(te_p) if te_p else None)
    return sess, meta.dataset_id


def test_group_and_time_series_splits_have_zero_leakage(tmp_path: Path) -> None:
    sess, ds_id = _make_binary_data(tmp_path)
    train_df, _ = sess.get_dataset(ds_id)

    grp_contract = engine.lock_cv_strategy(
        sess,
        dataset_id=ds_id,
        target_col="target",
        problem_type="binary",
        metric="roc_auc",
        cv_strategy="group_kfold",
        n_splits=4,
        group_col="group_id",
        drop_cols=["group_id", "date"],
    )
    grp_folds = pd.read_parquet(grp_contract.fold_artifact_path)
    for f in range(4):
        tr_groups = set(train_df.loc[grp_folds[f"fold_{f}"] == "train", "group_id"])
        va_groups = set(train_df.loc[grp_folds[f"fold_{f}"] == "val", "group_id"])
        assert tr_groups.isdisjoint(va_groups)

    ts_contract = engine.lock_cv_strategy(
        sess,
        dataset_id=ds_id,
        target_col="target",
        problem_type="binary",
        metric="roc_auc",
        cv_strategy="time_series_split",
        n_splits=3,
        time_col="date",
    )
    ts_folds = pd.read_parquet(ts_contract.fold_artifact_path)
    parsed_dates = pd.to_datetime(train_df["date"])
    for f in range(3):
        max_tr_date = parsed_dates[ts_folds[f"fold_{f}"] == "train"].max()
        min_va_date = parsed_dates[ts_folds[f"fold_{f}"] == "val"].min()
        assert max_tr_date < min_va_date


def test_end_to_end_cv_optuna_error_slice_and_blend(tmp_path: Path) -> None:
    sess, ds_id = _make_binary_data(tmp_path, with_test=True)
    contract = engine.lock_cv_strategy(
        sess,
        dataset_id=ds_id,
        target_col="target",
        problem_type="binary",
        metric="roc_auc",
        cv_strategy="stratified_kfold",
        n_splits=3,
        drop_cols=["group_id", "date"],
    )

    exp_lgb = engine.run_cv_experiment(
        sess,
        contract_id=contract.contract_id,
        recipe_id=contract.baseline_recipe_id,
        model_family="lightgbm",
        model_params={"n_estimators": 40},
        hypothesis="Baseline LightGBM",
    )
    assert exp_lgb.status == "success"
    assert exp_lgb.cv_score_mean is not None and exp_lgb.cv_score_mean > 0.7
    assert exp_lgb.oof_path and Path(exp_lgb.oof_path).exists()
    assert exp_lgb.test_preds_path and Path(exp_lgb.test_preds_path).exists()

    recipes.add_math_interaction(
        sess,
        base_recipe_id=contract.baseline_recipe_id,
        new_recipe_id="recipe_fe_1",
        output_col="x1_minus_x2",
        col_a="x1",
        op="sub",
        col_b="x2",
    )
    exp_log = engine.run_cv_experiment(
        sess,
        contract_id=contract.contract_id,
        recipe_id="recipe_fe_1",
        model_family="logistic",
        hypothesis="Logistic with x1-x2 interaction",
    )
    assert exp_log.status == "success"
    assert exp_log.delta_vs_best is not None

    exp_opt = engine.run_optuna_tuning(
        sess,
        contract_id=contract.contract_id,
        recipe_id="recipe_fe_1",
        model_family="lightgbm",
        n_trials=2,
        timeout_sec=30,
    )
    assert exp_opt.status == "success"

    err_report = engine.inspect_experiment_errors(sess, exp_lgb.experiment_id)
    assert len(err_report.top_features) > 0
    assert "Experiment" in err_report.summary

    blend = engine.blend_oof_predictions(
        sess,
        contract_id=contract.contract_id,
        experiment_ids=[exp_lgb.experiment_id, exp_log.experiment_id],
        method="optuna_weights",
    )
    assert Path(blend.oof_path).exists()
    assert blend.test_preds_path and Path(blend.test_preds_path).exists()


def test_single_csv_mode_and_regression_ridge(tmp_path: Path) -> None:
    rng = np.random.default_rng(7)
    n = 80
    x1 = rng.normal(size=n)
    x2 = rng.normal(size=n)
    y = 3.0 * x1 - 2.0 * x2 + rng.normal(scale=0.1, size=n)
    df = pd.DataFrame({"x1": x1, "x2": x2, "target": y})
    p = tmp_path / "data.csv"
    df.to_csv(p, index=False)

    sess = SandboxSessionManager(datasets_dir=tmp_path, artifacts_dir=tmp_path / "artifacts")
    meta = sess.register_dataset(str(p), test_path=None)
    contract = engine.lock_cv_strategy(
        sess,
        dataset_id=meta.dataset_id,
        target_col="target",
        problem_type="regression",
        metric="rmse",
        cv_strategy="kfold",
        n_splits=4,
    )
    rec = engine.run_cv_experiment(
        sess,
        contract_id=contract.contract_id,
        recipe_id=contract.baseline_recipe_id,
        model_family="ridge",
    )
    assert rec.status == "success"
    assert rec.cv_score_mean is not None and rec.cv_score_mean < 0.25
    assert rec.test_preds_path is None


async def test_fastmcp_registers_exact_18_tools_and_roundtrips(tmp_path: Path) -> None:
    from fastmcp import Client

    sess, ds_id = _make_binary_data(tmp_path)
    mcp = create_mcp_server(session=sess)
    tools = await mcp.list_tools()
    expected = {
        "inspect_dataset_overview",
        "analyze_missing_and_cardinality",
        "analyze_correlations_and_leakage",
        "inspect_time_and_group_candidates",
        "drop_columns",
        "cast_column_types",
        "add_imputation_step",
        "add_categorical_encoding",
        "add_scaling_or_transform",
        "add_math_interaction",
        "add_datetime_features",
        "add_groupby_aggregation",
        "add_lag_rolling_features",
        "lock_cv_strategy",
        "run_cv_experiment",
        "run_optuna_tuning",
        "inspect_experiment_errors",
        "blend_oof_predictions",
    }
    assert {t.name for t in tools} == expected

    async with Client(mcp) as client:
        res = await client.call_tool(
            "inspect_dataset_overview",
            {"dataset_id": ds_id, "sample_rows": 3, "target_col": "target"},
        )
        assert res.data.n_rows_train == 120
        assert res.data.target_summary["nunique"] == 2


def test_regression_with_missing_target_values(tmp_path: Path) -> None:
    """Regression with NaN in target column should impute and succeed."""
    rng = np.random.default_rng(42)
    n = 100
    x1 = rng.normal(size=n)
    x2 = rng.normal(size=n)
    y = 3.0 * x1 - 2.0 * x2 + rng.normal(scale=0.1, size=n)
    # Introduce NaNs in target
    y[::10] = np.nan
    df = pd.DataFrame({"x1": x1, "x2": x2, "target": y})
    p = tmp_path / "data.csv"
    df.to_csv(p, index=False)

    sess = SandboxSessionManager(datasets_dir=tmp_path, artifacts_dir=tmp_path / "artifacts")
    meta = sess.register_dataset(str(p), test_path=None)
    contract = engine.lock_cv_strategy(
        sess,
        dataset_id=meta.dataset_id,
        target_col="target",
        problem_type="regression",
        metric="rmse",
        cv_strategy="kfold",
        n_splits=4,
    )
    rec = engine.run_cv_experiment(
        sess,
        contract_id=contract.contract_id,
        recipe_id=contract.baseline_recipe_id,
        model_family="ridge",
    )
    assert rec.status == "success"
    assert rec.cv_score_mean is not None


def test_blend_with_nan_oofs_across_experiments(tmp_path: Path) -> None:
    """Blending experiments whose OOFs have NaN at different positions should not crash."""
    rng = np.random.default_rng(42)
    n = 80
    x1 = rng.normal(size=n)
    x2 = rng.normal(size=n)
    y = 3.0 * x1 - 2.0 * x2 + rng.normal(scale=0.1, size=n)
    df = pd.DataFrame({"x1": x1, "x2": x2, "target": y})
    p = tmp_path / "data.csv"
    df.to_csv(p, index=False)

    sess = SandboxSessionManager(datasets_dir=tmp_path, artifacts_dir=tmp_path / "artifacts")
    meta = sess.register_dataset(str(p), test_path=None)
    contract = engine.lock_cv_strategy(
        sess,
        dataset_id=meta.dataset_id,
        target_col="target",
        problem_type="regression",
        metric="rmse",
        cv_strategy="kfold",
        n_splits=4,
    )

    exp_a = engine.run_cv_experiment(
        sess,
        contract_id=contract.contract_id,
        recipe_id=contract.baseline_recipe_id,
        model_family="ridge",
    )

    # Manually inject NaN into experiment B's OOF at different positions than A
    oof_b = np.load(exp_a.oof_path).copy()

    nan_oof_path = sess.artifacts_dir / "oofs" / "nan_oof_test.npy"
    oof_b[:20] = np.nan
    np.save(nan_oof_path, oof_b)

    from sandbox_server.models import ExperimentRecord

    rec_nan = ExperimentRecord(
        experiment_id="exp_nan_test",
        iteration=2,
        contract_id=contract.contract_id,
        recipe_id=contract.baseline_recipe_id,
        model_family="ridge",
        hypothesis="NaN OOF test",
        status="success",
        cv_score_mean=0.5,
        cv_score_std=0.1,
        fold_scores=[0.4, 0.5, 0.5, 0.6],
        oof_path=str(nan_oof_path),
    )
    sess.save_experiment(rec_nan)

    # Blend should not crash despite NaN in one experiment's OOF
    blend = engine.blend_oof_predictions(
        sess,
        contract_id=contract.contract_id,
        experiment_ids=[exp_a.experiment_id, "exp_nan_test"],
        method="optuna_weights",
    )
    assert blend.cv_score is not None


def test_logistic_c_zero_does_not_divide_by_zero(tmp_path: Path) -> None:
    """Logistic with C=0 should not raise ZeroDivisionError."""
    rng = np.random.default_rng(42)
    n = 60
    x1 = rng.normal(size=n)
    x2 = rng.normal(size=n)
    y = ((1.2 * x1 + 0.8 * x2) > 0).astype(int)
    df = pd.DataFrame({"x1": x1, "x2": x2, "target": y})
    p = tmp_path / "data.csv"
    df.to_csv(p, index=False)

    sess = SandboxSessionManager(datasets_dir=tmp_path, artifacts_dir=tmp_path / "artifacts")
    meta = sess.register_dataset(str(p), test_path=None)
    contract = engine.lock_cv_strategy(
        sess,
        dataset_id=meta.dataset_id,
        target_col="target",
        problem_type="binary",
        metric="roc_auc",
        cv_strategy="stratified_kfold",
        n_splits=3,
    )
    rec = engine.run_cv_experiment(
        sess,
        contract_id=contract.contract_id,
        recipe_id=contract.baseline_recipe_id,
        model_family="logistic",
        model_params={"C": 0.0},
    )
    assert rec.status == "success"
    assert rec.cv_score_mean is not None
