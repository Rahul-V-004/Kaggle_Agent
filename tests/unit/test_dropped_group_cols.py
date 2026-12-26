"""Dropped group columns: usable as recipe groupby keys, never model features (#13)."""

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
