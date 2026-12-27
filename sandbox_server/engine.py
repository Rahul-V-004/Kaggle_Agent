"""Category C & D: Locked CV execution, Optuna HPO, MLflow, error diagnosis, and OOF blend."""

from __future__ import annotations

import logging
import os
import time
import uuid
from pathlib import Path
from typing import Any, Literal

import mlflow
import numpy as np
import optuna
import pandas as pd
from lightgbm import LGBMClassifier, LGBMRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    log_loss,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    roc_auc_score,
)
from sklearn.model_selection import GroupKFold, KFold, StratifiedKFold, TimeSeriesSplit
from xgboost import XGBClassifier, XGBRegressor

from sandbox_server.models import (
    BlendResult,
    CVContract,
    ErrorSlice,
    ExperimentErrorsResult,
    ExperimentRecord,
    RecipeSummary,
)
from sandbox_server.recipes import FoldSafeRecipeExecutor
from sandbox_server.session import SandboxSessionManager

logger = logging.getLogger(__name__)

try:
    from catboost import CatBoostClassifier, CatBoostRegressor
except Exception:  # pragma: no cover - optional fallback if catboost binary unavailable
    CatBoostClassifier = None
    CatBoostRegressor = None


optuna.logging.set_verbosity(optuna.logging.WARNING)

_MAXIMIZE_METRICS = {"roc_auc", "accuracy", "f1", "r2"}
_MINIMIZE_METRICS = {"rmse", "mae", "mse", "logloss"}


def resolve_metric_direction(metric: str) -> Literal["maximize", "minimize"]:
    m = metric.lower()
    if m in _MAXIMIZE_METRICS:
        return "maximize"
    if m in _MINIMIZE_METRICS:
        return "minimize"
    raise ValueError(
        f"Unsupported metric '{metric}'. Supported: {sorted(_MAXIMIZE_METRICS | _MINIMIZE_METRICS)}"
    )


def _compute_metric(
    metric: str,
    problem_type: str,
    y_true: np.ndarray,
    preds: np.ndarray,
) -> float:
    m = metric.lower()
    if problem_type == "regression":
        if m == "rmse":
            return float(np.sqrt(mean_squared_error(y_true, preds)))
        if m == "mse":
            return float(mean_squared_error(y_true, preds))
        if m == "mae":
            return float(mean_absolute_error(y_true, preds))
        if m == "r2":
            return float(r2_score(y_true, preds))
        raise ValueError(f"Metric '{metric}' is incompatible with regression.")

    if problem_type == "binary":
        probs = np.clip(preds.astype(float), 1e-7, 1.0 - 1e-7)
        if m == "roc_auc":
            return float(roc_auc_score(y_true, probs))
        if m == "logloss":
            return float(log_loss(y_true, probs, labels=[0, 1]))
        labels = (probs >= 0.5).astype(int)
        if m == "accuracy":
            return float(accuracy_score(y_true, labels))
        if m == "f1":
            return float(f1_score(y_true, labels, zero_division=0))
        raise ValueError(f"Metric '{metric}' is incompatible with binary classification.")

    # multiclass
    probs = np.clip(preds.astype(float), 1e-7, 1.0 - 1e-7)
    row_sums = probs.sum(axis=1, keepdims=True)
    probs = np.where(row_sums > 0, probs / row_sums, 1.0 / probs.shape[1])
    if m == "logloss":
        return float(log_loss(y_true, probs, labels=list(range(probs.shape[1]))))
    labels = np.argmax(probs, axis=1)
    if m == "accuracy":
        return float(accuracy_score(y_true, labels))
    if m == "f1":
        return float(f1_score(y_true, labels, average="macro", zero_division=0))
    raise ValueError(f"Metric '{metric}' is incompatible with multiclass classification.")


def _encode_target(y: pd.Series, problem_type: str) -> tuple[np.ndarray, int]:
    if problem_type == "regression":
        return pd.to_numeric(y, errors="raise").to_numpy(dtype=float), 1
    if pd.api.types.is_numeric_dtype(y):
        uniq = sorted(pd.unique(y.dropna()))
        mapping = {val: idx for idx, val in enumerate(uniq)}
        encoded = y.map(mapping).to_numpy(dtype=int)
        return encoded, len(uniq)
    uniq = sorted(y.astype(str).unique().tolist())
    mapping = {val: idx for idx, val in enumerate(uniq)}
    return y.astype(str).map(mapping).to_numpy(dtype=int), len(uniq)


def _prepare_model_matrices(
    X_tr: pd.DataFrame,
    X_va: pd.DataFrame,
    X_te: pd.DataFrame | None,
    model_family: str,
    drop_cols: list[str] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame | None, list[str]]:
    """Convert raw datetime/string/category columns cleanly using train-fold statistics only.

    ``drop_cols`` (the contract's dropped columns) are removed here, after the recipe ran:
    recipes may use them (e.g. as a groupby key), but the model never sees them.
    """
    if drop_cols:
        X_tr = X_tr.drop(columns=[c for c in drop_cols if c in X_tr.columns])
        X_va = X_va.drop(columns=[c for c in drop_cols if c in X_va.columns])
        if X_te is not None:
            X_te = X_te.drop(columns=[c for c in drop_cols if c in X_te.columns])
    tr = X_tr.copy()
    va = X_va.copy()
    te = X_te.copy() if X_te is not None else None

    for col in list(tr.columns):
        if pd.api.types.is_datetime64_any_dtype(tr[col]):
            for frame in (tr, va, te):
                if frame is not None:
                    s = pd.to_datetime(frame[col], errors="coerce")
                    frame[col] = s.astype("int64").where(s.notna(), np.nan) / 1e9
        elif (
            pd.api.types.is_object_dtype(tr[col])
            or pd.api.types.is_string_dtype(tr[col])
            or isinstance(tr[col].dtype, pd.CategoricalDtype)
        ):
            tr_str = tr[col].astype(str).fillna("__MISSING__")
            cats = sorted(tr_str.unique().tolist())
            mapping = {v: i for i, v in enumerate(cats)}
            tr[col] = tr_str.map(mapping).fillna(-1).astype(int)
            va[col] = va[col].astype(str).fillna("__MISSING__").map(mapping).fillna(-1).astype(int)
            if te is not None:
                te[col] = (
                    te[col].astype(str).fillna("__MISSING__").map(mapping).fillna(-1).astype(int)
                )
        else:
            for frame in (tr, va, te):
                if frame is not None:
                    frame[col] = pd.to_numeric(frame[col], errors="coerce").astype(float)

    for col in tr.columns:
        med = float(tr[col].median()) if not tr[col].dropna().empty else 0.0
        for frame in (tr, va, te):
            if frame is not None:
                frame[col] = frame[col].replace([np.inf, -np.inf], np.nan).fillna(med)

    # Assert exact schema parity
    feature_names = [str(c) for c in tr.columns]
    va = va[tr.columns]
    if te is not None:
        missing_te = [c for c in tr.columns if c not in te.columns]
        if missing_te:
            raise ValueError(f"Test set missing transformed columns: {missing_te}")
        te = te[tr.columns]

    for name, frame in (("train_fold", tr), ("val_fold", va), ("test", te)):
        if frame is not None and np.isinf(frame.to_numpy(dtype=float)).any():
            raise ValueError(f"Infinite values detected in {name} matrix after recipe transform.")

    return tr, va, te, feature_names


def _build_estimator(
    model_family: str,
    problem_type: str,
    n_classes: int,
    seed: int,
    model_params: dict[str, Any],
) -> Any:
    params = dict(model_params)
    if model_family == "lightgbm":
        base = {
            "n_estimators": params.pop("n_estimators", 300),
            "learning_rate": params.pop("learning_rate", 0.05),
            "num_leaves": params.pop("num_leaves", 31),
            "subsample": params.pop("subsample", 0.8),
            "colsample_bytree": params.pop("colsample_bytree", 0.8),
            "random_state": seed,
            "n_jobs": 2,
            "verbose": -1,
            **params,
        }
        if problem_type == "regression":
            return LGBMRegressor(**base)
        if problem_type == "multiclass":
            base.setdefault("objective", "multiclass")
            base.setdefault("num_class", n_classes)
        return LGBMClassifier(**base)

    if model_family == "xgboost":
        base = {
            "n_estimators": params.pop("n_estimators", 300),
            "learning_rate": params.pop("learning_rate", 0.05),
            "max_depth": params.pop("max_depth", 6),
            "subsample": params.pop("subsample", 0.8),
            "colsample_bytree": params.pop("colsample_bytree", 0.8),
            "random_state": seed,
            "n_jobs": 2,
            "verbosity": 0,
            **params,
        }
        if problem_type == "regression":
            return XGBRegressor(**base)
        base.setdefault("eval_metric", "mlogloss" if problem_type == "multiclass" else "logloss")
        return XGBClassifier(**base)

    if model_family == "catboost":
        if CatBoostClassifier is None or CatBoostRegressor is None:
            raise RuntimeError("CatBoost is not available in this environment.")
        base = {
            "iterations": params.pop("iterations", 300),
            "learning_rate": params.pop("learning_rate", 0.05),
            "depth": params.pop("depth", 6),
            "random_seed": seed,
            "verbose": 0,
            # Without this, every fit writes logs to ./catboost_info in the working directory.
            "allow_writing_files": False,
            **params,
        }
        if problem_type == "regression":
            return CatBoostRegressor(**base)
        return CatBoostClassifier(**base)

    if model_family == "ridge":
        if problem_type != "regression":
            raise ValueError(
                "Model 'ridge' is only valid for regression. Use 'logistic' for classification."
            )
        return Ridge(alpha=float(params.get("alpha", 1.0)), random_state=seed)

    if model_family == "logistic":
        if problem_type == "regression":
            raise ValueError(
                "Model 'logistic' is only valid for classification. Use 'ridge' for regression."
            )
        log_kwargs: dict[str, Any] = {
            "max_iter": int(params.get("max_iter", 500)),
            "random_state": seed,
        }
        if "alpha" in params:
            log_kwargs["alpha"] = float(params["alpha"])
        elif "C" in params:
            c_val = float(params["C"])
            log_kwargs["alpha"] = 1.0 / c_val if c_val > 0 else 1.0
        return LogisticRegression(**log_kwargs)

    raise ValueError(f"Unsupported model_family '{model_family}'.")


def _configure_mlflow(session: SandboxSessionManager) -> str | None:
    """Point MLflow at the configured server, or at a local SQLite store.

    Returns the artifact location for new experiments: None for a server (it decides),
    a folder under artifacts/ for the local store.
    """
    uri = os.environ.get("MLFLOW_TRACKING_URI")
    if uri and not uri.startswith("file://"):
        # Use configured remote URI only if reachable quickly; otherwise fall back to local
        import urllib.request

        try:
            urllib.request.urlopen(uri, timeout=1.0)
            mlflow.set_tracking_uri(uri)
            return None
        except Exception:
            pass
    # Local fallback: SQLite. MLflow 3.x refuses the plain file store (file:// or ./mlruns)
    # unless MLFLOW_ALLOW_FILE_STORE=true, which left every run unlogged (#8).
    local_dir = (session.artifacts_dir / "mlflow_local").resolve()
    local_dir.mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri(f"sqlite:///{local_dir / 'mlflow.db'}")
    return (local_dir / "artifacts").as_uri()


def _set_mlflow_experiment(session: SandboxSessionManager, contract: CVContract) -> None:
    """Configure tracking and select this dataset's experiment, creating it if needed."""
    artifact_location = _configure_mlflow(session)
    name = f"kaggle_agent_{contract.dataset_id}"
    if artifact_location and mlflow.get_experiment_by_name(name) is None:
        # Keep run files under artifacts/ instead of a ./mlruns in the working directory
        mlflow.create_experiment(name, artifact_location=artifact_location)
    mlflow.set_experiment(name)


def _log_mlflow_experiment(
    session: SandboxSessionManager,
    contract: CVContract,
    record: ExperimentRecord,
    model_params: dict[str, Any],
) -> str | None:
    try:
        _set_mlflow_experiment(session, contract)
        with mlflow.start_run(run_name=record.experiment_id) as run:
            mlflow.log_params(
                {
                    "contract_id": contract.contract_id,
                    "recipe_id": record.recipe_id,
                    "model_family": record.model_family,
                    "cv_strategy": contract.cv_strategy,
                    "n_splits": contract.n_splits,
                    "seed": contract.seed,
                    **{f"model_{k}": v for k, v in model_params.items()},
                }
            )
            if record.cv_score_mean is not None:
                mlflow.log_metric(f"cv_{contract.metric}_mean", record.cv_score_mean)
            if record.cv_score_std is not None:
                mlflow.log_metric(f"cv_{contract.metric}_std", record.cv_score_std)
            for idx, fs in enumerate(record.fold_scores):
                mlflow.log_metric(f"fold_{idx}_{contract.metric}", fs)
            recipe_path = session.artifacts_dir / "recipes" / f"{record.recipe_id}.json"
            if recipe_path.exists():
                mlflow.log_artifact(str(recipe_path))
            return run.info.run_id
    except Exception as exc:
        # Logging must never fail an experiment, but say why instead of failing silently
        logger.warning("MLflow logging skipped for %s: %s", record.experiment_id, exc)
        return None


def lock_cv_strategy(
    session: SandboxSessionManager,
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
    """Validate and freeze CV fold indices + baseline recipe_v0_raw."""
    train_df, _ = session.get_dataset(dataset_id)
    if target_col not in train_df.columns:
        raise ValueError(f"target_col '{target_col}' not found in dataset.")
    if n_splits < 2:
        raise ValueError("n_splits must be >= 2.")

    direction = resolve_metric_direction(metric)
    dropped = list(dict.fromkeys(drop_cols or []))
    if target_col in dropped:
        dropped.remove(target_col)

    y_enc, n_classes = _encode_target(train_df[target_col], problem_type)
    if problem_type == "binary" and n_classes != 2:
        raise ValueError(
            f"Binary problem_type selected, but '{target_col}' has {n_classes} classes."
        )

    folds_df = pd.DataFrame(index=np.arange(len(train_df)))
    for f in range(n_splits):
        folds_df[f"fold_{f}"] = "unused"

    if cv_strategy == "stratified_kfold":
        if problem_type == "regression":
            raise ValueError("stratified_kfold requires binary or multiclass problem_type.")
        splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        splits = splitter.split(train_df, y_enc)
    elif cv_strategy == "kfold":
        splitter = KFold(n_splits=n_splits, shuffle=True, random_state=seed)
        splits = splitter.split(train_df)
    elif cv_strategy == "group_kfold":
        if not group_col or group_col not in train_df.columns:
            raise ValueError(f"group_kfold requires valid group_col; got '{group_col}'.")
        splitter = GroupKFold(n_splits=n_splits)
        splits = splitter.split(train_df, y_enc, groups=train_df[group_col])
    elif cv_strategy == "time_series_split":
        if not time_col or time_col not in train_df.columns:
            raise ValueError(f"time_series_split requires valid time_col; got '{time_col}'.")
        parsed_time = pd.to_datetime(train_df[time_col], errors="coerce")
        order = (
            parsed_time.argsort(kind="mergesort")
            if not parsed_time.isna().all()
            else train_df[time_col].argsort(kind="mergesort")
        )
        ordered_idx = np.asarray(order)
        splitter = TimeSeriesSplit(n_splits=n_splits)
        splits = [(ordered_idx[tr], ordered_idx[va]) for tr, va in splitter.split(ordered_idx)]
    else:
        raise ValueError(f"Unsupported cv_strategy '{cv_strategy}'.")

    for fold_idx, (tr_idx, va_idx) in enumerate(splits):
        folds_df.iloc[tr_idx, fold_idx] = "train"
        folds_df.iloc[va_idx, fold_idx] = "val"

    contract_id = f"cv_{dataset_id}_{uuid.uuid4().hex[:8]}"
    fold_path = session.artifacts_dir / "contracts" / f"{contract_id}_folds.parquet"
    folds_df.to_parquet(fold_path, index=False)

    feature_cols = [c for c in train_df.columns if c != target_col and c not in dropped]
    baseline_recipe_id = f"recipe_v0_raw_{contract_id[-8:]}"
    session.save_recipe(
        RecipeSummary(
            recipe_id=baseline_recipe_id,
            dataset_id=dataset_id,
            parent_recipe_id=None,
            steps=[],
            output_columns=[str(c) for c in feature_cols],
        )
    )

    contract = CVContract(
        contract_id=contract_id,
        dataset_id=dataset_id,
        problem_type=problem_type,
        metric=metric.lower(),
        metric_direction=direction,
        cv_strategy=cv_strategy,
        n_splits=n_splits,
        seed=seed,
        target_col=target_col,
        group_col=group_col,
        time_col=time_col,
        dropped_cols=dropped,
        fold_artifact_path=str(fold_path),
        baseline_recipe_id=baseline_recipe_id,
    )
    session.save_contract(contract)
    return contract


def _extract_feature_importances(
    estimator: Any,
    feature_names: list[str],
) -> np.ndarray:
    if hasattr(estimator, "feature_importances_"):
        return np.asarray(estimator.feature_importances_, dtype=float)
    if hasattr(estimator, "coef_"):
        coef = np.asarray(estimator.coef_, dtype=float)
        return np.abs(coef).mean(axis=0) if coef.ndim > 1 else np.abs(coef)
    return np.zeros(len(feature_names), dtype=float)


def _best_prior_score(session: SandboxSessionManager, contract: CVContract) -> float | None:
    scores: list[float] = []
    for path in (session.artifacts_dir / "experiments").glob("*.json"):
        rec = ExperimentRecord.model_validate_json(path.read_text(encoding="utf-8"))
        if (
            rec.contract_id == contract.contract_id
            and rec.status == "success"
            and rec.cv_score_mean is not None
        ):
            scores.append(rec.cv_score_mean)
    if not scores:
        return None
    return max(scores) if contract.metric_direction == "maximize" else min(scores)


def run_cv_experiment(
    session: SandboxSessionManager,
    contract_id: str,
    recipe_id: str,
    model_family: Literal["lightgbm", "catboost", "xgboost", "ridge", "logistic"],
    model_params: dict[str, Any] | None = None,
    hypothesis: str = "",
) -> ExperimentRecord:
    """Execute a recipe + model strictly inside the locked CV folds."""
    start = time.perf_counter()
    contract = session.get_contract(contract_id)
    recipe = session.get_recipe(recipe_id)
    if recipe.dataset_id != contract.dataset_id:
        raise ValueError("Recipe dataset_id does not match CVContract dataset_id.")

    train_df, test_df = session.get_dataset(contract.dataset_id)
    folds_df = pd.read_parquet(contract.fold_artifact_path)
    params = model_params or {}

    # Recipe inputs: every column except the target. Dropped columns stay available to
    # recipe steps (e.g. groupby keys) and are removed in _prepare_model_matrices.
    base_feature_cols = [c for c in train_df.columns if c != contract.target_col]
    X_raw = train_df[base_feature_cols].copy()
    y_series = train_df[contract.target_col].copy()

    # Handle missing target values: impute with median for regression
    if contract.problem_type == "regression" and y_series.isna().any():
        median_val = float(pd.to_numeric(y_series, errors="coerce").median())
        if pd.isna(median_val):
            median_val = 0.0
        y_series = y_series.fillna(median_val)

    y_enc, n_classes = _encode_target(y_series, contract.problem_type)

    X_test_raw: pd.DataFrame | None = None
    if test_df is not None:
        missing_in_test = [
            c
            for c in base_feature_cols
            if c not in test_df.columns and c not in contract.dropped_cols
        ]
        if missing_in_test:
            raise ValueError(f"test_df is missing required feature columns: {missing_in_test}")
        X_test_raw = test_df[[c for c in base_feature_cols if c in test_df.columns]].copy()

    executor = FoldSafeRecipeExecutor(recipe.steps, target_col=contract.target_col)
    X_pre, X_test_pre = executor.prepare_pre_split(X_raw, X_test_raw)

    if contract.problem_type == "multiclass":
        oof_preds = np.full((len(train_df), n_classes), np.nan, dtype=float)
        test_preds_accum = (
            np.zeros((len(test_df), n_classes), dtype=float) if test_df is not None else None
        )
    else:
        oof_preds = np.full(len(train_df), np.nan, dtype=float)
        test_preds_accum = np.zeros(len(test_df), dtype=float) if test_df is not None else None

    fold_scores: list[float] = []
    importances_accum: np.ndarray | None = None
    last_feature_names: list[str] = []

    for fold_idx in range(contract.n_splits):
        roles = folds_df[f"fold_{fold_idx}"].values
        tr_idx = np.where(roles == "train")[0]
        va_idx = np.where(roles == "val")[0]

        X_tr_f, X_va_f, X_te_f = executor.transform_fold(
            X_pre.iloc[tr_idx],
            pd.Series(y_enc[tr_idx], index=X_pre.index[tr_idx]),
            X_pre.iloc[va_idx],
            X_test_pre,
            seed=contract.seed,
        )
        X_tr_m, X_va_m, X_te_m, feat_names = _prepare_model_matrices(
            X_tr_f, X_va_f, X_te_f, model_family=model_family, drop_cols=contract.dropped_cols
        )
        last_feature_names = feat_names

        est = _build_estimator(
            model_family=model_family,
            problem_type=contract.problem_type,
            n_classes=n_classes,
            seed=contract.seed + fold_idx,
            model_params=params,
        )
        est.fit(X_tr_m, y_enc[tr_idx])

        if contract.problem_type == "regression":
            va_pred = np.asarray(est.predict(X_va_m), dtype=float)
            te_pred = np.asarray(est.predict(X_te_m), dtype=float) if X_te_m is not None else None
        elif contract.problem_type == "binary":
            va_pred = np.asarray(est.predict_proba(X_va_m)[:, 1], dtype=float)
            te_pred = (
                np.asarray(est.predict_proba(X_te_m)[:, 1], dtype=float)
                if X_te_m is not None
                else None
            )
        else:
            va_pred = np.asarray(est.predict_proba(X_va_m), dtype=float)
            te_pred = (
                np.asarray(est.predict_proba(X_te_m), dtype=float) if X_te_m is not None else None
            )

        oof_preds[va_idx] = va_pred
        if test_preds_accum is not None and te_pred is not None:
            test_preds_accum += te_pred / contract.n_splits

        fold_score = _compute_metric(contract.metric, contract.problem_type, y_enc[va_idx], va_pred)
        fold_scores.append(round(fold_score, 6))

        imp = _extract_feature_importances(est, feat_names)
        importances_accum = imp if importances_accum is None else (importances_accum + imp)

    valid_mask = ~np.isnan(oof_preds[:, 0] if oof_preds.ndim == 2 else oof_preds)
    overall_cv = _compute_metric(
        contract.metric, contract.problem_type, y_enc[valid_mask], oof_preds[valid_mask]
    )
    cv_std = float(np.std(fold_scores))

    prior_best = _best_prior_score(session, contract)
    delta = None if prior_best is None else round(overall_cv - prior_best, 6)

    top_features: list[tuple[str, float]] = []
    if importances_accum is not None and last_feature_names:
        mean_imp = importances_accum / contract.n_splits
        pairs = sorted(
            zip(last_feature_names, [round(float(v), 4) for v in mean_imp], strict=True),
            key=lambda x: x[1],
            reverse=True,
        )
        top_features = pairs[:15]

    exp_id = f"exp_{uuid.uuid4().hex[:8]}"
    oof_path = session.artifacts_dir / "oofs" / f"{exp_id}_oof.npy"
    np.save(oof_path, oof_preds)

    test_preds_path: str | None = None
    if test_preds_accum is not None:
        tp = session.artifacts_dir / "oofs" / f"{exp_id}_test.npy"
        np.save(tp, test_preds_accum)
        test_preds_path = str(tp)

    iteration = session.next_experiment_iteration(contract_id)
    record = ExperimentRecord(
        experiment_id=exp_id,
        iteration=iteration,
        contract_id=contract_id,
        recipe_id=recipe_id,
        model_family=model_family,
        hypothesis=hypothesis,
        status="success",
        cv_score_mean=round(overall_cv, 6),
        cv_score_std=round(cv_std, 6),
        fold_scores=fold_scores,
        delta_vs_best=delta,
        top_features=top_features,
        oof_path=str(oof_path),
        test_preds_path=test_preds_path,
        duration_sec=round(time.perf_counter() - start, 3),
    )
    record.mlflow_run_id = _log_mlflow_experiment(session, contract, record, params)
    session.save_experiment(record)
    return record


def run_optuna_tuning(
    session: SandboxSessionManager,
    contract_id: str,
    recipe_id: str,
    model_family: Literal["lightgbm", "catboost", "xgboost"],
    n_trials: int = 15,
    timeout_sec: int = 300,
    seed: int = 42,
) -> ExperimentRecord:
    """Tune hyperparameters with Optuna inside locked CV folds and save best full run."""
    contract = session.get_contract(contract_id)
    recipe = session.get_recipe(recipe_id)
    train_df, _ = session.get_dataset(contract.dataset_id)
    folds_df = pd.read_parquet(contract.fold_artifact_path)

    base_feature_cols = [c for c in train_df.columns if c != contract.target_col]
    X_raw = train_df[base_feature_cols].copy()
    y_enc, n_classes = _encode_target(train_df[contract.target_col], contract.problem_type)
    executor = FoldSafeRecipeExecutor(recipe.steps, target_col=contract.target_col)
    X_pre, _ = executor.prepare_pre_split(X_raw, None)

    # Precompute fold matrices once so Optuna trials execute fast without leaking across folds
    cached_folds: list[tuple[pd.DataFrame, np.ndarray, pd.DataFrame, np.ndarray]] = []
    for fold_idx in range(contract.n_splits):
        roles = folds_df[f"fold_{fold_idx}"].values
        tr_idx = np.where(roles == "train")[0]
        va_idx = np.where(roles == "val")[0]
        X_tr_f, X_va_f, _ = executor.transform_fold(
            X_pre.iloc[tr_idx],
            pd.Series(y_enc[tr_idx], index=X_pre.index[tr_idx]),
            X_pre.iloc[va_idx],
            None,
            seed=contract.seed,
        )
        X_tr_m, X_va_m, _, _ = _prepare_model_matrices(
            X_tr_f, X_va_f, None, model_family=model_family, drop_cols=contract.dropped_cols
        )
        cached_folds.append((X_tr_m, y_enc[tr_idx], X_va_m, y_enc[va_idx]))

    def objective(trial: optuna.Trial) -> float:
        if model_family == "lightgbm":
            params = {
                "n_estimators": trial.suggest_int("n_estimators", 100, 600),
                "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.2, log=True),
                "num_leaves": trial.suggest_int("num_leaves", 15, 63),
                "min_child_samples": trial.suggest_int("min_child_samples", 5, 50),
                "subsample": trial.suggest_float("subsample", 0.6, 1.0),
                "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
            }
        elif model_family == "xgboost":
            params = {
                "n_estimators": trial.suggest_int("n_estimators", 100, 600),
                "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.2, log=True),
                "max_depth": trial.suggest_int("max_depth", 3, 8),
                "subsample": trial.suggest_float("subsample", 0.6, 1.0),
                "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
            }
        else:
            params = {
                "iterations": trial.suggest_int("iterations", 150, 600),
                "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.2, log=True),
                "depth": trial.suggest_int("depth", 4, 8),
            }

        scores: list[float] = []
        for f_idx, (X_tr_m, y_tr, X_va_m, y_va) in enumerate(cached_folds):
            est = _build_estimator(
                model_family, contract.problem_type, n_classes, contract.seed + f_idx, params
            )
            est.fit(X_tr_m, y_tr)
            if contract.problem_type == "regression":
                pred = np.asarray(est.predict(X_va_m), dtype=float)
            elif contract.problem_type == "binary":
                pred = np.asarray(est.predict_proba(X_va_m)[:, 1], dtype=float)
            else:
                pred = np.asarray(est.predict_proba(X_va_m), dtype=float)
            scores.append(_compute_metric(contract.metric, contract.problem_type, y_va, pred))
        return float(np.mean(scores))

    study = optuna.create_study(
        direction=contract.metric_direction,
        sampler=optuna.samplers.TPESampler(seed=seed),
    )
    study.optimize(objective, n_trials=max(1, n_trials), timeout=max(10, timeout_sec))

    return run_cv_experiment(
        session=session,
        contract_id=contract_id,
        recipe_id=recipe_id,
        model_family=model_family,
        model_params=study.best_params,
        hypothesis=f"Optuna HPO ({len(study.trials)} trials) best params: {study.best_params}",
    )


def inspect_experiment_errors(
    session: SandboxSessionManager,
    experiment_id: str,
    top_n_features: int = 15,
    top_n_slices: int = 5,
) -> ExperimentErrorsResult:
    """Return top feature importances and highest-error validation slices."""
    record = session.get_experiment(experiment_id)
    contract = session.get_contract(record.contract_id)
    if not record.oof_path or not Path(record.oof_path).exists():
        raise FileNotFoundError(f"OOF predictions not found for experiment '{experiment_id}'.")

    train_df, _ = session.get_dataset(contract.dataset_id)
    oof = np.load(record.oof_path)
    y_series = train_df[contract.target_col].copy()

    # Handle missing target values for regression
    if contract.problem_type == "regression" and y_series.isna().any():
        median_val = float(pd.to_numeric(y_series, errors="coerce").median())
        if pd.isna(median_val):
            median_val = 0.0
        y_series = y_series.fillna(median_val)

    y_enc, _ = _encode_target(y_series, contract.problem_type)
    valid_mask = ~np.isnan(oof[:, 0] if oof.ndim == 2 else oof)

    y_valid = y_enc[valid_mask]
    oof_valid = oof[valid_mask]
    if contract.problem_type == "regression":
        errors = np.abs(y_valid - oof_valid)
    elif contract.problem_type == "binary":
        probs = np.clip(oof_valid, 1e-7, 1.0 - 1e-7)
        errors = -(y_valid * np.log(probs) + (1 - y_valid) * np.log(1 - probs))
    else:
        probs = np.clip(oof_valid, 1e-7, 1.0 - 1e-7)
        errors = -np.log(probs[np.arange(len(y_valid)), y_valid])

    df_valid = train_df.loc[valid_mask].copy()
    df_valid["__err"] = errors

    slices: list[ErrorSlice] = []
    candidate_cols = [
        c
        for c in train_df.columns
        if c != contract.target_col
        and c not in contract.dropped_cols
        and 2 <= train_df[c].nunique() <= 20
    ]
    for col in candidate_cols[:5]:
        grp = df_valid.groupby(col, dropna=False)["__err"].agg(["count", "mean"])
        for val, row in grp.iterrows():
            if int(row["count"]) >= 5:
                slices.append(
                    ErrorSlice(
                        slice_name=f"{col}={val}",
                        n_samples=int(row["count"]),
                        mean_error=round(float(row["mean"]), 5),
                    )
                )
    slices.sort(key=lambda s: s.mean_error, reverse=True)
    worst_slices = slices[:top_n_slices]

    summary = (
        f"Experiment {experiment_id} ({record.model_family}, "
        f"{contract.metric}={record.cv_score_mean}): "
        f"mean_row_error={float(np.nanmean(errors)):.5f}; "
        f"worst_slices={[f'{s.slice_name} ({s.mean_error})' for s in worst_slices[:3]]}"
    )

    return ExperimentErrorsResult(
        experiment_id=experiment_id,
        metric=contract.metric,
        cv_score_mean=record.cv_score_mean or 0.0,
        top_features=record.top_features[:top_n_features],
        worst_slices=worst_slices,
        summary=summary,
    )


def blend_oof_predictions(
    session: SandboxSessionManager,
    contract_id: str,
    experiment_ids: list[str],
    method: Literal["optuna_weights", "ridge_meta", "rank_average"] = "optuna_weights",
) -> BlendResult:
    """Blend multiple saved OOF prediction arrays on the exact locked CV folds."""
    if len(experiment_ids) < 2:
        raise ValueError("Provide at least 2 experiment_ids to blend.")
    contract = session.get_contract(contract_id)
    train_df, _ = session.get_dataset(contract.dataset_id)
    y_enc, _ = _encode_target(train_df[contract.target_col], contract.problem_type)

    records = [session.get_experiment(eid) for eid in experiment_ids]
    oofs: list[np.ndarray] = []
    tests: list[np.ndarray | None] = []
    single_scores: list[float] = []

    for rec in records:
        if rec.contract_id != contract_id:
            raise ValueError(f"Experiment '{rec.experiment_id}' belongs to another contract.")
        if not rec.oof_path:
            raise ValueError(f"Experiment '{rec.experiment_id}' has no OOF predictions.")
        oofs.append(np.load(rec.oof_path))
        tests.append(np.load(rec.test_preds_path) if rec.test_preds_path else None)
        if rec.cv_score_mean is not None:
            single_scores.append(rec.cv_score_mean)

    valid_mask = np.ones(len(train_df), dtype=bool)
    for o in oofs:
        o_flat = o[:, 0] if o.ndim == 2 else o
        valid_mask &= ~np.isnan(o_flat)
    y_valid = y_enc[valid_mask]
    best_single = (
        max(single_scores) if contract.metric_direction == "maximize" else min(single_scores)
    )

    n_models = len(records)
    weights = np.full(n_models, 1.0 / n_models)

    if method == "rank_average":
        if oofs[0].ndim == 2:
            raise ValueError("rank_average currently supports 1D regression/binary OOFs.")
        ranked_oofs = [pd.Series(o[valid_mask]).rank(pct=True).to_numpy(dtype=float) for o in oofs]
        blended_valid = np.mean(ranked_oofs, axis=0)
        blended_oof = np.full_like(oofs[0], np.nan, dtype=float)
        blended_oof[valid_mask] = blended_valid
        blended_test = None
        if all(t is not None for t in tests):
            ranked_te = [
                pd.Series(t).rank(pct=True).to_numpy(dtype=float) for t in tests if t is not None
            ]
            blended_test = np.mean(ranked_te, axis=0)
    elif method == "ridge_meta":
        if oofs[0].ndim == 2:
            raise ValueError("ridge_meta currently supports 1D regression/binary OOFs.")
        folds_df = pd.read_parquet(contract.fold_artifact_path)
        X_meta = np.column_stack([o for o in oofs])
        blended_oof = np.full_like(oofs[0], np.nan, dtype=float)
        te_stack = (
            np.column_stack([t for t in tests if t is not None])
            if all(t is not None for t in tests)
            else None
        )
        blended_test = np.zeros(len(te_stack), dtype=float) if te_stack is not None else None
        coef_accum = np.zeros(n_models, dtype=float)

        for fold_idx in range(contract.n_splits):
            roles = folds_df[f"fold_{fold_idx}"].values
            tr_idx = np.where((roles == "train") & valid_mask)[0]
            va_idx = np.where((roles == "val") & valid_mask)[0]
            if contract.problem_type == "regression":
                meta = Ridge(alpha=1.0, random_state=contract.seed)
                meta.fit(X_meta[tr_idx], y_enc[tr_idx])
                blended_oof[va_idx] = meta.predict(X_meta[va_idx])
                if blended_test is not None and te_stack is not None:
                    blended_test += meta.predict(te_stack) / contract.n_splits
                coef_accum += np.asarray(meta.coef_, dtype=float) / contract.n_splits
            else:
                meta = LogisticRegression(max_iter=500, random_state=contract.seed)
                meta.fit(X_meta[tr_idx], y_enc[tr_idx])
                blended_oof[va_idx] = meta.predict_proba(X_meta[va_idx])[:, 1]
                if blended_test is not None and te_stack is not None:
                    blended_test += meta.predict_proba(te_stack)[:, 1] / contract.n_splits
                coef_accum += np.asarray(meta.coef_[0], dtype=float) / contract.n_splits
        weights = coef_accum
    else:
        # optuna_weights on valid OOF rows
        def obj(trial: optuna.Trial) -> float:
            raw_w = np.array([trial.suggest_float(f"w_{i}", 0.0, 1.0) for i in range(n_models)])
            s = float(raw_w.sum())
            w = raw_w / s if s > 0 else np.full(n_models, 1.0 / n_models)
            blend_v = sum(w[i] * oofs[i][valid_mask] for i in range(n_models))
            return _compute_metric(contract.metric, contract.problem_type, y_valid, blend_v)

        study = optuna.create_study(
            direction=contract.metric_direction,
            sampler=optuna.samplers.TPESampler(seed=contract.seed),
        )
        study.optimize(obj, n_trials=40)
        raw_w = np.array([study.best_params[f"w_{i}"] for i in range(n_models)])
        weights = raw_w / raw_w.sum() if raw_w.sum() > 0 else weights
        blended_oof = sum(weights[i] * oofs[i] for i in range(n_models))
        blended_test = (
            sum(weights[i] * tests[i] for i in range(n_models))  # type: ignore[operator]
            if all(t is not None for t in tests)
            else None
        )

    cv_score = _compute_metric(
        contract.metric, contract.problem_type, y_valid, blended_oof[valid_mask]
    )
    improved = (
        cv_score > best_single
        if contract.metric_direction == "maximize"
        else cv_score < best_single
    )

    blend_id = f"blend_{uuid.uuid4().hex[:8]}"
    oof_path = session.artifacts_dir / "oofs" / f"{blend_id}_oof.npy"
    np.save(oof_path, blended_oof)

    test_path_str: str | None = None
    if blended_test is not None:
        tp = session.artifacts_dir / "oofs" / f"{blend_id}_test.npy"
        np.save(tp, blended_test)
        test_path_str = str(tp)

    weights_dict = {rec.experiment_id: round(float(weights[i]), 4) for i, rec in enumerate(records)}

    mlflow_run_id: str | None = None
    try:
        _set_mlflow_experiment(session, contract)
        with mlflow.start_run(run_name=blend_id) as run:
            mlflow.log_params({"method": method, "sources": ",".join(experiment_ids)})
            mlflow.log_metric(f"cv_{contract.metric}_blend", cv_score)
            mlflow_run_id = run.info.run_id
    except Exception as exc:
        logger.warning("MLflow logging skipped for blend %s: %s", blend_id, exc)

    return BlendResult(
        blend_experiment_id=blend_id,
        contract_id=contract_id,
        source_experiment_ids=experiment_ids,
        method=method,
        weights=weights_dict,
        cv_score=round(cv_score, 6),
        best_single_cv_score=round(best_single, 6),
        improved_over_best_single=improved,
        oof_path=str(oof_path),
        test_preds_path=test_path_str,
        mlflow_run_id=mlflow_run_id,
    )
