"""Category B: Fold-safe preprocessing and feature engineering recipes."""

from __future__ import annotations

import warnings
from typing import Any, Literal

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold

from sandbox_server.models import RecipeStep, RecipeStepResult, RecipeSummary
from sandbox_server.session import SandboxSessionManager, sanitize_rows

ImputeStrategy = Literal["median", "mean", "most_frequent", "constant"]
EncodeMethod = Literal["onehot", "ordinal", "frequency", "target_oof"]
ScaleMethod = Literal["standard", "robust", "minmax", "log1p", "clip_quantiles"]
MathOp = Literal["add", "sub", "mul", "div_safe"]
DatetimePart = Literal["year", "month", "day", "dayofweek", "hour", "is_weekend", "dayofyear"]
AggFunc = Literal["mean", "std", "min", "max", "count", "nunique"]
RollingAgg = Literal["mean", "std", "min", "max"]


def _ensure_columns_exist(df: pd.DataFrame, cols: list[str], step_name: str) -> None:
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise ValueError(
            f"[{step_name}] Missing column(s): {missing}. Available: {list(df.columns)}"
        )


def _apply_cast(df: pd.DataFrame, casts: dict[str, str]) -> pd.DataFrame:
    df = df.copy()
    _ensure_columns_exist(df, list(casts.keys()), "cast_column_types")
    for col, target_type in casts.items():
        if target_type == "int":
            num = pd.to_numeric(df[col], errors="coerce")
            df[col] = num.round().astype("Int64") if num.isna().any() else num.astype(int)
        elif target_type == "float":
            df[col] = pd.to_numeric(df[col], errors="coerce").astype(float)
        elif target_type == "str":
            df[col] = df[col].astype(str)
        elif target_type == "category":
            df[col] = df[col].astype("category")
        elif target_type == "datetime":
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                df[col] = pd.to_datetime(df[col], errors="coerce")
        else:
            raise ValueError(f"Unsupported cast type '{target_type}' for column '{col}'.")
    return df


def _apply_math_interaction(df: pd.DataFrame, params: dict[str, Any]) -> pd.DataFrame:
    df = df.copy()
    col_a = params["col_a"]
    col_b = params.get("col_b")
    scalar = params.get("scalar")
    op = params["op"]
    output_col = params["output_col"]

    _ensure_columns_exist(df, [col_a], "add_math_interaction")
    if (col_b is None) == (scalar is None):
        raise ValueError("Provide exactly one of 'col_b' or 'scalar' for add_math_interaction.")

    a = pd.to_numeric(df[col_a], errors="coerce").astype(float)
    if col_b is not None:
        _ensure_columns_exist(df, [col_b], "add_math_interaction")
        b = pd.to_numeric(df[col_b], errors="coerce").astype(float)
    else:
        b = float(scalar)

    if op == "add":
        res = a + b
    elif op == "sub":
        res = a - b
    elif op == "mul":
        res = a * b
    elif op == "div_safe":
        if isinstance(b, pd.Series):
            safe_b = b.where(b != 0.0, np.nan)
        else:
            safe_b = np.nan if b == 0.0 else b
        res = a / safe_b
    else:
        raise ValueError(f"Unsupported math op '{op}'.")

    df[output_col] = res.replace([np.inf, -np.inf], np.nan)
    return df


def _apply_datetime_features(df: pd.DataFrame, params: dict[str, Any]) -> pd.DataFrame:
    df = df.copy()
    col = params["column"]
    parts: list[str] = params["parts"]
    cyclical: bool = bool(params.get("cyclical", False))
    _ensure_columns_exist(df, [col], "add_datetime_features")

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        dt = pd.to_datetime(df[col], errors="coerce")

    periods = {"month": 12.0, "day": 31.0, "dayofweek": 7.0, "hour": 24.0, "dayofyear": 366.0}
    for part in parts:
        out_name = f"{col}_{part}"
        if part == "year":
            vals = dt.dt.year
        elif part == "month":
            vals = dt.dt.month
        elif part == "day":
            vals = dt.dt.day
        elif part == "dayofweek":
            vals = dt.dt.day_of_week
        elif part == "hour":
            vals = dt.dt.hour
        elif part == "is_weekend":
            vals = (dt.dt.day_of_week >= 5).astype(float)
        elif part == "dayofyear":
            vals = dt.dt.dayofyear
        else:
            raise ValueError(f"Unsupported datetime part '{part}'.")

        df[out_name] = vals.astype(float)
        if cyclical and part in periods:
            period = periods[part]
            radians = 2.0 * np.pi * (df[out_name] / period)
            df[f"{out_name}_sin"] = np.sin(radians)
            df[f"{out_name}_cos"] = np.cos(radians)
    return df


def _compute_groupby_df(
    source_df: pd.DataFrame,
    group_cols: list[str],
    value_col: str,
    aggs: list[str],
) -> tuple[pd.DataFrame, list[str], dict[str, float]]:
    _ensure_columns_exist(source_df, [*group_cols, value_col], "add_groupby_aggregation")
    grouped = source_df.groupby(group_cols, dropna=False)[value_col]
    agg_df = grouped.agg(aggs).reset_index()
    prefix = f"{value_col}_by_{'_'.join(group_cols)}"
    new_cols: list[str] = []
    defaults: dict[str, float] = {}
    rename_map: dict[str, str] = {}
    for agg in aggs:
        col_name = f"{prefix}_{agg}"
        rename_map[agg] = col_name
        new_cols.append(col_name)
        if agg in {"count", "nunique"}:
            defaults[col_name] = 0.0
        elif agg == "std":
            defaults[col_name] = 0.0
        else:
            fallback = pd.to_numeric(source_df[value_col], errors="coerce").mean()
            defaults[col_name] = 0.0 if pd.isna(fallback) else float(fallback)
    agg_df = agg_df.rename(columns=rename_map)
    return agg_df, new_cols, defaults


def _apply_groupby_within_split(df: pd.DataFrame, params: dict[str, Any]) -> pd.DataFrame:
    df = df.copy()
    group_cols: list[str] = params["group_cols"]
    value_col: str = params["value_col"]
    aggs: list[str] = params["aggs"]
    agg_df, new_cols, defaults = _compute_groupby_df(df, group_cols, value_col, aggs)
    merged = df.merge(agg_df, on=group_cols, how="left")
    merged.index = df.index
    for col_name in new_cols:
        merged[col_name] = merged[col_name].fillna(defaults[col_name]).astype(float)
    return merged


def _compute_lag_rolling_single(
    df: pd.DataFrame,
    params: dict[str, Any],
    history_tail_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Compute past-shifted (shift>=1) lag & rolling features, optionally carrying over tail."""
    time_col: str = params["time_col"]
    value_col: str = params["value_col"]
    group_cols: list[str] = params.get("group_cols", [])
    lags: list[int] = params.get("lags", [1, 7])
    rolling_windows: list[int] = params.get("rolling_windows", [])
    agg: str = params.get("agg", "mean")

    _ensure_columns_exist(df, [time_col, value_col, *group_cols], "add_lag_rolling_features")

    work = df.copy()
    work["__is_target_slice"] = 1
    work["__orig_pos"] = np.arange(len(work))

    if history_tail_df is not None and not history_tail_df.empty:
        tail = history_tail_df.copy()
        tail["__is_target_slice"] = 0
        tail["__orig_pos"] = -1
        needed_cols = list(dict.fromkeys([*work.columns]))
        for c in needed_cols:
            if c not in tail.columns:
                tail[c] = np.nan
        combined = pd.concat([tail[needed_cols], work[needed_cols]], ignore_index=True)
    else:
        combined = work

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        combined["__sort_time"] = pd.to_datetime(combined[time_col], errors="coerce")
    if combined["__sort_time"].isna().all():
        combined["__sort_time"] = combined[time_col]

    sort_keys = [*group_cols, "__sort_time", "__is_target_slice", "__orig_pos"]
    combined = combined.sort_values(sort_keys, kind="mergesort").reset_index(drop=True)
    vals = pd.to_numeric(combined[value_col], errors="coerce").astype(float)
    combined["__lag_src"] = vals

    if group_cols:
        grp = combined.groupby(group_cols, dropna=False, sort=False)["__lag_src"]
        for lag in lags:
            if lag < 1:
                raise ValueError("Lag values must be >= 1 to prevent current-row leakage.")
            combined[f"{value_col}_lag_{lag}"] = grp.shift(lag)
        shifted = grp.shift(1)
        for win in rolling_windows:
            if win < 1:
                raise ValueError("Rolling windows must be >= 1.")
            rolled = shifted.groupby(
                [combined[g] for g in group_cols], dropna=False, sort=False
            ).rolling(win, min_periods=1)
            res = getattr(rolled, agg)().reset_index(level=list(range(len(group_cols))), drop=True)
            combined[f"{value_col}_roll{win}_{agg}"] = res.values
    else:
        for lag in lags:
            if lag < 1:
                raise ValueError("Lag values must be >= 1 to prevent current-row leakage.")
            combined[f"{value_col}_lag_{lag}"] = combined["__lag_src"].shift(lag)
        shifted = combined["__lag_src"].shift(1)
        for win in rolling_windows:
            if win < 1:
                raise ValueError("Rolling windows must be >= 1.")
            combined[f"{value_col}_roll{win}_{agg}"] = getattr(
                shifted.rolling(win, min_periods=1), agg
            )()

    out = combined[combined["__is_target_slice"] == 1].sort_values("__orig_pos").copy()
    out = out.drop(columns=["__is_target_slice", "__orig_pos", "__sort_time", "__lag_src"])
    out.index = df.index
    return out


class FoldSafeRecipeExecutor:
    """Executes a RecipeSummary cleanly across stateless steps and per-fold stateful steps."""

    STATEFUL_TOOLS = {
        "add_imputation_step",
        "add_categorical_encoding",
        "add_scaling_or_transform",
        "add_groupby_aggregation",
    }

    def __init__(self, steps: list[RecipeStep], target_col: str | None = None) -> None:
        self.steps = steps
        self.target_col = target_col

    def _run_stateless_step(
        self,
        step: RecipeStep,
        df: pd.DataFrame,
        history_tail: pd.DataFrame | None = None,
    ) -> pd.DataFrame:
        name = step.tool_name
        p = step.params
        if name == "drop_columns":
            to_drop = [c for c in p["columns"] if c in df.columns]
            return df.drop(columns=to_drop)
        if name == "cast_column_types":
            return _apply_cast(df, p["casts"])
        if name == "add_math_interaction":
            return _apply_math_interaction(df, p)
        if name == "add_datetime_features":
            return _apply_datetime_features(df, p)
        if name == "add_lag_rolling_features":
            if self.target_col and p["value_col"] == self.target_col:
                raise ValueError(
                    f"Target leakage guard: lag/rolling cannot target '{self.target_col}'."
                )
            return _compute_lag_rolling_single(df, p, history_tail_df=history_tail)
        if name == "add_scaling_or_transform" and p["method"] == "log1p":
            df = df.copy()
            _ensure_columns_exist(df, p["columns"], name)
            for col in p["columns"]:
                s = pd.to_numeric(df[col], errors="coerce").astype(float)
                df[col] = np.sign(s) * np.log1p(np.abs(s))
            return df
        if name == "add_groupby_aggregation" and p.get("scope") == "within_split":
            return _apply_groupby_within_split(df, p)
        return df

    def _is_stateful(self, step: RecipeStep) -> bool:
        if step.tool_name == "add_scaling_or_transform" and step.params.get("method") == "log1p":
            return False
        if (
            step.tool_name == "add_groupby_aggregation"
            and step.params.get("scope") == "within_split"
        ):
            return False
        return step.tool_name in self.STATEFUL_TOOLS

    def _fit_transform_stateful(
        self,
        step: RecipeStep,
        X_tr: pd.DataFrame,
        y_tr: pd.Series | None,
        X_va: pd.DataFrame,
        X_te: pd.DataFrame | None,
        seed: int,
    ) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame | None]:
        name = step.tool_name
        p = step.params
        X_tr = X_tr.copy()
        X_va = X_va.copy()
        X_te = X_te.copy() if X_te is not None else None

        if name == "add_imputation_step":
            cols = p["columns"]
            strategy = p["strategy"]
            fill_value = p.get("fill_value")
            add_indicator = bool(p.get("add_indicator", False))
            _ensure_columns_exist(X_tr, cols, name)
            for col in cols:
                if add_indicator:
                    for frame in (X_tr, X_va, X_te):
                        if frame is not None:
                            frame[f"{col}_isna"] = frame[col].isna().astype(int)
                if strategy == "median":
                    val = pd.to_numeric(X_tr[col], errors="coerce").median()
                    fill = 0.0 if pd.isna(val) else float(val)
                elif strategy == "mean":
                    val = pd.to_numeric(X_tr[col], errors="coerce").mean()
                    fill = 0.0 if pd.isna(val) else float(val)
                elif strategy == "most_frequent":
                    mode = X_tr[col].dropna().mode()
                    fill = mode.iloc[0] if not mode.empty else "MISSING"
                elif strategy == "constant":
                    fill = (
                        fill_value
                        if fill_value is not None
                        else (0 if pd.api.types.is_numeric_dtype(X_tr[col]) else "MISSING")
                    )
                else:
                    raise ValueError(f"Unsupported imputation strategy '{strategy}'.")

                for frame in (X_tr, X_va, X_te):
                    if frame is not None:
                        if isinstance(frame[col].dtype, pd.CategoricalDtype):
                            if fill not in frame[col].cat.categories:
                                frame[col] = frame[col].cat.add_categories([fill])
                        frame[col] = frame[col].fillna(fill)
            return X_tr, X_va, X_te

        if name == "add_categorical_encoding":
            cols = p["columns"]
            method = p["method"]
            max_cats = int(p.get("max_categories", 30))
            _ensure_columns_exist(X_tr, cols, name)

            for col in cols:
                tr_str = X_tr[col].astype(str).fillna("__MISSING__")
                va_str = X_va[col].astype(str).fillna("__MISSING__")
                te_str = X_te[col].astype(str).fillna("__MISSING__") if X_te is not None else None

                if method == "onehot":
                    top_cats = list(tr_str.value_counts().head(max_cats).index)
                    for cat in top_cats:
                        safe_cat = "".join(ch if ch.isalnum() else "_" for ch in cat)[:32]
                        new_col = f"{col}__oh_{safe_cat}"
                        X_tr[new_col] = (tr_str == cat).astype(int)
                        X_va[new_col] = (va_str == cat).astype(int)
                        if X_te is not None and te_str is not None:
                            X_te[new_col] = (te_str == cat).astype(int)
                    other_col = f"{col}__oh_OTHER"
                    X_tr[other_col] = (~tr_str.isin(top_cats)).astype(int)
                    X_va[other_col] = (~va_str.isin(top_cats)).astype(int)
                    if X_te is not None and te_str is not None:
                        X_te[other_col] = (~te_str.isin(top_cats)).astype(int)
                    for frame in (X_tr, X_va, X_te):
                        if frame is not None:
                            frame.drop(columns=[col], inplace=True)

                elif method == "ordinal":
                    cats = sorted(tr_str.unique().tolist())
                    mapping = {cat: idx for idx, cat in enumerate(cats)}
                    X_tr[col] = tr_str.map(mapping).fillna(-1).astype(int)
                    X_va[col] = va_str.map(mapping).fillna(-1).astype(int)
                    if X_te is not None and te_str is not None:
                        X_te[col] = te_str.map(mapping).fillna(-1).astype(int)

                elif method == "frequency":
                    freq = tr_str.value_counts(normalize=True).to_dict()
                    X_tr[f"{col}_freq"] = tr_str.map(freq).fillna(0.0).astype(float)
                    X_va[f"{col}_freq"] = va_str.map(freq).fillna(0.0).astype(float)
                    if X_te is not None and te_str is not None:
                        X_te[f"{col}_freq"] = te_str.map(freq).fillna(0.0).astype(float)

                elif method == "target_oof":
                    if y_tr is None:
                        raise ValueError("target_oof encoding requires target values.")
                    if pd.api.types.is_numeric_dtype(y_tr):
                        y_num = y_tr.astype(float)
                    else:
                        if y_tr.nunique(dropna=True) != 2:
                            raise ValueError(
                                "target_oof currently supports numeric or binary targets."
                            )
                        y_num = pd.Series(
                            pd.factorize(y_tr, sort=True)[0], index=y_tr.index, dtype=float
                        )

                    global_mean = float(y_num.mean())
                    smooth = 10.0
                    oof_encoded = pd.Series(global_mean, index=X_tr.index, dtype=float)
                    if len(X_tr) >= 5:
                        inner_kf = KFold(
                            n_splits=min(5, len(X_tr)), shuffle=True, random_state=seed
                        )
                        for in_tr_idx, in_va_idx in inner_kf.split(X_tr):
                            sub_x = tr_str.iloc[in_tr_idx]
                            sub_y = y_num.iloc[in_tr_idx]
                            stats = sub_y.groupby(sub_x).agg(["count", "mean"])
                            smoothed = (stats["count"] * stats["mean"] + smooth * global_mean) / (
                                stats["count"] + smooth
                            )
                            oof_encoded.iloc[in_va_idx] = (
                                tr_str.iloc[in_va_idx].map(smoothed).fillna(global_mean).values
                            )

                    full_stats = y_num.groupby(tr_str).agg(["count", "mean"])
                    full_map = (full_stats["count"] * full_stats["mean"] + smooth * global_mean) / (
                        full_stats["count"] + smooth
                    )
                    out_col = f"{col}_te"
                    X_tr[out_col] = oof_encoded.astype(float)
                    X_va[out_col] = va_str.map(full_map).fillna(global_mean).astype(float)
                    if X_te is not None and te_str is not None:
                        X_te[out_col] = te_str.map(full_map).fillna(global_mean).astype(float)
                else:
                    raise ValueError(f"Unsupported encoding method '{method}'.")

            return X_tr, X_va, X_te

        if name == "add_scaling_or_transform":
            cols = p["columns"]
            method = p["method"]
            _ensure_columns_exist(X_tr, cols, name)
            for col in cols:
                tr_s = pd.to_numeric(X_tr[col], errors="coerce").astype(float)
                va_s = pd.to_numeric(X_va[col], errors="coerce").astype(float)
                te_s = (
                    pd.to_numeric(X_te[col], errors="coerce").astype(float)
                    if X_te is not None
                    else None
                )
                if method == "standard":
                    mu = float(tr_s.mean()) if not tr_s.dropna().empty else 0.0
                    sd = float(tr_s.std(ddof=0)) if not tr_s.dropna().empty else 1.0
                    sd = sd if sd > 1e-12 else 1.0
                    fn = lambda s, m=mu, d=sd: (s - m) / d  # noqa: E731
                elif method == "robust":
                    med = float(tr_s.median()) if not tr_s.dropna().empty else 0.0
                    q75 = float(tr_s.quantile(0.75)) if not tr_s.dropna().empty else 1.0
                    q25 = float(tr_s.quantile(0.25)) if not tr_s.dropna().empty else 0.0
                    iqr = (q75 - q25) if (q75 - q25) > 1e-12 else 1.0
                    fn = lambda s, m=med, d=iqr: (s - m) / d  # noqa: E731
                elif method == "minmax":
                    lo = float(tr_s.min()) if not tr_s.dropna().empty else 0.0
                    hi = float(tr_s.max()) if not tr_s.dropna().empty else 1.0
                    span = (hi - lo) if (hi - lo) > 1e-12 else 1.0
                    fn = lambda s, low=lo, d=span: (s - low) / d  # noqa: E731
                elif method == "clip_quantiles":
                    lo = float(tr_s.quantile(0.01)) if not tr_s.dropna().empty else 0.0
                    hi = float(tr_s.quantile(0.99)) if not tr_s.dropna().empty else 1.0
                    fn = lambda s, low=lo, high=hi: s.clip(lower=low, upper=high)  # noqa: E731
                else:
                    raise ValueError(f"Unsupported scaling method '{method}'.")

                X_tr[col] = fn(tr_s)
                X_va[col] = fn(va_s)
                if X_te is not None and te_s is not None:
                    X_te[col] = fn(te_s)
            return X_tr, X_va, X_te

        if name == "add_groupby_aggregation":
            group_cols = p["group_cols"]
            value_col = p["value_col"]
            aggs = p["aggs"]
            agg_df, new_cols, defaults = _compute_groupby_df(X_tr, group_cols, value_col, aggs)

            def _merge_fill(frame: pd.DataFrame) -> pd.DataFrame:
                idx = frame.index
                merged = frame.merge(agg_df, on=group_cols, how="left")
                merged.index = idx
                for c in new_cols:
                    merged[c] = merged[c].fillna(defaults[c]).astype(float)
                return merged

            X_tr = _merge_fill(X_tr)
            X_va = _merge_fill(X_va)
            if X_te is not None:
                X_te = _merge_fill(X_te)
            return X_tr, X_va, X_te

        raise ValueError(f"Unknown stateful step '{name}'.")

    def prepare_pre_split(
        self,
        X_full_train: pd.DataFrame,
        X_test: pd.DataFrame | None,
    ) -> tuple[pd.DataFrame, pd.DataFrame | None]:
        """Run stateless steps before fold splitting (with train-tail carry-over for test lags)."""
        cur_tr = X_full_train.copy()
        cur_te = X_test.copy() if X_test is not None else None
        for step in self.steps:
            if self._is_stateful(step):
                continue
            if step.tool_name == "add_lag_rolling_features":
                max_lookback = max(
                    [*step.params.get("lags", [1]), *step.params.get("rolling_windows", [1]), 1]
                )
                if cur_te is not None:
                    group_cols = step.params.get("group_cols", [])
                    if group_cols:
                        tail = cur_tr.groupby(group_cols, dropna=False, sort=False).tail(
                            max_lookback
                        )
                    else:
                        tail = cur_tr.tail(max_lookback)
                    cur_te = self._run_stateless_step(step, cur_te, history_tail=tail)
                cur_tr = self._run_stateless_step(step, cur_tr)
            else:
                cur_tr = self._run_stateless_step(step, cur_tr)
                if cur_te is not None:
                    cur_te = self._run_stateless_step(step, cur_te)
        return cur_tr, cur_te

    def transform_fold(
        self,
        X_train_pre: pd.DataFrame,
        y_train: pd.Series,
        X_val_pre: pd.DataFrame,
        X_test_pre: pd.DataFrame | None,
        seed: int = 42,
    ) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame | None]:
        """Fit stateful steps strictly on X_train_pre and transform val & test consistently."""
        X_tr = X_train_pre.copy()
        X_va = X_val_pre.copy()
        X_te = X_test_pre.copy() if X_test_pre is not None else None

        for step in self.steps:
            if not self._is_stateful(step):
                continue
            X_tr, X_va, X_te = self._fit_transform_stateful(
                step, X_tr, y_train, X_va, X_te, seed=seed
            )
        return X_tr, X_va, X_te

    def preview(
        self,
        X_sample: pd.DataFrame,
        y_sample: pd.Series | None = None,
        seed: int = 42,
    ) -> pd.DataFrame:
        """Execute full recipe end-to-end on a small sample to validate schema & preview."""
        cur = X_sample.copy()
        for step in self.steps:
            if self._is_stateful(step):
                cur, _, _ = self._fit_transform_stateful(
                    step, cur, y_sample, cur.head(0), None, seed=seed
                )
            else:
                cur = self._run_stateless_step(step, cur)
        return cur


def _append_recipe_step(
    session: SandboxSessionManager,
    base_recipe_id: str,
    new_recipe_id: str,
    tool_name: str,
    params: dict[str, Any],
) -> RecipeStepResult:
    """Create new versioned recipe from base_recipe_id, validate on sample, and persist."""
    base_recipe = session.get_recipe(base_recipe_id)
    train_df, test_df = session.get_dataset(base_recipe.dataset_id)

    # Check if a CVContract exists to drop locked dropped_cols / target_col in preview
    target_col: str | None = None
    dropped_cols: list[str] = []
    for contract_file in (session.artifacts_dir / "contracts").glob("*.json"):
        from sandbox_server.models import CVContract

        c = CVContract.model_validate_json(contract_file.read_text(encoding="utf-8"))
        if c.dataset_id == base_recipe.dataset_id:
            target_col = c.target_col
            dropped_cols = c.dropped_cols
            break

    # Recipe steps see every column except the target, so dropped columns (group keys,
    # IDs) can still be used, e.g. as groupby keys. The engine removes dropped columns
    # right before modelling, and they are left out of the reported output columns.
    feature_cols = [c for c in train_df.columns if c != target_col]
    sample_n = min(len(train_df), 100)
    X_sample = train_df[feature_cols].head(sample_n).copy()
    y_sample = (
        train_df[target_col].head(sample_n) if target_col and target_col in train_df else None
    )

    if (
        target_col
        and tool_name == "add_lag_rolling_features"
        and params.get("value_col") == target_col
    ):
        raise ValueError(f"Target leakage guard: lag/rolling cannot use target_col '{target_col}'.")

    step = RecipeStep(
        step_id=f"step_{len(base_recipe.steps) + 1:02d}",
        tool_name=tool_name,
        params=params,
    )
    new_steps = [*base_recipe.steps, step]

    # Run prior steps to get before_cols, then full steps to validate & get after_cols
    prev_executor = FoldSafeRecipeExecutor(base_recipe.steps, target_col=target_col)
    before_df = prev_executor.preview(X_sample, y_sample)
    before_cols = [str(c) for c in before_df.columns if c not in dropped_cols]

    new_executor = FoldSafeRecipeExecutor(new_steps, target_col=target_col)
    after_df = new_executor.preview(X_sample, y_sample)
    after_df = after_df.drop(columns=[c for c in dropped_cols if c in after_df.columns])
    after_cols = [str(c) for c in after_df.columns]

    warnings_list: list[str] = []
    if tool_name == "add_groupby_aggregation" and params.get("scope") != "within_split":
        locked = [c for c in params.get("group_cols", []) if c in dropped_cols]
        if locked:
            warnings_list.append(
                f"group_cols {locked} are locked group/ID columns. Under group CV their "
                "values never repeat across folds, so scope='train_only_lookup' gives only "
                "default values for validation and test rows. Use scope='within_split' to "
                "aggregate each group's own rows (features only, no target)."
            )
    if test_df is not None:
        te_cols = [c for c in feature_cols if c in test_df.columns]
        try:
            te_sample = test_df[te_cols].head(min(len(test_df), 30)).copy()
            new_executor.preview(te_sample, y_sample=None) if not new_executor._is_stateful(
                step
            ) else None
        except Exception as exc:
            warnings_list.append(f"Test sample preview warning: {exc}")

    inf_cols = [
        str(c)
        for c in after_df.select_dtypes(include=[np.number]).columns
        if np.isinf(after_df[c]).any()
    ]
    if inf_cols:
        warnings_list.append(f"Inf values detected in columns: {inf_cols}")

    added = [c for c in after_cols if c not in before_cols]
    removed = [c for c in before_cols if c not in after_cols]

    new_recipe = RecipeSummary(
        recipe_id=new_recipe_id,
        dataset_id=base_recipe.dataset_id,
        parent_recipe_id=base_recipe_id,
        steps=new_steps,
        output_columns=after_cols,
    )
    session.save_recipe(new_recipe)

    return RecipeStepResult(
        recipe_id=new_recipe_id,
        parent_recipe_id=base_recipe_id,
        step_applied=step,
        added_columns=added,
        removed_columns=removed,
        output_columns=after_cols,
        preview_rows=sanitize_rows(after_df, n=5),
        validation_warnings=warnings_list,
    )


def drop_columns(
    session: SandboxSessionManager,
    base_recipe_id: str,
    new_recipe_id: str,
    columns: list[str],
    reason: str = "",
) -> RecipeStepResult:
    return _append_recipe_step(
        session,
        base_recipe_id,
        new_recipe_id,
        "drop_columns",
        {"columns": columns, "reason": reason},
    )


def cast_column_types(
    session: SandboxSessionManager,
    base_recipe_id: str,
    new_recipe_id: str,
    casts: dict[str, Literal["int", "float", "str", "category", "datetime"]],
) -> RecipeStepResult:
    return _append_recipe_step(
        session, base_recipe_id, new_recipe_id, "cast_column_types", {"casts": casts}
    )


def add_imputation_step(
    session: SandboxSessionManager,
    base_recipe_id: str,
    new_recipe_id: str,
    columns: list[str],
    strategy: ImputeStrategy,
    fill_value: str | float | None = None,
    add_indicator: bool = False,
) -> RecipeStepResult:
    return _append_recipe_step(
        session,
        base_recipe_id,
        new_recipe_id,
        "add_imputation_step",
        {
            "columns": columns,
            "strategy": strategy,
            "fill_value": fill_value,
            "add_indicator": add_indicator,
        },
    )


def add_categorical_encoding(
    session: SandboxSessionManager,
    base_recipe_id: str,
    new_recipe_id: str,
    columns: list[str],
    method: EncodeMethod,
    max_categories: int = 30,
) -> RecipeStepResult:
    return _append_recipe_step(
        session,
        base_recipe_id,
        new_recipe_id,
        "add_categorical_encoding",
        {"columns": columns, "method": method, "max_categories": max_categories},
    )


def add_scaling_or_transform(
    session: SandboxSessionManager,
    base_recipe_id: str,
    new_recipe_id: str,
    columns: list[str],
    method: ScaleMethod,
) -> RecipeStepResult:
    return _append_recipe_step(
        session,
        base_recipe_id,
        new_recipe_id,
        "add_scaling_or_transform",
        {"columns": columns, "method": method},
    )


def add_math_interaction(
    session: SandboxSessionManager,
    base_recipe_id: str,
    new_recipe_id: str,
    output_col: str,
    col_a: str,
    op: MathOp,
    col_b: str | None = None,
    scalar: float | None = None,
) -> RecipeStepResult:
    return _append_recipe_step(
        session,
        base_recipe_id,
        new_recipe_id,
        "add_math_interaction",
        {
            "output_col": output_col,
            "col_a": col_a,
            "op": op,
            "col_b": col_b,
            "scalar": scalar,
        },
    )


def add_datetime_features(
    session: SandboxSessionManager,
    base_recipe_id: str,
    new_recipe_id: str,
    column: str,
    parts: list[DatetimePart],
    cyclical: bool = False,
) -> RecipeStepResult:
    return _append_recipe_step(
        session,
        base_recipe_id,
        new_recipe_id,
        "add_datetime_features",
        {"column": column, "parts": parts, "cyclical": cyclical},
    )


def add_groupby_aggregation(
    session: SandboxSessionManager,
    base_recipe_id: str,
    new_recipe_id: str,
    group_cols: list[str],
    value_col: str,
    aggs: list[AggFunc],
    scope: Literal["within_split", "train_only_lookup"] = "train_only_lookup",
) -> RecipeStepResult:
    return _append_recipe_step(
        session,
        base_recipe_id,
        new_recipe_id,
        "add_groupby_aggregation",
        {"group_cols": group_cols, "value_col": value_col, "aggs": aggs, "scope": scope},
    )


def add_lag_rolling_features(
    session: SandboxSessionManager,
    base_recipe_id: str,
    new_recipe_id: str,
    time_col: str,
    value_col: str,
    group_cols: list[str] | None = None,
    lags: list[int] | None = None,
    rolling_windows: list[int] | None = None,
    agg: RollingAgg = "mean",
) -> RecipeStepResult:
    return _append_recipe_step(
        session,
        base_recipe_id,
        new_recipe_id,
        "add_lag_rolling_features",
        {
            "time_col": time_col,
            "value_col": value_col,
            "group_cols": group_cols or [],
            "lags": lags if lags is not None else [1, 7],
            "rolling_windows": rolling_windows or [],
            "agg": agg,
        },
    )
