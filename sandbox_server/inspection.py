"""Category A: Read-only dataset inspection functions for EDA."""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
import pandas as pd

from sandbox_server.models import (
    ColumnMissingCardinality,
    CorrelationsLeakageResult,
    DatasetOverviewResult,
    GroupCandidate,
    MissingCardinalityResult,
    TimeCandidate,
    TimeGroupCandidatesResult,
)
from sandbox_server.session import SandboxSessionManager, sanitize_rows, sanitize_value


def _summarize_target(series: pd.Series) -> dict[str, Any]:
    """Build compact summary of target column distribution."""
    nunique = int(series.nunique(dropna=True))
    missing = int(series.isna().sum())
    summary: dict[str, Any] = {
        "column": str(series.name),
        "dtype": str(series.dtype),
        "nunique": nunique,
        "missing_count": missing,
    }
    if pd.api.types.is_numeric_dtype(series) and nunique > 20:
        clean = series.dropna()
        if not clean.empty:
            summary.update(
                {
                    "min": float(clean.min()),
                    "median": float(clean.median()),
                    "mean": float(clean.mean()),
                    "max": float(clean.max()),
                    "std": float(clean.std(ddof=0)),
                }
            )
    else:
        vc = series.value_counts(dropna=False).head(15)
        summary["top_value_counts"] = {str(sanitize_value(k, 40)): int(v) for k, v in vc.items()}
    return summary


def inspect_dataset_overview(
    session: SandboxSessionManager,
    dataset_id: str,
    sample_rows: int = 5,
    target_col: str | None = None,
) -> DatasetOverviewResult:
    """Inspect dataset dimensions, dtypes, memory, optional target stats, and sanitized rows."""
    train_df, test_df = session.get_dataset(dataset_id)
    n_samples = max(1, min(sample_rows, 20))
    dtypes = {str(col): str(dtype) for col, dtype in train_df.dtypes.items()}
    memory_mb = round(float(train_df.memory_usage(deep=True).sum()) / (1024 * 1024), 3)

    target_summary: dict[str, Any] = {}
    if target_col:
        if target_col not in train_df.columns:
            raise ValueError(f"target_col '{target_col}' not found in dataset columns.")
        target_summary = _summarize_target(train_df[target_col])

    return DatasetOverviewResult(
        dataset_id=dataset_id,
        n_rows_train=len(train_df),
        n_rows_test=len(test_df) if test_df is not None else None,
        n_columns=train_df.shape[1],
        memory_mb=memory_mb,
        dtypes=dtypes,
        target_summary=target_summary,
        sample_rows=sanitize_rows(train_df, n=n_samples),
    )


def analyze_missing_and_cardinality(
    session: SandboxSessionManager,
    dataset_id: str,
) -> MissingCardinalityResult:
    """Analyze per-column missing values, cardinality, constants, and ID candidates."""
    train_df, _ = session.get_dataset(dataset_id)
    n_rows = max(len(train_df), 1)
    columns_info: list[ColumnMissingCardinality] = []
    constant_cols: list[str] = []
    id_candidates: list[str] = []
    high_missing: dict[str, float] = {}

    for col in train_df.columns:
        s = train_df[col]
        missing_count = int(s.isna().sum())
        missing_pct = round(missing_count / n_rows, 4)
        nunique = int(s.nunique(dropna=True))
        unique_ratio = round(nunique / n_rows, 4)
        is_constant = nunique <= 1

        col_lower = str(col).lower()
        looks_like_id_name = (
            col_lower == "id" or col_lower.endswith("_id") or col_lower.startswith("id_")
        )
        is_non_float = not pd.api.types.is_float_dtype(s)
        is_id_candidate = (is_non_float and unique_ratio >= 0.95 and n_rows >= 10) or (
            looks_like_id_name and unique_ratio >= 0.8 and is_non_float
        )

        if is_constant:
            constant_cols.append(str(col))
        if is_id_candidate:
            id_candidates.append(str(col))
        if missing_pct >= 0.2:
            high_missing[str(col)] = missing_pct

        columns_info.append(
            ColumnMissingCardinality(
                column=str(col),
                dtype=str(s.dtype),
                missing_count=missing_count,
                missing_pct=missing_pct,
                nunique=nunique,
                unique_ratio=unique_ratio,
                is_constant=is_constant,
                is_id_candidate=is_id_candidate,
            )
        )

    return MissingCardinalityResult(
        dataset_id=dataset_id,
        n_rows_train=len(train_df),
        constant_columns=constant_cols,
        id_candidate_columns=id_candidates,
        high_missing_columns=high_missing,
        columns=columns_info,
    )


def analyze_correlations_and_leakage(
    session: SandboxSessionManager,
    dataset_id: str,
    target_col: str,
    top_k: int = 20,
) -> CorrelationsLeakageResult:
    """Inspect target correlations, high collinearity, leakage suspects, and train/test drift."""
    train_df, test_df = session.get_dataset(dataset_id)
    if target_col not in train_df.columns:
        raise ValueError(f"target_col '{target_col}' not found in dataset.")

    y = train_df[target_col]
    if not pd.api.types.is_numeric_dtype(y):
        y_num = pd.Series(pd.factorize(y, sort=True)[0], index=train_df.index, dtype=float)
        y_num[y.isna()] = np.nan
    else:
        y_num = y.astype(float)

    numeric_cols = [
        c
        for c in train_df.columns
        if c != target_col and pd.api.types.is_numeric_dtype(train_df[c])
    ]

    target_corrs: list[tuple[str, float]] = []
    suspected_leakage: list[str] = []
    for col in numeric_cols:
        s = train_df[col].astype(float)
        if s.nunique(dropna=True) <= 1 or y_num.nunique(dropna=True) <= 1:
            continue
        corr = float(s.corr(y_num))
        if np.isnan(corr):
            continue
        target_corrs.append((str(col), round(corr, 4)))
        if abs(corr) >= 0.98:
            suspected_leakage.append(str(col))

    # Also catch categorical columns that map 1-to-1 with target
    for col in train_df.columns:
        if col == target_col or col in suspected_leakage:
            continue
        if not pd.api.types.is_numeric_dtype(train_df[col]):
            nunique = train_df[col].nunique(dropna=True)
            if 1 < nunique <= 50:
                max_purity = train_df.groupby(col, dropna=False)[target_col].nunique().max()
                if max_purity == 1 and nunique >= 2 and len(train_df) >= 20:
                    suspected_leakage.append(str(col))

    target_corrs.sort(key=lambda pair: abs(pair[1]), reverse=True)
    target_corrs = target_corrs[:top_k]

    collinear_pairs: list[tuple[str, str, float]] = []
    if len(numeric_cols) >= 2:
        corr_matrix = train_df[numeric_cols[:50]].corr().abs()
        cols_sub = list(corr_matrix.columns)
        for i in range(len(cols_sub)):
            for j in range(i + 1, len(cols_sub)):
                val = float(corr_matrix.iloc[i, j])
                if not np.isnan(val) and val > 0.95:
                    collinear_pairs.append((str(cols_sub[i]), str(cols_sub[j]), round(val, 4)))

    drift_warnings: list[str] = []
    if test_df is not None:
        feature_cols = [c for c in train_df.columns if c != target_col]
        missing_in_test = [c for c in feature_cols if c not in test_df.columns]
        if missing_in_test:
            drift_warnings.append(f"Columns missing in test set: {missing_in_test}")
        for col in feature_cols:
            if col not in test_df.columns:
                continue
            tr_miss = float(train_df[col].isna().mean())
            te_miss = float(test_df[col].isna().mean())
            if abs(tr_miss - te_miss) >= 0.2:
                drift_warnings.append(
                    f"Missing-rate shift on '{col}': train={tr_miss:.2f} vs test={te_miss:.2f}"
                )
            elif col in numeric_cols and pd.api.types.is_numeric_dtype(test_df[col]):
                tr_std = float(train_df[col].std(ddof=0) or 0.0)
                if tr_std > 0:
                    mean_z = abs(float(test_df[col].mean()) - float(train_df[col].mean())) / tr_std
                    if mean_z > 1.5:
                        drift_warnings.append(
                            f"Mean shift on '{col}': {mean_z:.2f} train stds between train & test"
                        )

    return CorrelationsLeakageResult(
        dataset_id=dataset_id,
        target_col=target_col,
        top_target_correlations=target_corrs,
        high_collinearity_pairs=collinear_pairs[:20],
        suspected_leakage_columns=suspected_leakage,
        train_test_drift_warnings=drift_warnings,
    )


def inspect_time_and_group_candidates(
    session: SandboxSessionManager,
    dataset_id: str,
) -> TimeGroupCandidatesResult:
    """Detect datetime columns and repeated entity group keys for CV design."""
    train_df, test_df = session.get_dataset(dataset_id)
    n_rows = max(len(train_df), 1)
    time_candidates: list[TimeCandidate] = []
    group_candidates: list[GroupCandidate] = []

    for col in train_df.columns:
        s = train_df[col]
        col_str = str(col)

        if pd.api.types.is_datetime64_any_dtype(s):
            non_null = s.dropna()
            time_candidates.append(
                TimeCandidate(
                    column=col_str,
                    source_dtype=str(s.dtype),
                    min_value=str(non_null.min()) if not non_null.empty else None,
                    max_value=str(non_null.max()) if not non_null.empty else None,
                    is_monotonic_increasing=bool(non_null.is_monotonic_increasing),
                    parse_success_rate=1.0,
                )
            )
            continue

        if pd.api.types.is_object_dtype(s) or pd.api.types.is_string_dtype(s):
            sample = s.dropna().astype(str).head(100)
            if not sample.empty:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    parsed_sample = pd.to_datetime(sample, errors="coerce")
                rate = float(parsed_sample.notna().mean())
                if rate >= 0.8:
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore")
                        full_parsed = pd.to_datetime(s, errors="coerce").dropna()
                    time_candidates.append(
                        TimeCandidate(
                            column=col_str,
                            source_dtype=str(s.dtype),
                            min_value=str(full_parsed.min()) if not full_parsed.empty else None,
                            max_value=str(full_parsed.max()) if not full_parsed.empty else None,
                            is_monotonic_increasing=bool(full_parsed.is_monotonic_increasing),
                            parse_success_rate=round(rate, 3),
                        )
                    )
                    continue

        # Candidate group keys: non-float repeated entities (e.g. customer_id, user_id, store_id)
        if not pd.api.types.is_float_dtype(s):
            nunique = int(s.nunique(dropna=True))
            if 2 <= nunique <= max(2, int(0.8 * n_rows)):
                counts = s.dropna().value_counts()
                if not counts.empty and float(counts.mean()) >= 1.5:
                    col_lower = col_str.lower()
                    is_id_named = any(
                        tok in col_lower
                        for tok in ("id", "user", "cust", "group", "store", "session")
                    )
                    if is_id_named or (nunique / n_rows) >= 0.02:
                        overlap: float | None = None
                        if test_df is not None and col in test_df.columns:
                            tr_vals = set(s.dropna().unique())
                            te_vals = set(test_df[col].dropna().unique())
                            if te_vals:
                                overlap = round(len(tr_vals & te_vals) / len(te_vals), 3)
                        group_candidates.append(
                            GroupCandidate(
                                column=col_str,
                                dtype=str(s.dtype),
                                n_groups=nunique,
                                min_group_size=int(counts.min()),
                                median_group_size=round(float(counts.median()), 2),
                                max_group_size=int(counts.max()),
                                test_overlap_ratio=overlap,
                            )
                        )

    return TimeGroupCandidatesResult(
        dataset_id=dataset_id,
        time_candidates=time_candidates,
        group_candidates=group_candidates,
    )
