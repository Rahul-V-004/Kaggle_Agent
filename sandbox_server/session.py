"""Dataset session cache, sanitization, and persistent recipe/contract/experiment registry."""

from __future__ import annotations

import hashlib
import os
import re
from pathlib import Path
from typing import Any

import pandas as pd

from sandbox_server.models import (
    CVContract,
    DatasetRegistrationResult,
    ExperimentRecord,
    RecipeSummary,
)

_CONTROL_CHARS_RE = re.compile(r"[\x00-\x1f\x7f-\x9f]+")


def sanitize_value(value: Any, max_len: int = 80) -> Any:
    """Sanitize cell values for LLM consumption to prevent prompt injection and bloat."""
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return None
    if isinstance(value, (int, float, bool)):
        return value
    text = str(value)
    text = _CONTROL_CHARS_RE.sub(" ", text).strip()
    if len(text) > max_len:
        text = text[: max_len - 3] + "..."
    return text


def sanitize_rows(df: pd.DataFrame, n: int = 5) -> list[dict[str, Any]]:
    """Return top-n rows with sanitized keys and values."""
    records: list[dict[str, Any]] = []
    for row in df.head(n).to_dict(orient="records"):
        clean_row = {sanitize_value(k, max_len=64): sanitize_value(v) for k, v in row.items()}
        records.append(clean_row)
    return records


def _load_tabular_file(path: Path) -> pd.DataFrame:
    """Load CSV or Parquet into a DataFrame."""
    suffix = path.suffix.lower()
    if suffix == ".csv":
        return pd.read_csv(path)
    if suffix in {".parquet", ".pq"}:
        return pd.read_parquet(path)
    raise ValueError(f"Unsupported tabular file format '{suffix}' for {path}. Use CSV or Parquet.")


class SandboxSessionManager:
    """Manages datasets, recipes, CV contracts, and experiments in the sandbox."""

    def __init__(
        self,
        datasets_dir: str | Path | None = None,
        artifacts_dir: str | Path | None = None,
        enforce_datasets_root: bool = False,
    ) -> None:
        self.datasets_dir = Path(
            datasets_dir or os.environ.get("SANDBOX_DATASETS_DIR", "./datasets")
        ).resolve()
        self.artifacts_dir = Path(
            artifacts_dir or os.environ.get("SANDBOX_ARTIFACTS_DIR", "./artifacts")
        ).resolve()
        self.enforce_datasets_root = enforce_datasets_root

        self.datasets_dir.mkdir(parents=True, exist_ok=True)
        self.artifacts_dir.mkdir(parents=True, exist_ok=True)
        for sub in ("datasets", "recipes", "contracts", "experiments", "oofs"):
            (self.artifacts_dir / sub).mkdir(parents=True, exist_ok=True)

        self._dataset_cache: dict[str, tuple[pd.DataFrame, pd.DataFrame | None]] = {}
        self._dataset_meta: dict[str, DatasetRegistrationResult] = {}
        self._recipes: dict[str, RecipeSummary] = {}
        self._contracts: dict[str, CVContract] = {}
        self._experiments: dict[str, ExperimentRecord] = {}

    def _resolve_input_path(self, raw_path: str) -> Path:
        candidate = Path(raw_path)
        if not candidate.is_absolute():
            # Allow passing paths relative to cwd or relative to datasets_dir
            if (self.datasets_dir / candidate).exists():
                candidate = self.datasets_dir / candidate
        resolved = candidate.resolve()
        if self.enforce_datasets_root:
            try:
                resolved.relative_to(self.datasets_dir)
            except ValueError as exc:
                raise PermissionError(
                    f"Path '{resolved}' must reside under '{self.datasets_dir}'."
                ) from exc
        if not resolved.exists():
            raise FileNotFoundError(f"Dataset file not found: {resolved}")
        return resolved

    def register_dataset(
        self,
        train_path: str,
        test_path: str | None = None,
        dataset_id: str | None = None,
    ) -> DatasetRegistrationResult:
        """Load and register train (and optional test) tabular files."""
        resolved_train = self._resolve_input_path(train_path)
        resolved_test = self._resolve_input_path(test_path) if test_path else None

        train_df = _load_tabular_file(resolved_train)
        test_df = _load_tabular_file(resolved_test) if resolved_test else None

        if dataset_id is None:
            digest = hashlib.sha1(f"{resolved_train}:{resolved_test or ''}".encode()).hexdigest()[
                :10
            ]
            dataset_id = f"ds_{resolved_train.stem}_{digest}"

        meta = DatasetRegistrationResult(
            dataset_id=dataset_id,
            train_path=str(resolved_train),
            test_path=str(resolved_test) if resolved_test else None,
            n_rows_train=len(train_df),
            n_rows_test=len(test_df) if test_df is not None else None,
            columns=[str(c) for c in train_df.columns],
        )
        self._dataset_cache[dataset_id] = (train_df, test_df)
        self._dataset_meta[dataset_id] = meta
        (self.artifacts_dir / "datasets" / f"{dataset_id}.json").write_text(
            meta.model_dump_json(indent=2), encoding="utf-8"
        )
        return meta

    def get_dataset(self, dataset_id: str) -> tuple[pd.DataFrame, pd.DataFrame | None]:
        """Return cached (train_df, test_df) copies or reload from persisted registration."""
        if dataset_id not in self._dataset_cache:
            meta_file = self.artifacts_dir / "datasets" / f"{dataset_id}.json"
            if not meta_file.exists():
                raise KeyError(f"Unknown dataset_id '{dataset_id}'. Register dataset first.")
            meta = DatasetRegistrationResult.model_validate_json(
                meta_file.read_text(encoding="utf-8")
            )
            self._dataset_meta[dataset_id] = meta
            train_df = _load_tabular_file(Path(meta.train_path))
            test_df = _load_tabular_file(Path(meta.test_path)) if meta.test_path else None
            self._dataset_cache[dataset_id] = (train_df, test_df)

        train_df, test_df = self._dataset_cache[dataset_id]
        return train_df.copy(), (test_df.copy() if test_df is not None else None)

    def save_recipe(self, recipe: RecipeSummary) -> None:
        """Persist and cache a RecipeSummary."""
        self._recipes[recipe.recipe_id] = recipe
        (self.artifacts_dir / "recipes" / f"{recipe.recipe_id}.json").write_text(
            recipe.model_dump_json(indent=2), encoding="utf-8"
        )

    def get_recipe(self, recipe_id: str) -> RecipeSummary:
        """Load a RecipeSummary from memory or disk."""
        if recipe_id not in self._recipes:
            path = self.artifacts_dir / "recipes" / f"{recipe_id}.json"
            if not path.exists():
                raise KeyError(f"Unknown recipe_id '{recipe_id}'.")
            self._recipes[recipe_id] = RecipeSummary.model_validate_json(
                path.read_text(encoding="utf-8")
            )
        return self._recipes[recipe_id]

    def save_contract(self, contract: CVContract) -> None:
        """Persist and cache an immutable CVContract."""
        self._contracts[contract.contract_id] = contract
        (self.artifacts_dir / "contracts" / f"{contract.contract_id}.json").write_text(
            contract.model_dump_json(indent=2), encoding="utf-8"
        )

    def get_contract(self, contract_id: str) -> CVContract:
        """Load a CVContract from memory or disk."""
        if contract_id not in self._contracts:
            path = self.artifacts_dir / "contracts" / f"{contract_id}.json"
            if not path.exists():
                raise KeyError(f"Unknown contract_id '{contract_id}'.")
            self._contracts[contract_id] = CVContract.model_validate_json(
                path.read_text(encoding="utf-8")
            )
        return self._contracts[contract_id]

    def save_experiment(self, record: ExperimentRecord) -> None:
        """Persist and cache an ExperimentRecord."""
        self._experiments[record.experiment_id] = record
        (self.artifacts_dir / "experiments" / f"{record.experiment_id}.json").write_text(
            record.model_dump_json(indent=2), encoding="utf-8"
        )

    def get_experiment(self, experiment_id: str) -> ExperimentRecord:
        """Load an ExperimentRecord from memory or disk."""
        if experiment_id not in self._experiments:
            path = self.artifacts_dir / "experiments" / f"{experiment_id}.json"
            if not path.exists():
                raise KeyError(f"Unknown experiment_id '{experiment_id}'.")
            self._experiments[experiment_id] = ExperimentRecord.model_validate_json(
                path.read_text(encoding="utf-8")
            )
        return self._experiments[experiment_id]

    def next_experiment_iteration(self, contract_id: str) -> int:
        """Return 1-based iteration counter for experiments under a contract."""
        count = 0
        for path in (self.artifacts_dir / "experiments").glob("*.json"):
            rec = ExperimentRecord.model_validate_json(path.read_text(encoding="utf-8"))
            if rec.contract_id == contract_id:
                count += 1
        return count + 1
