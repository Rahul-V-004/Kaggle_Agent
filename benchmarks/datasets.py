"""Benchmark datasets for agent evals, each with an answer key.

An answer key records the decisions a correct run should make (target, problem
type, metric, CV strategy, group/time column). `benchmarks/evals.py` compares a
finished run's decisions against it.

Usage:
    .venv/bin/python benchmarks/datasets.py            # write all datasets to datasets/
    .venv/bin/python benchmarks/datasets.py --check    # also show why the CV choice matters
"""

from __future__ import annotations

import argparse
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split

TARGET = "target"


@dataclass(frozen=True)
class AnswerKey:
    """The decisions a correct run should make for a dataset."""

    target: str
    problem_type: str
    metric: str
    cv_strategy: str
    group_col: str | None = None
    time_col: str | None = None
    id_cols: tuple[str, ...] = ()


@dataclass(frozen=True)
class BenchmarkDataset:
    name: str
    prompt: str
    answer: AnswerKey
    build: Callable[[Path, int], tuple[Path, Path]]


def _save(out_dir: Path, train: pd.DataFrame, test: pd.DataFrame) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    train_path, test_path = out_dir / "train.csv", out_dir / "test.csv"
    train.to_csv(train_path, index=False)
    test.drop(columns=[TARGET]).to_csv(test_path, index=False)
    return train_path, test_path


def build_breast_cancer(out_dir: Path, seed: int) -> tuple[Path, Path]:
    """sklearn breast cancer: 569 rows, 30 numeric features, stratified 80/20 split."""
    df = load_breast_cancer(as_frame=True).frame
    train, test = train_test_split(df, test_size=0.2, random_state=seed, stratify=df[TARGET])
    return _save(out_dir, train, test)


def build_grouped_synthetic(
    out_dir: Path, seed: int, n_patients: int = 150, n_latent: int = 6, n_noise: int = 4
) -> tuple[Path, Path]:
    """Patients with 3-6 near-duplicate visits each; the label is fixed per patient.

    A random (stratified) KFold puts visits of the same patient in train and
    validation, so the model can recognise patients and the CV score is inflated.
    The honest split is GroupKFold on `patient_id`. Test rows are unseen patients.
    """
    rng = np.random.default_rng(seed)
    latent = rng.normal(size=(n_patients, n_latent))
    weights = rng.normal(size=n_latent)
    logits = latent @ weights + rng.normal(scale=2.0, size=n_patients)
    labels = (logits > np.median(logits)).astype(int)

    rows = []
    for pid in range(n_patients):
        for visit in range(int(rng.integers(3, 7))):
            feats = latent[pid] + rng.normal(scale=0.15, size=n_latent)
            noise = rng.normal(size=n_noise)
            rows.append(
                {
                    "patient_id": f"P{pid:04d}",
                    "visit": visit,
                    **{f"marker_{i}": round(float(v), 4) for i, v in enumerate(feats)},
                    **{f"noise_{i}": round(float(v), 4) for i, v in enumerate(noise)},
                    TARGET: int(labels[pid]),
                }
            )
    df = pd.DataFrame(rows)

    patients = df["patient_id"].unique()
    test_patients = set(rng.choice(patients, size=int(len(patients) * 0.2), replace=False).tolist())
    is_test = df["patient_id"].isin(test_patients)
    return _save(out_dir, df[~is_test], df[is_test])


DATASETS: dict[str, BenchmarkDataset] = {
    "breast_cancer": BenchmarkDataset(
        name="breast_cancer",
        prompt=(
            "Predict the target column (1 = benign, 0 = malignant). "
            "Binary classification, optimise roc_auc."
        ),
        answer=AnswerKey(
            target=TARGET, problem_type="binary", metric="roc_auc", cv_strategy="stratified_kfold"
        ),
        build=build_breast_cancer,
    ),
    "grouped_synthetic": BenchmarkDataset(
        name="grouped_synthetic",
        prompt=(
            "Predict the target column for new patients (binary, optimise roc_auc). "
            "Each row is one clinic visit; patients have several visits."
        ),
        answer=AnswerKey(
            target=TARGET,
            problem_type="binary",
            metric="roc_auc",
            cv_strategy="group_kfold",
            group_col="patient_id",
        ),
        build=build_grouped_synthetic,
    ),
}


def prepare(name: str, root: Path = Path("datasets"), seed: int = 42) -> tuple[Path, Path]:
    """Write one dataset to root/<name>/ and return (train_path, test_path)."""
    return DATASETS[name].build(root / name, seed)


def _check_grouped(train_path: Path, seed: int) -> None:
    """Show the leak: plain stratified KFold versus GroupKFold on the same model."""
    from lightgbm import LGBMClassifier
    from sklearn.model_selection import GroupKFold, StratifiedKFold, cross_val_score

    df = pd.read_csv(train_path)
    x = df.drop(columns=[TARGET, "patient_id"])
    y, groups = df[TARGET], df["patient_id"]
    model = LGBMClassifier(n_estimators=200, verbose=-1, random_state=seed)
    leaky = cross_val_score(
        model, x, y, cv=StratifiedKFold(5, shuffle=True, random_state=seed), scoring="roc_auc"
    ).mean()
    honest = cross_val_score(model, x, y, groups=groups, cv=GroupKFold(5), scoring="roc_auc").mean()
    print(f"    stratified_kfold roc_auc {leaky:.4f}  (leaky: same patient in train and val)")
    print(f"    group_kfold      roc_auc {honest:.4f}  (honest)")


def main() -> None:
    parser = argparse.ArgumentParser(description="Write benchmark datasets to datasets/.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--root", type=Path, default=Path("datasets"))
    parser.add_argument("--check", action="store_true", help="Show the grouped-data CV leak.")
    args = parser.parse_args()

    for name, ds in DATASETS.items():
        train_path, test_path = prepare(name, args.root, args.seed)
        n_train, n_test = len(pd.read_csv(train_path)), len(pd.read_csv(test_path))
        print(f"{name}: {n_train} train, {n_test} test -> {train_path.parent}")
        print(f"    answer: {ds.answer}")
        if args.check and ds.answer.group_col:
            _check_grouped(train_path, args.seed)


if __name__ == "__main__":
    main()
