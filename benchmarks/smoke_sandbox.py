"""Sandbox smoke benchmark: run the ML tools end to end with no LLM.

Calls the same sandbox functions the agent's nodes use (register dataset,
leakage check, CV lock, a fold-safe scaling recipe, four model families, OOF
blend) on scikit-learn's breast-cancer dataset. Needs no API key, no Docker and
no download, so it is a cheap way to catch sandbox regressions. Exits with
code 1 if any step fails.

Usage:
    .venv/bin/python benchmarks/smoke_sandbox.py
    .venv/bin/python benchmarks/smoke_sandbox.py --keep-artifacts artifacts/smoke
"""

from __future__ import annotations

import argparse
import sys
import tempfile
import time
from pathlib import Path

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split

from sandbox_server import engine, inspection, recipes
from sandbox_server.session import SandboxSessionManager

TARGET = "target"
METRIC = "roc_auc"
MODEL_FAMILIES = ("lightgbm", "xgboost", "catboost", "logistic")
# Linear models need scaled features (raw breast-cancer columns range from ~0.01 to ~4000);
# tree models do not care about scale, so they use the raw baseline recipe.
NEEDS_SCALING = {"logistic"}
# Breast cancer is an easy dataset: every model scores ~0.99 ROC AUC. Anything
# below this floor means something in the sandbox is broken, not just "a weaker model".
MIN_SCORE = 0.95


def write_dataset(data_dir: Path, seed: int) -> tuple[Path, Path]:
    """Save an 80/20 train/test split of breast cancer as CSVs; test has no target."""
    df = load_breast_cancer(as_frame=True).frame  # 569 rows, 30 numeric features + target
    train, test = train_test_split(df, test_size=0.2, random_state=seed, stratify=df[TARGET])
    train_path, test_path = data_dir / "train.csv", data_dir / "test.csv"
    train.to_csv(train_path, index=False)
    test.drop(columns=[TARGET]).to_csv(test_path, index=False)
    return train_path, test_path


def run(root: Path, seed: int) -> bool:
    """Run every sandbox stage once. Returns True if all checks pass."""
    data_dir, artifacts_dir = root / "datasets", root / "artifacts"
    data_dir.mkdir(parents=True, exist_ok=True)
    ok = True
    t0 = time.perf_counter()

    # 1. Register: what the runner does before problem_intake.
    train_path, test_path = write_dataset(data_dir, seed)
    sess = SandboxSessionManager(datasets_dir=data_dir, artifacts_dir=artifacts_dir)
    reg = sess.register_dataset(str(train_path), str(test_path))
    print(f"[1] registered {reg.dataset_id}: {reg.n_rows_train} train, {reg.n_rows_test} test")

    # 2. Leakage check: a Category A tool the eda node can call.
    leak = inspection.analyze_correlations_and_leakage(
        sess, dataset_id=reg.dataset_id, target_col=TARGET
    )
    print(f"[2] leakage suspects: {leak.suspected_leakage_columns or 'none'}")

    # 3. Lock CV: what lock_cv_contract does. Every experiment below reuses these folds.
    contract = engine.lock_cv_strategy(
        sess,
        dataset_id=reg.dataset_id,
        target_col=TARGET,
        problem_type="binary",
        metric=METRIC,
        cv_strategy="stratified_kfold",
        n_splits=5,
        seed=seed,
    )
    print(f"[3] locked {contract.cv_strategy} x{contract.n_splits} folds")

    # 4. Fold-safe scaling recipe: a Category B tool, as plan_and_fe would use it. The new
    # recipe extends the baseline without changing it; the scaler is fit inside each fold.
    feature_cols = [c for c in reg.columns if c != TARGET]
    scaled = recipes.add_scaling_or_transform(
        sess,
        base_recipe_id=contract.baseline_recipe_id,
        new_recipe_id="recipe_v1_scaled",
        columns=feature_cols,
        method="standard",
    )
    print(f"[4] built {scaled.recipe_id} (standard scaling on {len(feature_cols)} columns)")

    # 5. One experiment per model family (like baseline / execute_experiment).
    print("[5] experiments:")
    succeeded = []
    for family in MODEL_FAMILIES:
        rec = engine.run_cv_experiment(
            sess,
            contract_id=contract.contract_id,
            recipe_id=scaled.recipe_id if family in NEEDS_SCALING else contract.baseline_recipe_id,
            model_family=family,
            hypothesis=f"smoke: {family}",
        )
        score = rec.cv_score_mean
        passed = rec.status == "success" and score is not None and score >= MIN_SCORE
        ok &= passed
        if rec.status == "success":
            succeeded.append(rec.experiment_id)
            detail = f"{METRIC} {score:.4f} ± {rec.cv_score_std:.4f}  ({rec.duration_sec:.1f}s)"
        else:
            detail = f"FAILED: {rec.error_message}"
        print(f"    {'PASS' if passed else 'FAIL'}  {family:<9} {detail}")

    # 6. Blend saved OOF predictions: what ensemble_and_report does.
    if len(succeeded) >= 2:
        blend = engine.blend_oof_predictions(
            sess, contract_id=contract.contract_id, experiment_ids=succeeded
        )
        passed = blend.cv_score >= MIN_SCORE
        ok &= passed
        print(
            f"[6] {'PASS' if passed else 'FAIL'}  blend {METRIC} {blend.cv_score:.4f} "
            f"vs best single {blend.best_single_cv_score:.4f} "
            f"(improved: {blend.improved_over_best_single})"
        )
    else:
        ok = False
        print("[6] FAIL  fewer than 2 successful experiments, nothing to blend")

    verdict = "ALL CHECKS PASSED" if ok else "SMOKE TEST FAILED"
    print(f"\n{verdict} in {time.perf_counter() - t0:.1f}s")
    return ok


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--keep-artifacts",
        type=Path,
        default=None,
        help="Write datasets and artifacts here instead of a temp dir that is deleted.",
    )
    args = parser.parse_args(argv)

    if args.keep_artifacts:
        return 0 if run(args.keep_artifacts, args.seed) else 1
    with tempfile.TemporaryDirectory(prefix="smoke_sandbox_") as tmp:
        return 0 if run(Path(tmp), args.seed) else 1


if __name__ == "__main__":
    sys.exit(main())
