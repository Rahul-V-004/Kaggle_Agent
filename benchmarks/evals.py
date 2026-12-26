"""Score a finished agent run against its dataset's answer key.

Three layers, computed from the final AgentState and traces.jsonl (no extra LLM calls):
  - decisions: did each node make the right call (target, metric, CV, group column, ...)?
  - outcome:   agent score versus a no-LLM baseline on the answer key's CV
  - cost:      tokens, LLM calls, wall time, rejected tool calls

Usage (print the no-LLM baselines):
    .venv/bin/python -m benchmarks.evals
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path
from typing import TYPE_CHECKING, Any

from benchmarks.datasets import DATASETS, BenchmarkDataset, prepare
from sandbox_server import engine, recipes
from sandbox_server.session import SandboxSessionManager

if TYPE_CHECKING:
    from src.agent.state import AgentState

BASELINE_FAMILIES = ("lightgbm", "xgboost", "catboost", "logistic")
NEEDS_SCALING = {"logistic"}
# The agent "matches" the baseline if it is at most this far behind (CV noise on small data).
OUTCOME_TOLERANCE = 0.002


def compute_baseline(ds: BenchmarkDataset, seed: int = 42) -> dict[str, Any]:
    """No-LLM score to beat: four model families plus an OOF blend on the correct CV."""
    answer = ds.answer
    with tempfile.TemporaryDirectory(prefix=f"baseline_{ds.name}_") as tmp:
        root = Path(tmp)
        train_path, test_path = prepare(ds.name, root / "datasets", seed)
        sess = SandboxSessionManager(datasets_dir=root / "datasets", artifacts_dir=root / "art")
        reg = sess.register_dataset(str(train_path), str(test_path))
        drop = [c for c in (answer.group_col, answer.time_col, *answer.id_cols) if c]
        contract = engine.lock_cv_strategy(
            sess,
            dataset_id=reg.dataset_id,
            target_col=answer.target,
            problem_type=answer.problem_type,
            metric=answer.metric,
            cv_strategy=answer.cv_strategy,
            group_col=answer.group_col,
            time_col=answer.time_col,
            drop_cols=drop,
            seed=seed,
        )
        features = [c for c in reg.columns if c != answer.target and c not in drop]
        scaled = recipes.add_scaling_or_transform(
            sess,
            base_recipe_id=contract.baseline_recipe_id,
            new_recipe_id="baseline_scaled",
            columns=features,
            method="standard",
        )
        per_family: dict[str, float] = {}
        exp_ids = []
        for family in BASELINE_FAMILIES:
            rec = engine.run_cv_experiment(
                sess,
                contract_id=contract.contract_id,
                recipe_id=scaled.recipe_id
                if family in NEEDS_SCALING
                else contract.baseline_recipe_id,
                model_family=family,
                hypothesis=f"baseline: {family}",
            )
            if rec.status == "success" and rec.cv_score_mean is not None:
                per_family[family] = round(rec.cv_score_mean, 6)
                exp_ids.append(rec.experiment_id)
        blend = (
            engine.blend_oof_predictions(
                sess, contract_id=contract.contract_id, experiment_ids=exp_ids
            )
            if len(exp_ids) >= 2
            else None
        )
    candidates = dict(per_family)
    if blend is not None:
        candidates["blend"] = round(blend.cv_score, 6)
    maximize = engine.resolve_metric_direction(answer.metric) == "maximize"
    best = (max if maximize else min)(candidates, key=candidates.get)
    return {"score": candidates[best], "best": best, "per_family": candidates}


def _trace_stats(trace_path: Path) -> dict[str, Any]:
    """Wall time and rejected tool calls from traces.jsonl."""
    if not trace_path.exists():
        return {"wall_sec": None, "rejected_tool_calls": None}
    rows = [json.loads(line) for line in trace_path.read_text().splitlines() if line.strip()]
    times = {
        r["event_type"]: r["timestamp"] for r in rows if r["event_type"] in ("run_start", "run_end")
    }
    wall = None
    if len(times) == 2:
        from datetime import datetime

        start, end = (datetime.fromisoformat(times[k]) for k in ("run_start", "run_end"))
        wall = round((end - start).total_seconds(), 1)
    rejected = sum(
        1 for r in rows if r["event_type"] == "tool_call" and not r["payload"].get("success", True)
    )
    return {"wall_sec": wall, "rejected_tool_calls": rejected}


def score_run(
    state: AgentState, ds: BenchmarkDataset, baseline: dict[str, Any], trace_path: Path
) -> dict[str, Any]:
    """One results row: decision checks, outcome versus baseline, and cost."""
    answer = ds.answer
    cv = state.cv_contract
    succeeded = [e for e in state.experiments if e.status == "success"]
    families = sorted({e.model_family for e in succeeded})

    checks = {
        "target_ok": state.problem_spec.target_col == answer.target,
        "problem_type_ok": (cv.problem_type if cv else state.problem_spec.problem_type)
        == answer.problem_type,
        "metric_ok": bool(cv) and cv.metric == answer.metric,
        "cv_strategy_ok": bool(cv) and cv.cv_strategy == answer.cv_strategy,
        "group_time_ok": bool(cv)
        and cv.group_col == answer.group_col
        and cv.time_col == answer.time_col,
        "group_col_dropped_ok": answer.group_col is None
        or (bool(cv) and answer.group_col in cv.dropped_cols),
        "families_ok": len(families) >= 2,
    }

    agent_score = state.blend_result.cv_score if state.blend_result else state.best_score
    # Scores are only comparable when the agent used the right split; a leaky CV inflates them.
    comparable = checks["cv_strategy_ok"] and checks["group_time_ok"] and agent_score is not None
    maximize = engine.resolve_metric_direction(answer.metric) == "maximize"
    delta = None
    if comparable:
        delta = round(agent_score - baseline["score"], 6)
        if not maximize:
            delta = -delta

    return {
        "dataset": ds.name,
        "run_id": state.run_id,
        **checks,
        "decisions_passed": f"{sum(checks.values())}/{len(checks)}",
        "families": "+".join(families),
        "agent_score": None if agent_score is None else round(agent_score, 6),
        "baseline_score": baseline["score"],
        "baseline_best": baseline["best"],
        "delta_vs_baseline": delta,
        "outcome_ok": delta is not None and delta >= -OUTCOME_TOLERANCE,
        "n_experiments": len(state.experiments),
        "n_failed_experiments": len(state.experiments) - len(succeeded),
        "llm_calls": state.budget.llm_calls_used,
        "total_tokens": state.budget.total_tokens_used,
        **_trace_stats(trace_path),
    }


def main() -> None:
    for ds in DATASETS.values():
        b = compute_baseline(ds)
        print(f"{ds.name}: baseline {b['score']:.4f} ({b['best']})")
        for name, score in b["per_family"].items():
            print(f"    {name:<9} {score:.4f}")


if __name__ == "__main__":
    main()
