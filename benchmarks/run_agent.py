"""Run the live agent on benchmark datasets and record one eval row per run.

Each row (see benchmarks/evals.py) has decision checks, the agent's score versus a
no-LLM baseline, and cost. Rows are appended to artifacts/benchmarks/results.jsonl,
and results.csv is regenerated from it, so runs across commits stay comparable.

Needs an LLM key in .env (NVIDIA_NIM_API_KEY by default). Uses src.cli's private
_build_runner/_run_headless so it runs exactly what `kaggle-agent --in-process
--headless` runs.

Usage:
    .venv/bin/python -m benchmarks.run_agent
    .venv/bin/python -m benchmarks.run_agent --datasets grouped_synthetic --repeats 3
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import json
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from benchmarks.datasets import DATASETS, prepare
from benchmarks.evals import compute_baseline, score_run
from src.cli import _build_runner, _run_headless

ARTIFACTS = Path("artifacts")
RESULTS_DIR = ARTIFACTS / "benchmarks"


def current_commit() -> str:
    """Short commit hash read from .git files (no git command), or 'unknown'."""
    try:
        head = Path(".git/HEAD").read_text().strip()
        if not head.startswith("ref: "):
            return head[:7]
        ref = head[5:]
        ref_file = Path(".git") / ref
        if ref_file.exists():
            return ref_file.read_text().strip()[:7]
        for line in Path(".git/packed-refs").read_text().splitlines():
            if line.endswith(" " + ref):
                return line.split()[0][:7]
    except OSError:
        pass
    return "unknown"


def run_once(name: str, baseline: dict[str, Any], max_iterations: int) -> dict[str, Any]:
    ds = DATASETS[name]
    train_path, test_path = prepare(name)
    run_id = f"eval_{name}_{uuid.uuid4().hex[:6]}"
    runner = _build_runner(
        run_id=run_id,
        mcp_url=None,
        in_process=True,
        artifacts_dir=str(ARTIFACTS),
        datasets_dir="datasets",
        checkpoint_db=str(ARTIFACTS / "checkpoints.sqlite"),
    )
    meta = {
        "timestamp": datetime.now(UTC).isoformat(timespec="seconds"),
        "commit": current_commit(),
        "max_iterations": max_iterations,
    }
    try:
        state = asyncio.run(
            _run_headless(
                runner=runner,
                user_prompt=ds.prompt,
                train_path=str(train_path),
                test_path=str(test_path),
                approval_mode="auto",
                max_iterations=max_iterations,
            )
        )
    except Exception as exc:  # a crashed run is a result too
        return {"dataset": name, "run_id": run_id, **meta, "error": f"{type(exc).__name__}: {exc}"}
    trace_path = ARTIFACTS / "runs" / run_id / "traces.jsonl"
    return {**score_run(state, ds, baseline, trace_path), **meta, "error": None}


def save(row: dict[str, Any]) -> None:
    """Append to results.jsonl, then rewrite results.csv from every row so far."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    jsonl = RESULTS_DIR / "results.jsonl"
    with jsonl.open("a") as f:
        f.write(json.dumps(row) + "\n")
    rows = [json.loads(line) for line in jsonl.read_text().splitlines() if line.strip()]
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with (RESULTS_DIR / "results.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def summary_line(row: dict[str, Any]) -> str:
    if row.get("error"):
        return f"{row['dataset']:<18} CRASHED  {row['error'][:80]}"
    delta = row["delta_vs_baseline"]
    outcome = "not comparable (wrong CV)" if delta is None else f"delta {delta:+.4f}"
    return (
        f"{row['dataset']:<18} decisions {row['decisions_passed']}  "
        f"agent {row['agent_score']} vs baseline {row['baseline_score']}  {outcome}  "
        f"families {row['families'] or '-'}  {row['total_tokens']} tok  {row['wall_sec']}s"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run agent evals on benchmark datasets.")
    parser.add_argument("--datasets", nargs="+", default=list(DATASETS), choices=list(DATASETS))
    parser.add_argument("--max-iterations", type=int, default=2)
    parser.add_argument("--repeats", type=int, default=1)
    args = parser.parse_args()

    results = []
    for name in args.datasets:
        baseline = compute_baseline(DATASETS[name])
        print(f"\n=== {name}: baseline {baseline['score']} ({baseline['best']}) ===")
        for i in range(args.repeats):
            print(f"--- run {i + 1}/{args.repeats} ---")
            row = run_once(name, baseline, args.max_iterations)
            save(row)
            results.append(row)

    print("\n=== Summary ===")
    for row in results:
        print(summary_line(row))
    print(f"\nRows appended to {RESULTS_DIR / 'results.jsonl'} (CSV: results.csv)")


if __name__ == "__main__":
    main()
