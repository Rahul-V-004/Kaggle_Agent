"""Report and telemetry fixes from #8: LLM call counting, MLflow fallback, summary heading."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from pydantic import BaseModel

from sandbox_server import engine
from sandbox_server.session import SandboxSessionManager
from src.agent.nodes.workflow import _strip_summary_heading
from src.llm.client import LiteLLMGateway, LLMResult
from src.llm.router import ModelRouter
from src.observability.tracer import AgentTracer


class _Answer(BaseModel):
    value: int


async def test_generate_structured_counts_every_attempt(tmp_path: Path) -> None:
    cfg = tmp_path / "models.yaml"
    cfg.write_text(
        "defaults:\n  max_retries: 2\nroles:\n  intake:\n    model: nvidia_nim/test/model\n",
        encoding="utf-8",
    )
    router = ModelRouter(config_path=cfg, load_env=False)
    tracer = AgentTracer(run_id="t", artifacts_dir=tmp_path / "art", enable_langfuse=False)
    gateway = LiteLLMGateway(router=router, tracer=tracer)

    replies = iter(['{"value": "not a number"}', '{"value": 7}'])

    async def fake_acomplete(**_: object) -> LLMResult:
        return LLMResult(content=next(replies), input_tokens=10, output_tokens=5)

    gateway._acomplete = fake_acomplete  # type: ignore[method-assign]

    parsed, res = await gateway.generate_structured(
        node_name="problem_intake",
        role="intake",
        system_prompt="sys",
        prompt_version="v1",
        user_content="hi",
        response_model=_Answer,
    )
    assert parsed.value == 7
    assert res.llm_calls == 2  # one failed validation + one retry
    assert res.input_tokens == 20 and res.output_tokens == 10


def test_strip_summary_heading() -> None:
    for heading in ("# Executive Summary", "**Executive Summary**", "Executive Summary:"):
        assert _strip_summary_heading(f"{heading}\n\nThe blend won.") == "The blend won."
    assert _strip_summary_heading("The blend won.") == "The blend won."
    assert _strip_summary_heading("## Executive Summary of results\nx").startswith("##")
    assert _strip_summary_heading("") == ""


def test_mlflow_local_fallback_logs_a_run(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
    monkeypatch.chdir(tmp_path)
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"a": rng.normal(size=80), "b": rng.normal(size=80)})
    df["target"] = (df["a"] + rng.normal(scale=0.5, size=80) > 0).astype(int)
    df.to_csv(tmp_path / "train.csv", index=False)

    sess = SandboxSessionManager(datasets_dir=tmp_path, artifacts_dir=tmp_path / "artifacts")
    reg = sess.register_dataset(str(tmp_path / "train.csv"))
    contract = engine.lock_cv_strategy(
        sess,
        dataset_id=reg.dataset_id,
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
    )
    assert rec.status == "success", rec.error_message
    assert rec.mlflow_run_id  # was always None with the refused file:// store
    assert (tmp_path / "artifacts" / "mlflow_local" / "mlflow.db").exists()
    assert not (tmp_path / "mlruns").exists()
