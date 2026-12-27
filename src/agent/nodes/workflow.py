"""LangGraph node implementations for the 9-node autonomous ML workflow."""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, get_args

from sandbox_server.models import BlendResult, CVContract, ExperimentRecord, RecipeSummary
from src.agent.prompts.templates import (
    EDA_SUMMARY_SYSTEM_PROMPT,
    EDA_TOOL_SYSTEM_PROMPT,
    INTAKE_SYSTEM_PROMPT,
    LOCK_CV_SYSTEM_PROMPT,
    PLANNER_DECISION_SYSTEM_PROMPT,
    PLANNER_TOOL_SYSTEM_PROMPT,
    PROMPT_VERSIONS,
    REFLECTOR_SYSTEM_PROMPT,
    REPAIR_DECISION_SYSTEM_PROMPT,
    REPAIR_SYSTEM_PROMPT,
    REPORT_SYSTEM_PROMPT,
)
from src.agent.state import (
    AgentState,
    CVContractDecision,
    EDAReport,
    ExperimentPlan,
    IntakeDecision,
    PlanDecision,
    ReflectionDecision,
)
from src.llm.client import LLMGateway, LLMResult
from src.mcp_client.sandbox_client import SandboxGateway
from src.observability.tracer import AgentTracer

NodeEventCallback = Callable[[str, str, dict[str, Any]], None] | None


# "# Executive Summary", "**Executive Summary**", "Executive Summary:" and similar
_SUMMARY_HEADING = re.compile(
    r"^\s*(#{1,6}\s*)?(\*\*|__)?\s*executive summary\s*:?\s*(\*\*|__)?\s*:?\s*$",
    re.IGNORECASE,
)


def _strip_summary_heading(text: str) -> str:
    """Drop a leading "Executive Summary" heading the model adds itself (#8).

    The report template already writes "## Executive Summary" above the model's text.
    Only a first non-empty line that is just that heading (#, ** or plain) is removed.
    """
    lines = (text or "").strip().splitlines()
    if lines and _SUMMARY_HEADING.match(lines[0]):
        lines = lines[1:]
    return "\n".join(lines).strip()


MODEL_FAMILIES: tuple[str, ...] = get_args(PlanDecision.model_fields["model_family"].annotation)


def _model_family_status(
    experiments: list[ExperimentRecord], problem_type: str
) -> tuple[list[str], list[str]]:
    """(tried, untried) model families, so the planner can see what it hasn't tried (#4).

    Only families valid for the problem type are offered: the engine rejects ridge for
    classification and logistic for regression.
    """
    invalid = "ridge" if problem_type in ("binary", "multiclass") else "logistic"
    valid = [f for f in MODEL_FAMILIES if f != invalid]
    tried = sorted({e.model_family for e in experiments})
    return tried, [f for f in valid if f not in tried]


def _bump_budget(state: AgentState, llm_res: LLMResult) -> dict[str, Any]:
    budget = state.budget.model_copy()
    budget.llm_calls_used += llm_res.llm_calls
    budget.total_tokens_used += llm_res.input_tokens + llm_res.output_tokens
    return budget.model_dump()


def _is_better(new_score: float, best_score: float | None, direction: str) -> bool:
    if best_score is None:
        return True
    return new_score > best_score if direction == "maximize" else new_score < best_score


async def _run_tool_loop(
    *,
    node_name: str,
    role: str,
    system_prompt: str,
    prompt_version: str,
    initial_user_msg: str,
    stage: str,
    max_turns: int,
    llm: LLMGateway,
    sandbox: SandboxGateway,
    state: AgentState,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], int, int]:
    """Execute a bounded MCP tool-calling loop and return tool outputs + token totals."""
    tools = await sandbox.list_tools_for_stage(stage)
    messages: list[dict[str, Any]] = [{"role": "user", "content": initial_user_msg}]
    observed_results: list[dict[str, Any]] = []
    calls_used = 0
    tokens_used = 0

    for _ in range(max_turns):
        if state.budget.llm_calls_used + calls_used >= state.budget.max_llm_calls:
            break
        res = await llm.chat_with_tools(
            node_name=node_name,
            role=role,
            system_prompt=system_prompt,
            prompt_version=prompt_version,
            messages=messages,
            tools=tools,
        )
        calls_used += 1
        tokens_used += res.input_tokens + res.output_tokens

        if not res.tool_calls:
            if res.content:
                messages.append({"role": "assistant", "content": res.content})
            break

        messages.append(
            {
                "role": "assistant",
                "content": res.content or "",
                "tool_calls": [
                    {
                        "id": tc.id,
                        "type": "function",
                        "function": {"name": tc.name, "arguments": json.dumps(tc.arguments)},
                    }
                    for tc in res.tool_calls
                ],
            }
        )

        for tc in res.tool_calls:
            try:
                out = await sandbox.call_tool(node_name, tc.name, tc.arguments)
                observed_results.append({"tool": tc.name, "args": tc.arguments, "result": out})
                tool_content = json.dumps(out, default=str)[:4000]
            except Exception as exc:
                err_payload = {"error": str(exc)}
                observed_results.append({"tool": tc.name, "args": tc.arguments, "error": str(exc)})
                tool_content = json.dumps(err_payload)

            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tc.id,
                    "name": tc.name,
                    "content": tool_content,
                }
            )

    return messages, observed_results, calls_used, tokens_used


def build_nodes(
    *,
    llm: LLMGateway,
    sandbox: SandboxGateway,
    tracer: AgentTracer,
    dataset_columns: list[str],
    on_node_event: NodeEventCallback = None,
) -> dict[str, Any]:
    """Create the 9 async LangGraph node callables bound to gateways and tracer."""

    def _emit(node: str, phase: str, data: dict[str, Any] | None = None) -> None:
        tracer.log_node(node, "start" if phase == "start" else "end", data)
        if on_node_event:
            on_node_event(node, phase, data or {})

    async def problem_intake(state: AgentState) -> dict[str, Any]:
        _emit("problem_intake", "start")
        user_msg = (
            f"User request:\n{state.problem_spec.user_prompt}\n\n"
            f"Dataset ID: {state.problem_spec.dataset_id}\n"
            f"Available columns: {dataset_columns}\n"
            f"Has separate test file: {state.problem_spec.test_path is not None}"
        )
        decision, llm_res = await llm.generate_structured(
            node_name="problem_intake",
            role="intake",
            system_prompt=INTAKE_SYSTEM_PROMPT,
            prompt_version=PROMPT_VERSIONS["intake"],
            user_content=user_msg,
            response_model=IntakeDecision,
        )
        updated_spec = state.problem_spec.model_copy(
            update={
                "target_col": decision.target_col,
                "id_cols": decision.id_cols,
                "problem_type": decision.problem_type,
                "metric": decision.metric,
                "metric_direction": decision.metric_direction,
                "time_col_hint": decision.time_col_hint,
                "group_col_hint": decision.group_col_hint,
            }
        )
        budget = state.budget.model_copy()
        budget.llm_calls_used += llm_res.llm_calls
        budget.total_tokens_used += llm_res.input_tokens + llm_res.output_tokens
        _emit("problem_intake", "end", {"target_col": updated_spec.target_col})
        return {"problem_spec": updated_spec, "budget": budget}

    async def eda(state: AgentState) -> dict[str, Any]:
        _emit("eda", "start")
        spec = state.problem_spec
        prompt = (
            f"Inspect dataset_id='{spec.dataset_id}' (target_col='{spec.target_col}').\n"
            f"Hints -> problem_type='{spec.problem_type}', time_col_hint={spec.time_col_hint}, "
            f"group_col_hint={spec.group_col_hint}."
        )
        _, observed, calls, tokens = await _run_tool_loop(
            node_name="eda",
            role="eda",
            system_prompt=EDA_TOOL_SYSTEM_PROMPT,
            prompt_version=PROMPT_VERSIONS["eda"],
            initial_user_msg=prompt,
            stage="eda",
            max_turns=6,
            llm=llm,
            sandbox=sandbox,
            state=state,
        )
        summary_input = (
            f"ProblemSpec: {spec.model_dump_json()}\n\n"
            f"Inspection tool outputs:\n{json.dumps(observed, default=str)[:12000]}"
        )
        eda_report, sum_res = await llm.generate_structured(
            node_name="eda",
            role="eda",
            system_prompt=EDA_SUMMARY_SYSTEM_PROMPT,
            prompt_version=PROMPT_VERSIONS["eda"],
            user_content=summary_input,
            response_model=EDAReport,
        )
        budget = state.budget.model_copy()
        budget.llm_calls_used += calls + sum_res.llm_calls
        budget.total_tokens_used += tokens + sum_res.input_tokens + sum_res.output_tokens
        _emit("eda", "end", {"key_findings": eda_report.key_findings[:3]})
        return {"eda_report": eda_report, "budget": budget}

    async def lock_cv_contract(state: AgentState) -> dict[str, Any]:
        _emit("lock_cv_contract", "start")
        assert state.eda_report is not None
        user_msg = (
            f"ProblemSpec:\n{state.problem_spec.model_dump_json(indent=2)}\n\n"
            f"EDAReport:\n{state.eda_report.model_dump_json(indent=2)}"
        )
        decision, llm_res = await llm.generate_structured(
            node_name="lock_cv_contract",
            role="lock_cv",
            system_prompt=LOCK_CV_SYSTEM_PROMPT,
            prompt_version=PROMPT_VERSIONS["lock_cv"],
            user_content=user_msg,
            response_model=CVContractDecision,
        )
        raw_contract = await sandbox.call_tool(
            "lock_cv_contract",
            "lock_cv_strategy",
            {
                "dataset_id": state.problem_spec.dataset_id,
                "target_col": state.problem_spec.target_col,
                "problem_type": decision.problem_type,
                "metric": decision.metric,
                "cv_strategy": decision.cv_strategy,
                "n_splits": decision.n_splits,
                "group_col": decision.group_col,
                "time_col": decision.time_col,
                "drop_cols": decision.drop_cols,
                "seed": 42,
            },
        )
        contract = CVContract.model_validate(raw_contract)
        feature_cols = [
            c
            for c in dataset_columns
            if c != contract.target_col and c not in contract.dropped_cols
        ]
        recipes = dict(state.recipes)
        recipes[contract.baseline_recipe_id] = RecipeSummary(
            recipe_id=contract.baseline_recipe_id,
            dataset_id=contract.dataset_id,
            parent_recipe_id=None,
            steps=[],
            output_columns=feature_cols,
        )
        budget = state.budget.model_copy()
        budget.llm_calls_used += llm_res.llm_calls
        budget.total_tokens_used += llm_res.input_tokens + llm_res.output_tokens
        _emit(
            "lock_cv_contract",
            "end",
            {
                "cv_strategy": contract.cv_strategy,
                "metric": contract.metric,
                "dropped_cols": contract.dropped_cols,
            },
        )
        return {"cv_contract": contract, "recipes": recipes, "budget": budget}

    async def baseline(state: AgentState) -> dict[str, Any]:
        _emit("baseline", "start")
        assert state.cv_contract is not None
        contract = state.cv_contract
        raw_rec = await sandbox.call_tool(
            "baseline",
            "run_cv_experiment",
            {
                "contract_id": contract.contract_id,
                "recipe_id": contract.baseline_recipe_id,
                "model_family": "lightgbm",
                "model_params": {},
                "hypothesis": "Baseline raw features with default LightGBM",
            },
        )
        record = ExperimentRecord.model_validate(raw_rec)
        _emit(
            "baseline",
            "end",
            {"experiment_id": record.experiment_id, "cv_score": record.cv_score_mean},
        )
        return {
            "experiments": [*state.experiments, record],
            "best_experiment_id": record.experiment_id,
            "best_score": record.cv_score_mean,
        }

    async def plan_and_fe(state: AgentState) -> dict[str, Any]:
        _emit("plan_and_fe", "start", {"iteration": state.budget.current_iteration + 1})
        assert state.cv_contract is not None
        next_iter = state.budget.current_iteration + 1
        suggested_recipe_id = f"recipe_v{len(state.recipes)}"
        best_exp = next(
            (e for e in state.experiments if e.experiment_id == state.best_experiment_id),
            None,
        )
        history_summary = [
            {
                "id": e.experiment_id,
                "iter": e.iteration,
                "recipe": e.recipe_id,
                "model": e.model_family,
                "status": e.status,
                "cv_mean": e.cv_score_mean,
                "delta": e.delta_vs_best,
                "hypothesis": e.hypothesis,
                "error_slices": e.error_slices_summary,
            }
            for e in state.experiments[-6:]
        ]
        tried_families, untried_families = _model_family_status(
            state.experiments, state.cv_contract.problem_type
        )
        user_msg = (
            f"Iteration: {next_iter}/{state.budget.max_iterations}\n"
            f"CVContract: {state.cv_contract.model_dump_json()}\n"
            f"Model families tried so far: {tried_families or ['none']}\n"
            f"Model families not tried yet: {untried_families} "
            "(logistic/ridge need a scaled recipe: add_scaling_or_transform first)\n"
            f"Best score so far: {state.best_score} (experiment={state.best_experiment_id}, "
            f"recipe={best_exp.recipe_id if best_exp else state.cv_contract.baseline_recipe_id})\n"
            f"Available recipes: { {k: v.output_columns for k, v in state.recipes.items()} }\n"
            f"Suggested new_recipe_id if adding steps: {suggested_recipe_id}\n"
            f"Recent experiments:\n{json.dumps(history_summary, indent=2)}\n"
            f"Lessons learned: {state.lessons_learned[-5:]}\n"
            f"EDAReport key findings: {state.eda_report.key_findings if state.eda_report else []}"
        )
        _, observed, calls, tokens = await _run_tool_loop(
            node_name="plan_and_fe",
            role="planner",
            system_prompt=PLANNER_TOOL_SYSTEM_PROMPT,
            prompt_version=PROMPT_VERSIONS["planner"],
            initial_user_msg=user_msg,
            stage="plan_and_fe",
            max_turns=5,
            llm=llm,
            sandbox=sandbox,
            state=state,
        )

        recipes = dict(state.recipes)
        last_created_recipe: str | None = None
        for item in observed:
            res = item.get("result")
            if isinstance(res, dict) and "recipe_id" in res and "output_columns" in res:
                rid = res["recipe_id"]
                parent_id = res.get("parent_recipe_id")
                parent_steps = recipes[parent_id].steps if parent_id in recipes else []
                recipes[rid] = RecipeSummary(
                    recipe_id=rid,
                    dataset_id=state.cv_contract.dataset_id,
                    parent_recipe_id=parent_id,
                    steps=[*parent_steps, res["step_applied"]],
                    output_columns=res["output_columns"],
                )
                last_created_recipe = rid

        plan_input = (
            f"{user_msg}\n\n"
            f"FE tool calls executed this turn:\n{json.dumps(observed, default=str)[:6000]}\n"
            f"Valid recipe_ids now available: {list(recipes.keys())}"
        )
        decision, dec_res = await llm.generate_structured(
            node_name="plan_and_fe",
            role="planner",
            system_prompt=PLANNER_DECISION_SYSTEM_PROMPT,
            prompt_version=PROMPT_VERSIONS["planner"],
            user_content=plan_input,
            response_model=PlanDecision,
        )
        chosen_recipe = decision.recipe_id
        if chosen_recipe not in recipes:
            chosen_recipe = last_created_recipe or (
                best_exp.recipe_id if best_exp else state.cv_contract.baseline_recipe_id
            )

        plan = ExperimentPlan(
            experiment_id=f"plan_iter_{next_iter}",
            hypothesis=decision.hypothesis,
            recipe_id=chosen_recipe,
            model_family=decision.model_family,
            execution_mode=decision.execution_mode,
            model_params=decision.model_params,
            optuna_trials=decision.optuna_trials,
        )
        budget = state.budget.model_copy()
        budget.llm_calls_used += calls + dec_res.llm_calls
        budget.total_tokens_used += tokens + dec_res.input_tokens + dec_res.output_tokens
        _emit(
            "plan_and_fe",
            "end",
            {"recipe_id": plan.recipe_id, "model_family": plan.model_family},
        )
        return {
            "recipes": recipes,
            "pending_experiment": plan,
            "last_error": None,
            "budget": budget,
        }

    async def execute_experiment(state: AgentState) -> dict[str, Any]:
        _emit("execute_experiment", "start")
        assert state.cv_contract is not None and state.pending_experiment is not None
        contract = state.cv_contract
        plan = state.pending_experiment
        budget = state.budget.model_copy()

        try:
            if plan.execution_mode == "optuna_hpo" and plan.model_family in {
                "lightgbm",
                "catboost",
                "xgboost",
            }:
                raw_rec = await sandbox.call_tool(
                    "execute_experiment",
                    "run_optuna_tuning",
                    {
                        "contract_id": contract.contract_id,
                        "recipe_id": plan.recipe_id,
                        "model_family": plan.model_family,
                        "n_trials": plan.optuna_trials,
                        "timeout_sec": plan.optuna_timeout_sec,
                        "seed": contract.seed,
                    },
                )
            else:
                raw_rec = await sandbox.call_tool(
                    "execute_experiment",
                    "run_cv_experiment",
                    {
                        "contract_id": contract.contract_id,
                        "recipe_id": plan.recipe_id,
                        "model_family": plan.model_family,
                        "model_params": plan.model_params,
                        "hypothesis": plan.hypothesis,
                    },
                )

            record = ExperimentRecord.model_validate(raw_rec)
            try:
                err_info = await sandbox.call_tool(
                    "execute_experiment",
                    "inspect_experiment_errors",
                    {"experiment_id": record.experiment_id},
                )
                record = record.model_copy(update={"error_slices_summary": err_info.get("summary")})
            except Exception:
                pass

            improved = record.cv_score_mean is not None and _is_better(
                record.cv_score_mean, state.best_score, contract.metric_direction
            )
            best_score = record.cv_score_mean if improved else state.best_score
            best_id = record.experiment_id if improved else state.best_experiment_id
            budget.no_improve_streak = 0 if improved else budget.no_improve_streak + 1
            budget.current_iteration += 1
            budget.current_repair_retries = 0

            _emit(
                "execute_experiment",
                "end",
                {
                    "status": "success",
                    "experiment_id": record.experiment_id,
                    "cv_score": record.cv_score_mean,
                    "improved": improved,
                },
            )
            return {
                "experiments": [*state.experiments, record],
                "best_score": best_score,
                "best_experiment_id": best_id,
                "budget": budget,
                "last_error": None,
                "next_action": "continue",
            }
        except Exception as exc:
            err_msg = str(exc)
            if budget.current_repair_retries < budget.max_repair_retries:
                _emit("execute_experiment", "end", {"status": "error_to_repair", "error": err_msg})
                return {"last_error": err_msg, "next_action": "repair"}

            failed_rec = ExperimentRecord(
                experiment_id=f"exp_failed_{budget.current_iteration + 1}",
                iteration=budget.current_iteration + 1,
                contract_id=contract.contract_id,
                recipe_id=plan.recipe_id,
                model_family=plan.model_family,
                hypothesis=plan.hypothesis,
                status="failed",
                error_message=err_msg,
            )
            budget.current_iteration += 1
            budget.current_repair_retries = 0
            budget.no_improve_streak += 1
            _emit("execute_experiment", "end", {"status": "failed", "error": err_msg})
            return {
                "experiments": [*state.experiments, failed_rec],
                "budget": budget,
                "last_error": err_msg,
                "next_action": "continue",
            }

    async def repair(state: AgentState) -> dict[str, Any]:
        _emit("repair", "start", {"attempt": state.budget.current_repair_retries + 1})
        assert state.cv_contract is not None and state.pending_experiment is not None
        plan = state.pending_experiment
        repaired_recipe_id = f"{plan.recipe_id}_fix{state.budget.current_repair_retries + 1}"
        user_msg = (
            f"Failed ExperimentPlan:\n{plan.model_dump_json(indent=2)}\n\n"
            f"Execution Error:\n{state.last_error}\n\n"
            f"Available recipes: { {k: v.output_columns for k, v in state.recipes.items()} }\n"
            f"Suggested repaired new_recipe_id: {repaired_recipe_id}"
        )
        _, observed, calls, tokens = await _run_tool_loop(
            node_name="repair",
            role="repair",
            system_prompt=REPAIR_SYSTEM_PROMPT,
            prompt_version=PROMPT_VERSIONS["repair"],
            initial_user_msg=user_msg,
            stage="repair",
            max_turns=3,
            llm=llm,
            sandbox=sandbox,
            state=state,
        )

        recipes = dict(state.recipes)
        last_created_recipe: str | None = None
        for item in observed:
            res = item.get("result")
            if isinstance(res, dict) and "recipe_id" in res and "output_columns" in res:
                rid = res["recipe_id"]
                parent_id = res.get("parent_recipe_id")
                parent_steps = recipes[parent_id].steps if parent_id in recipes else []
                recipes[rid] = RecipeSummary(
                    recipe_id=rid,
                    dataset_id=state.cv_contract.dataset_id,
                    parent_recipe_id=parent_id,
                    steps=[*parent_steps, res["step_applied"]],
                    output_columns=res["output_columns"],
                )
                last_created_recipe = rid

        dec_input = (
            f"{user_msg}\n\nRepair tool outputs:\n{json.dumps(observed, default=str)[:4000]}\n"
            f"Valid recipes: {list(recipes.keys())}"
        )
        decision, dec_res = await llm.generate_structured(
            node_name="repair",
            role="repair",
            system_prompt=REPAIR_DECISION_SYSTEM_PROMPT,
            prompt_version=PROMPT_VERSIONS["repair"],
            user_content=dec_input,
            response_model=PlanDecision,
        )
        target_recipe = decision.recipe_id
        if target_recipe not in recipes:
            target_recipe = last_created_recipe or state.cv_contract.baseline_recipe_id

        repaired_plan = ExperimentPlan(
            experiment_id=plan.experiment_id,
            hypothesis=decision.hypothesis,
            recipe_id=target_recipe,
            model_family=decision.model_family,
            execution_mode=decision.execution_mode,
            model_params=decision.model_params,
            optuna_trials=decision.optuna_trials,
        )
        budget = state.budget.model_copy()
        budget.current_repair_retries += 1
        budget.llm_calls_used += calls + dec_res.llm_calls
        budget.total_tokens_used += tokens + dec_res.input_tokens + dec_res.output_tokens
        _emit("repair", "end", {"repaired_recipe_id": repaired_plan.recipe_id})
        return {
            "recipes": recipes,
            "pending_experiment": repaired_plan,
            "budget": budget,
        }

    async def reflect_and_decide(state: AgentState) -> dict[str, Any]:
        _emit("reflect_and_decide", "start")
        latest = state.experiments[-1] if state.experiments else None
        elapsed_sec = (datetime.now(UTC) - state.budget.started_at).total_seconds()
        hard_stop_reason: str | None = None
        if state.budget.current_iteration >= state.budget.max_iterations:
            hard_stop_reason = "Reached max_iterations budget."
        elif state.budget.llm_calls_used >= state.budget.max_llm_calls:
            hard_stop_reason = "Reached max_llm_calls budget."
        elif state.budget.no_improve_streak >= state.budget.early_stop_patience:
            hard_stop_reason = "Reached early_stop_patience without CV improvement."
        elif elapsed_sec >= state.budget.max_wall_clock_sec:
            hard_stop_reason = "Reached max_wall_clock_sec budget."

        user_msg = (
            f"Latest experiment: {latest.model_dump_json() if latest else 'None'}\n"
            f"Best score: {state.best_score} ({state.best_experiment_id})\n"
            f"Budget: iter={state.budget.current_iteration}/{state.budget.max_iterations}, "
            f"llm_calls={state.budget.llm_calls_used}/{state.budget.max_llm_calls}, "
            f"no_improve_streak={state.budget.no_improve_streak}/{state.budget.early_stop_patience}\n"
            f"Hard stop triggered: {hard_stop_reason}"
        )
        decision, llm_res = await llm.generate_structured(
            node_name="reflect_and_decide",
            role="reflector",
            system_prompt=REFLECTOR_SYSTEM_PROMPT,
            prompt_version=PROMPT_VERSIONS["reflector"],
            user_content=user_msg,
            response_model=ReflectionDecision,
        )
        budget = state.budget.model_copy()
        budget.llm_calls_used += llm_res.llm_calls
        budget.total_tokens_used += llm_res.input_tokens + llm_res.output_tokens

        should_stop = bool(hard_stop_reason) or (not decision.should_continue)
        next_act = "stop" if should_stop else "continue"
        _emit(
            "reflect_and_decide",
            "end",
            {"next_action": next_act, "lesson": decision.lesson_learned},
        )
        return {
            "lessons_learned": [*state.lessons_learned, decision.lesson_learned],
            "next_action": next_act,
            "budget": budget,
        }

    async def ensemble_and_report(state: AgentState) -> dict[str, Any]:
        _emit("ensemble_and_report", "start")
        assert state.cv_contract is not None
        contract = state.cv_contract
        successful = [
            e for e in state.experiments if e.status == "success" and e.cv_score_mean is not None
        ]
        reverse_sort = contract.metric_direction == "maximize"
        successful.sort(key=lambda e: e.cv_score_mean or 0.0, reverse=reverse_sort)

        # Prefer diverse model families first, then top scores
        chosen_ids: list[str] = []
        seen_families: set[str] = set()
        for exp in successful:
            if exp.model_family not in seen_families:
                chosen_ids.append(exp.experiment_id)
                seen_families.add(exp.model_family)
            if len(chosen_ids) >= 4:
                break
        if len(chosen_ids) < 2:
            chosen_ids = [e.experiment_id for e in successful[:3]]

        blend_res: BlendResult | None = None
        if len(chosen_ids) >= 2:
            try:
                raw_blend = await sandbox.call_tool(
                    "ensemble_and_report",
                    "blend_oof_predictions",
                    {
                        "contract_id": contract.contract_id,
                        "experiment_ids": chosen_ids,
                        "method": "optuna_weights",
                    },
                )
                blend_res = BlendResult.model_validate(raw_blend)
            except Exception:
                blend_res = None

        exec_summary_prompt = (
            f"Problem: {state.problem_spec.user_prompt}\n"
            f"CVContract: {contract.cv_strategy} ({contract.n_splits} folds), "
            f"metric={contract.metric}\n"
            f"Best single score: {state.best_score} ({state.best_experiment_id})\n"
            f"Blend result: {blend_res.model_dump_json() if blend_res else 'None'}\n"
            f"Lessons learned: {state.lessons_learned}"
        )
        summary_res = await llm.chat_with_tools(
            node_name="ensemble_and_report",
            role="report",
            system_prompt=REPORT_SYSTEM_PROMPT,
            prompt_version=PROMPT_VERSIONS["report"],
            messages=[{"role": "user", "content": exec_summary_prompt}],
            tools=[],
        )

        budget = state.budget.model_copy()
        budget.llm_calls_used += summary_res.llm_calls
        budget.total_tokens_used += summary_res.input_tokens + summary_res.output_tokens

        lines = [
            f"# Autonomous ML Run Report (`{state.run_id}`)",
            "",
            f"**Objective:** {state.problem_spec.user_prompt}",
            f"**Dataset ID:** `{state.problem_spec.dataset_id}` | "
            f"**Target:** `{contract.target_col}`",
            f"**CV Contract:** `{contract.cv_strategy}` ({contract.n_splits} folds, "
            f"seed={contract.seed}) | **Metric:** `{contract.metric}` "
            f"({contract.metric_direction})",
            f"**Dropped Columns:** `{contract.dropped_cols}`",
            "",
            "## Executive Summary",
            _strip_summary_heading(summary_res.content) or "Run completed.",
            "",
            "## Experiment Progression",
            "| Iter | Experiment ID | Model | Recipe | Status | CV Mean | Std | MLflow Run |",
            "|---|---|---|---|---|---|---|---|",
        ]
        for exp in state.experiments:
            cv_str = f"{exp.cv_score_mean:.6f}" if exp.cv_score_mean is not None else "FAILED"
            std_str = f"{exp.cv_score_std:.6f}" if exp.cv_score_std is not None else "-"
            lines.append(
                f"| {exp.iteration} | `{exp.experiment_id}` | {exp.model_family} | "
                f"`{exp.recipe_id}` | {exp.status} | {cv_str} | {std_str} | "
                f"`{exp.mlflow_run_id or '-'}` |"
            )

        if blend_res is not None:
            lines.extend(
                [
                    "",
                    "## Ensemble Result",
                    f"- **Method:** `{blend_res.method}` across "
                    f"`{blend_res.source_experiment_ids}`",
                    f"- **Weights:** `{blend_res.weights}`",
                    f"- **Ensemble CV ({contract.metric}):** `{blend_res.cv_score}` "
                    f"(Best single: `{blend_res.best_single_cv_score}`, "
                    f"Improved: `{blend_res.improved_over_best_single}`)",
                    f"- **Test Predictions:** `{blend_res.test_preds_path or 'N/A'}`",
                ]
            )

        lines.extend(
            [
                "",
                "## Key Lessons Learned",
                *[f"- {lesson}" for lesson in state.lessons_learned],
                "",
                "## Telemetry",
                f"- **LLM Calls:** {budget.llm_calls_used} | "
                f"**Total Tokens:** {budget.total_tokens_used}",
                f"- **Trace Log:** `{tracer.trace_file}`",
            ]
        )
        report_md = "\n".join(lines)
        report_path = Path(tracer.run_dir) / "report.md"
        report_path.write_text(report_md, encoding="utf-8")

        _emit("ensemble_and_report", "end", {"report_path": str(report_path)})
        return {
            "blend_result": blend_res,
            "final_report_md": report_md,
            "report_path": str(report_path),
            "budget": budget,
        }

    return {
        "problem_intake": problem_intake,
        "eda": eda,
        "lock_cv_contract": lock_cv_contract,
        "baseline": baseline,
        "plan_and_fe": plan_and_fe,
        "execute_experiment": execute_experiment,
        "repair": repair,
        "reflect_and_decide": reflect_and_decide,
        "ensemble_and_report": ensemble_and_report,
    }
