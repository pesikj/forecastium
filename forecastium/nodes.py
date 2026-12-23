"""LangGraph steps. Each step reads its input and returns only changes to state."""

from langgraph.runtime import Runtime

from .evidence import evidence_context, merge_evidence
from .execution import AgentExecutor, Stop
from .models import (
    Critique,
    Forecast,
    ForecastState,
    OrchestrationDecision,
    Plan,
    Research,
    ResearchJob,
    ResearchReport,
    StrategyResult,
    branches,
    now,
)


def stop(state: ForecastState, reason: str, status="failed") -> dict:
    if now() >= state.question.deadline:
        status, reason = "failed", "Forecast deadline passed"
    result = StrategyResult(status=status, reason=reason)
    action = "abstain" if status == "abstained" else "terminate"
    return {
        "results": {name: result for name in branches(state.strategy)},
        "decisions": [OrchestrationDecision(action=action, reason=reason)],
    }


async def plan(state: ForecastState, runtime: Runtime[AgentExecutor]) -> dict:
    try:
        proposal = await runtime.context.call(state, "plan", None, "planner", Plan)
    except Stop as error:
        return stop(state, str(error))
    unique = {}
    for task in proposal.tasks:
        if task.key:
            unique.setdefault(task.key, task)
    if not unique:
        return stop(state, proposal.reason, "abstained")
    tasks = list(unique.values())
    decision = OrchestrationDecision(
        action="delegate_research", reason=proposal.reason, requested_tasks=tasks
    )
    return {"plan": Plan(reason=proposal.reason, tasks=tasks), "decisions": [decision]}


def aggregate(state: ForecastState) -> dict:
    update = merge_evidence(state)
    count = len(update.get("evidence", state.evidence)) - len(state.evidence)
    reason = update.get("reason", f"Collected {count} distinct findings")
    decisions = [
        OrchestrationDecision(action="aggregate_evidence", reason=f"New distinct findings: {count}")
    ]
    if "followup" in state.reports:
        reuse_control = "single" in state.results and not update.get("new_evidence")
        decisions.append(
            OrchestrationDecision(
                action="reuse_forecast" if reuse_control else "generate_forecast",
                strategy="adaptive",
                reason=reason,
            )
        )
    update["decisions"] = decisions
    return update


async def research(job: ResearchJob, runtime: Runtime[AgentExecutor]) -> dict:
    parent = "critique" if job.name == "followup" else "plan"
    try:
        data = await runtime.context.call(
            job, job.name, parent, job.task.kind, Research, assignment=job.task.model_dump()
        )
        report = ResearchReport(**data.model_dump())
    except Stop as error:
        report = ResearchReport(findings=[], limitations=str(error), failed=True)
    return {"reports": {job.name: report}}


async def draft(state: ForecastState, runtime: Runtime[AgentExecutor]) -> dict:
    if not state.evidence:
        if any(report.failed for report in state.reports.values()):
            return stop(state, "No usable evidence after worker failure")
        return stop(state, "No sourced evidence available", "abstained")
    try:
        forecast = await runtime.context.call(
            state,
            "draft",
            list(state.limitations),
            "forecaster",
            Forecast,
            **evidence_context(state),
        )
    except Stop as error:
        return stop(state, str(error))
    return {"draft": forecast}


async def critique(state: ForecastState, runtime: Runtime[AgentExecutor]) -> dict:
    try:
        review = await runtime.context.call(
            state,
            "critique",
            "draft",
            "critic",
            Critique,
            draft=state.draft.model_dump(),
            **evidence_context(state),
        )
    except Stop as error:
        return stop(state, str(error))
    updates = {"critique": review}
    if state.strategy != "adaptive":
        updates["decisions"] = [
            OrchestrationDecision(
                action="generate_forecast",
                strategy="single",
                reason="Finalize from the initial evidence and critique",
            )
        ]
    return updates


def assess_gap(state: ForecastState) -> dict:
    task = state.critique.followup
    if task is None:
        reason = "Critic identified no material gap"
    elif not task.key or task.key in {t.key for t in state.plan.tasks}:
        task, reason = None, "Rejected duplicate or empty query"
    else:
        reason = task.why
    decision = OrchestrationDecision(
        action="request_followup"
        if task
        else ("reuse_forecast" if "single" in state.results else "generate_forecast"),
        strategy="adaptive",
        reason=reason,
        requested_tasks=[task] if task else [],
    )
    return {"decisions": [decision], "reason": reason}


def complete(state: ForecastState, name: str, result: StrategyResult) -> dict:
    if now() >= state.question.deadline:
        result = StrategyResult(status="failed", reason="Forecast deadline passed")
    decision = OrchestrationDecision(
        action="abstain" if result.status == "abstained" else "terminate",
        strategy=name,
        reason=result.reason,
    )
    return {"results": {**state.results, name: result}, "decisions": [decision]}


async def finalize(state: ForecastState, executor: AgentExecutor, name: str, reason: str) -> dict:
    try:
        answer = await executor.call(
            state,
            name,
            "followup" if state.new_evidence else "critique",
            "forecaster",
            Forecast,
            **evidence_context(state),
            draft=state.draft.model_dump(),
            review=state.critique.review,
        )
    except Stop as error:
        return complete(state, name, StrategyResult(status="failed", reason=str(error)))
    abstained = answer.probability is None
    result = StrategyResult(
        status="abstained" if abstained else "ok",
        reason=answer.uncertainty if abstained else reason,
        forecast=answer,
        sources={key: state.evidence[key] for r in answer.reasons for key in r.citations},
    )
    return complete(state, name, result)


async def single(state: ForecastState, runtime: Runtime[AgentExecutor]) -> dict:
    reason = "Single pass complete"
    return await finalize(state, runtime.context, "single", reason)


async def adaptive(state: ForecastState, runtime: Runtime[AgentExecutor]) -> dict:
    return await finalize(state, runtime.context, "adaptive", state.reason)


def reuse(state: ForecastState) -> dict:
    control = state.results["single"]
    reason = state.reason if control.status == "ok" else control.reason
    result = control.model_copy(update={"reason": reason, "at": now()})
    return complete(state, "adaptive", result)
