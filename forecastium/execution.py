"""Run a single assignment through a local CLI or a recorded response."""

import asyncio
import json
from dataclasses import dataclass
from pathlib import Path
from time import monotonic

from pydantic import ValidationError

from .agents import LocalAgents
from .journal import Journal
from .models import Critique, Forecast, ForecastState, Plan, Research, ResearchJob, now

PROMPT_DIRECTORY = Path(__file__).with_name("prompts")
PROMPT_FILES = {
    Plan: "planner.md",
    Research: "researcher.md",
    Forecast: "forecaster.md",
    Critique: "critic.md",
}


def prompt(question, schema, context):
    shared = (PROMPT_DIRECTORY / "shared.md").read_text(encoding="utf-8").rstrip("\n")
    instructions = (
        (PROMPT_DIRECTORY / PROMPT_FILES[schema]).read_text(encoding="utf-8").rstrip("\n")
    )
    return f"{shared}\n{instructions}\n" + json.dumps(
        {
            "as_of": now().isoformat(),
            "question": question.model_dump(mode="json"),
            "context": context,
        },
        ensure_ascii=False,
    )


class Simulation:
    mode = "simulation"

    def __init__(self, responses):
        self.responses = responses

    async def invoke(self, task, agent, message, schema, metadata):
        if task not in self.responses:
            raise ValueError(f"No recorded response for {task}")
        return self.responses[task]


class Stop(Exception):
    """An assignment failed or exceeded its deadline."""


@dataclass(frozen=True)
class AgentExecutor:
    journal: Journal
    runner: LocalAgents | Simulation

    async def call(self, state: ForecastState | ResearchJob, task, parent, role, schema, **context):
        question = state.question
        remaining = (question.deadline - now()).total_seconds()
        timeout = min(state.config.timeout_seconds, remaining)
        if timeout <= 0:
            raise Stop("Forecast deadline passed")
        agent = getattr(state.config, role)
        message = prompt(question, schema, context)
        self.journal.event(
            question.id,
            "start",
            task=task,
            parent=parent,
            role=role,
            backend=agent.backend,
            model=agent.model,
            effort=agent.effort,
            prompt=message,
        )
        start = monotonic()
        meta = {"usage": None}
        try:
            async with asyncio.timeout(timeout):
                raw = await self.runner.invoke(task, agent, message, schema, meta)
            if now() >= question.deadline:
                raise ValueError("Forecast deadline passed")
            result = schema.model_validate(raw)
            if isinstance(result, Forecast):
                for reason in result.reasons:
                    if not set(reason.citations).issubset(context["evidence"]):
                        raise ValueError("Unknown evidence citation")
            if isinstance(result, Research) and any(
                f.published and f.published > now().date() for f in result.findings
            ):
                raise ValueError("Source published in the future")
        except (ValueError, OSError, TimeoutError) as e:
            if isinstance(e, ValidationError):
                reason = "Invalid agent output: " + ", ".join(
                    str(err["loc"]) for err in e.errors(include_input=False)
                )
            else:
                reason = str(e) or "Worker timeout"
            self.journal.event(
                question.id,
                "failure",
                task=task,
                reason=reason,
                seconds=monotonic() - start,
                **meta,
            )
            raise Stop(f"{task}: {reason}") from e
        self.journal.event(
            question.id,
            "response",
            task=task,
            output=result.model_dump(mode="json"),
            seconds=monotonic() - start,
            **meta,
        )
        return result
