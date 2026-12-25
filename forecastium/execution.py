"""Run a single assignment through a local CLI or a recorded response."""

import asyncio
import json
import re
from dataclasses import dataclass
from pathlib import Path
from time import monotonic
from typing import Protocol
from urllib.parse import urlsplit

from pydantic import ValidationError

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


# Forecasting, prediction-market and betting sites. Their numbers for a question are
# other forecasts, not evidence, and would let an agent copy the community estimate.
FORECASTING_SITES = (
    "metaculus.com",
    "manifold.markets",
    "polymarket.com",
    "kalshi.com",
    "predictit.org",
    "gjopen.com",
    "goodjudgment.com",
    "betfair.com",
    "smarkets.com",
)


def forecasting_site(url):
    host = (urlsplit(str(url)).hostname or "").lower()
    return any(host == site or host.endswith("." + site) for site in FORECASTING_SITES)


def drop_forecasting_sites(result, meta):
    """Remove findings from forecasting sites and record their hosts in meta."""
    blocked = [f for f in result.findings if forecasting_site(f.url)]
    if not blocked:
        return result
    meta["blocked_sources"] = sorted({urlsplit(str(f.url)).hostname for f in blocked})
    return result.model_copy(update={"findings": [f for f in result.findings if f not in blocked]})


def shown(value, limit=40):
    """A model-written ID made safe to log: printable and at most `limit` characters."""
    text = "".join(c if c.isprintable() else "?" for c in str(value))
    return text if len(text) <= limit else text[: limit - 1] + "…"


def clean_reasons(raw, evidence, meta):
    """Keep only citations of known evidence IDs, and only reasons that still cite one.

    Strict structured output cannot enforce a minimum list length or a set of IDs,
    so a model may return a reason with no citation, an unknown ID, or several IDs
    in one string. One such reason should not void the forecast. Dropped reasons
    and unknown IDs are counted in meta. If every reason was dropped and some cited
    unknown IDs, the forecast fails with those IDs named.
    """
    if not isinstance(raw, dict) or not isinstance(raw.get("reasons"), list):
        return raw
    kept, unknown = [], []
    for reason in raw["reasons"]:
        citations = reason.get("citations") if isinstance(reason, dict) else None
        if not isinstance(citations, list):
            kept.append(reason)  # Leave malformed reasons to schema validation.
            continue
        known = []
        for citation in citations:
            parts = re.split(r"[\s,;]+", citation) if isinstance(citation, str) else [citation]
            for part in filter(None, parts):
                if isinstance(part, str) and part in evidence:
                    if part not in known:
                        known.append(part)
                elif shown(part) not in unknown:
                    unknown.append(shown(part))
        if known:
            kept.append({**reason, "citations": known})
    if dropped := len(raw["reasons"]) - len(kept):
        meta["dropped_reasons"] = dropped
    if unknown:
        meta["unknown_citations"] = unknown[:10]
        if not kept:
            raise ValueError("Unknown evidence citation: " + ", ".join(unknown[:5]))
    return {**raw, "reasons": kept}


class Runner(Protocol):
    """Starts one assignment. Production uses LocalAgents; tests supply doubles."""

    mode: str

    async def invoke(self, task, agent, message, schema, metadata) -> dict: ...


class Stop(Exception):
    """An assignment failed or exceeded its deadline."""


@dataclass(frozen=True)
class AgentExecutor:
    journal: Journal
    runner: Runner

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
            if schema is Forecast:
                raw = clean_reasons(raw, context["evidence"], meta)
            result = schema.model_validate(raw)
            if isinstance(result, Forecast):
                for reason in result.reasons:
                    if not set(reason.citations).issubset(context["evidence"]):
                        raise ValueError("Unknown evidence citation")
            if isinstance(result, Research):
                result = drop_forecasting_sites(result, meta)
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
