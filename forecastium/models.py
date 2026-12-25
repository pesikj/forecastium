"""Validated input and handoffs between independent agent contexts."""

import operator
from datetime import UTC, date, datetime
from typing import Annotated, Literal
from urllib.parse import parse_qsl

from pydantic import (
    AwareDatetime,
    BaseModel,
    ConfigDict,
    Field,
    HttpUrl,
    StringConstraints,
    field_validator,
    model_validator,
)


def now():
    return datetime.now(UTC)


Text = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
Probability = Annotated[float, Field(strict=True, ge=0, le=1, allow_inf_nan=False)]
Backend = Literal["codex", "claude", "openrouter"]
# Reasoning effort levels each backend accepts.
EFFORTS = {
    "codex": ("minimal", "low", "medium", "high", "xhigh"),
    "claude": ("low", "medium", "high", "xhigh", "max"),
    "openrouter": ("none", "minimal", "low", "medium", "high", "xhigh", "max"),
}


class Record(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


class Agent(Record):
    """Which backend handles a role, with an optional model and effort.

    Omitted values mean the CLI default. OpenRouter has no default model, so it requires one.
    """

    backend: Backend
    model: Text | None = None
    effort: Text | None = None

    @model_validator(mode="before")
    @classmethod
    def shorthand(cls, value):
        # A bare backend name such as "codex" keeps the CLI's default model and effort.
        return {"backend": value} if isinstance(value, str) else value

    @model_validator(mode="after")
    def check_effort(self):
        if self.backend == "openrouter" and self.model is None:
            raise ValueError("openrouter requires a model")
        allowed = EFFORTS[self.backend]
        if self.effort is not None and self.effort not in allowed:
            raise ValueError(f"{self.backend} effort must be one of: {', '.join(allowed)}")
        if self.model is not None and (self.model.startswith("-") or not self.model.isprintable()):
            raise ValueError("Invalid model name")
        return self


class Config(Record):
    planner: Agent = Agent(backend="codex")
    history: Agent = Agent(backend="codex")
    current: Agent = Agent(backend="claude")
    verify: Agent = Agent(backend="codex")
    forecaster: Agent = Agent(backend="codex")
    critic: Agent = Agent(backend="claude")
    timeout_seconds: float = Field(default=180, gt=0, allow_inf_nan=False)


class Question(Record):
    id: Text
    question: Text
    yes: Text
    no: Text
    source: Text
    background: Text | None = None
    deadline: AwareDatetime
    resolve_at: AwareDatetime

    @model_validator(mode="after")
    def check_rules(self):
        if self.resolve_at < self.deadline:
            raise ValueError("Expected resolution must be at or after the forecast deadline")
        if self.yes.casefold() == self.no.casefold():
            raise ValueError("Yes and No criteria must differ")
        return self


class Task(Record):
    kind: Literal["history", "current", "verify"]
    query: Text
    why: Text

    @property
    def key(self):
        return "".join(c for c in self.query.casefold() if c.isalnum())


class Plan(Record):
    reason: Text
    tasks: list[Task] = Field(max_length=2)


class Finding(Record):
    claim: Text
    excerpt: Text
    url: HttpUrl
    published: date | None

    @field_validator("url")
    @classmethod
    def public_url(cls, value):
        sensitive = {
            "key",
            "api_key",
            "apikey",
            "token",
            "access_token",
            "signature",
            "sig",
            "x-amz-signature",
            "x-goog-signature",
            "password",
        }
        keys = {k.casefold() for k, _ in parse_qsl(value.query or "")}
        if value.username or value.password or keys & sensitive:
            raise ValueError("Source URLs must omit credentials")
        return value


class Research(Record):
    findings: list[Finding]
    limitations: Text


class Reason(Record):
    text: Text
    citations: list[Text] = Field(
        min_length=1,
        description="IDs of the evidence findings that support this reason; at least one. "
        "Leave out any reason you cannot cite.",
    )


class Forecast(Record):
    prior: Probability | None
    probability: Probability | None
    reasons: list[Reason]
    uncertainty: Text

    @model_validator(mode="after")
    def check_reasons(self):
        if self.probability is not None and not self.reasons:
            raise ValueError("Forecast must include cited reasons")
        return self


class Critique(Record):
    review: Text
    followup: Task | None


Strategy = Literal["single", "adaptive", "paired"]


def branches(strategy: Strategy):
    return ("single", "adaptive") if strategy == "paired" else (strategy,)


class ResearchJob(Record, frozen=True):
    question: Question
    config: Config
    name: str
    task: Task


class ResearchReport(Research, frozen=True):
    failed: bool = False
    retrieved: AwareDatetime = Field(default_factory=now)


class Evidence(Finding, frozen=True):
    source_id: str
    retrieved: AwareDatetime


class StrategyResult(Record, frozen=True):
    status: Literal["ok", "failed", "abstained"]
    reason: str
    at: AwareDatetime = Field(default_factory=now)
    forecast: Forecast | None = None
    sources: dict[str, Evidence] = Field(default_factory=dict)


class OrchestrationDecision(Record, frozen=True):
    action: Literal[
        "delegate_research",
        "aggregate_evidence",
        "request_followup",
        "generate_forecast",
        "reuse_forecast",
        "abstain",
        "terminate",
    ]
    reason: Text
    strategy: Literal["single", "adaptive"] | None = None
    requested_tasks: list[Task] = Field(default_factory=list)


class ForecastState(Record, frozen=True):
    """Data for one graph invocation. Each worker returns its own named report."""

    question: Question
    config: Config
    strategy: Strategy
    decisions: Annotated[list[OrchestrationDecision], operator.add] = Field(default_factory=list)
    plan: Plan | None = None
    reports: Annotated[dict[str, ResearchReport], operator.or_] = Field(default_factory=dict)
    evidence: dict[str, Evidence] = Field(default_factory=dict)
    limitations: dict[str, str] = Field(default_factory=dict)
    draft: Forecast | None = None
    critique: Critique | None = None
    reason: str = ""
    new_evidence: bool = False
    results: dict[str, StrategyResult] = Field(default_factory=dict)


class Resolution(Record):
    outcome: Literal["yes", "no", "ambiguous", "annulled"]
    source: Text
    at: AwareDatetime = Field(default_factory=now)
