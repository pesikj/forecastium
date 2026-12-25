"""Metaculus questions in, binary forecasts out. Never log the key or response bodies."""

import re
from dataclasses import dataclass
from datetime import datetime
from urllib.parse import urlsplit

from pydantic import ValidationError

from .models import Question

BASE = "https://www.metaculus.com/api"
KEY = "METACALCULUS_API_KEY"
HOSTS = {"www.metaculus.com", "metaculus.com"}
NO = "Resolves No if the Yes criteria above are not met."


@dataclass(frozen=True)
class Target:
    post_id: int
    question_id: int
    question: Question


def post_id(ref: str) -> int:
    ref = ref.strip()
    if ref.isdigit() and int(ref) > 0:
        return int(ref)
    parts = urlsplit(ref)
    match = re.match(r"^/questions/(\d+)(/|$)", parts.path)
    if parts.scheme in ("http", "https") and parts.hostname in HOSTS and match:
        number = int(match.group(1))
        if number > 0:
            return number
    raise ValueError("Expected a Metaculus question URL or number")


def resolve_time(question):
    """Only checked for consistency and shown to agents, so fall back to the close time."""
    close, resolve = question.get("scheduled_close_time"), question.get("scheduled_resolve_time")
    try:
        if datetime.fromisoformat(resolve) >= datetime.fromisoformat(close):
            return resolve
    except (TypeError, ValueError):
        pass
    return close


def to_target(post: dict, at: datetime) -> Target:
    number = post.get("id")
    question = post.get("question")
    if not isinstance(question, dict):
        raise ValueError(f"Metaculus post {number} is not a single question")  # noqa: TRY004
    kind = question.get("type")
    if kind != "binary":
        raise ValueError(f"Only binary questions are supported (got {kind})")
    for status in (post.get("status"), question.get("status")):
        if status != "open":
            raise ValueError(f"Metaculus question {number} is not open ({status})")
    title = (question.get("title") or "").strip()
    criteria = (question.get("resolution_criteria") or "").strip()
    if not title or not criteria:
        raise ValueError(f"Metaculus question {number} has no title or resolution criteria")
    fine_print = (question.get("fine_print") or "").strip()
    try:
        built = Question(
            id=f"metaculus-{number}",
            question=title,
            yes=criteria,
            no=f"{NO} {fine_print}" if fine_print else NO,
            source=f"https://www.metaculus.com/questions/{number}/",
            background=(question.get("description") or "").strip() or None,
            deadline=question.get("scheduled_close_time"),
            resolve_at=resolve_time(question),
        )
    except ValidationError as e:
        raise ValueError(f"Metaculus question {number} has invalid data: {e}") from e
    if built.deadline <= at:
        raise ValueError(f"Metaculus question {number} has closed")
    return Target(post_id=number, question_id=question.get("id"), question=built)
