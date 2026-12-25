"""Metaculus questions in, binary forecasts out. Never log the key or response bodies."""

import re
from dataclasses import dataclass
from datetime import datetime
from urllib.parse import urlsplit

import httpx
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
    # The API is undocumented: refuse odd shapes now rather than after a paid run.
    texts = ("title", "resolution_criteria", "fine_print", "description")
    qid = question.get("id")
    if any(not isinstance(question.get(k) or "", str) for k in texts) or not (
        isinstance(qid, int) and not isinstance(qid, bool)
    ):
        raise ValueError(f"Metaculus question {number} has invalid data")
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


def headers(key):
    return {"Accept": "application/json", **({"Authorization": f"Token {key}"} if key else {})}


def status_error(status):
    if status in (401, 403):
        return ValueError("Metaculus authentication failed")
    return ValueError(f"Metaculus request failed ({status})")


async def request(method, path, key, transport, **kwargs):
    # Messages are fixed strings: bodies and the key never reach the journal.
    async with httpx.AsyncClient(transport=transport, timeout=30) as client:
        try:
            return await client.request(method, BASE + path, headers=headers(key), **kwargs)
        except httpx.HTTPError as e:
            raise ValueError("Metaculus network failure") from e


async def fetch(post_id: int, key: str | None, *, transport=None) -> dict:
    reply = await request("GET", f"/posts/{post_id}/", key, transport)
    if reply.status_code == 404:
        raise ValueError(f"Metaculus question {post_id} not found")
    if reply.status_code != 200:
        raise status_error(reply.status_code)
    try:
        data = reply.json()
    except ValueError as e:
        raise status_error(200) from e
    if not isinstance(data, dict):
        raise status_error(200)
    return data


def clamp(p: float) -> float:
    return min(max(p, 0.001), 0.999)


async def submit(question_id: int, probability: float, key: str, *, transport=None) -> float:
    sent = clamp(probability)
    body = [{"question": question_id, "source": "api", "probability_yes": sent}]
    reply = await request("POST", "/questions/forecast/", key, transport, json=body)
    if reply.status_code == 400:
        raise ValueError("Metaculus rejected the forecast (400)")
    if reply.status_code not in (200, 201):
        raise status_error(reply.status_code)
    return sent
