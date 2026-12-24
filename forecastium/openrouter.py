"""OpenRouter chat completions as a backend. Never store the API key or raw responses."""

import json
import os
from collections.abc import Mapping
from pathlib import Path
from urllib.parse import urlsplit

from .agents import output_schema, tool_event
from .models import Research

KEY = "OPENROUTER_API_KEY"


def read_env_file(path):
    values = {}
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except FileNotFoundError:
        return values
    for line in lines:
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        line = line.removeprefix("export ").strip()
        name, value = (part.strip() for part in line.split("=", 1))
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        values[name] = value
    return values


def api_key(environ: Mapping[str, str] = os.environ, path: Path = Path(".env")) -> str:
    key = environ.get(KEY) or read_env_file(path).get(KEY)
    if not key:
        raise ValueError(f"{KEY} not set")
    return key


def request_body(agent, schema, message):
    body = {
        "model": agent.model,
        "messages": [{"role": "user", "content": message}],
        "response_format": {
            "type": "json_schema",
            "json_schema": {
                "name": schema.__name__,
                "strict": True,
                "schema": json.loads(output_schema(schema)),
            },
        },
        # Only providers that honor every setting below, and that keep no prompts.
        "provider": {"require_parameters": True, "data_collection": "deny"},
    }
    if agent.effort:
        body["reasoning"] = {"effort": agent.effort}
    if schema is Research:
        body["plugins"] = [{"id": "web", "max_results": 5}]
    return body


def normalize(url):
    parts = urlsplit(url)
    return f"{parts.scheme.lower()}://{(parts.hostname or '').lower()}{parts.path.rstrip('/')}"


def unfence(text):
    text = text.strip()
    if text.startswith("```"):
        text = text.removeprefix("```json").removeprefix("```").removesuffix("```")
    return text.strip()


def usage(data):
    raw = data.get("usage") or {}
    counts = {
        k: raw[k]
        for k in ("prompt_tokens", "completion_tokens", "total_tokens")
        if isinstance(raw.get(k), (int, float))
    }
    reasoning = (raw.get("completion_tokens_details") or {}).get("reasoning_tokens")
    if isinstance(reasoning, (int, float)):
        counts["reasoning_tokens"] = reasoning
    if isinstance(raw.get("cost"), (int, float)):
        counts["total_cost_usd"] = raw["cost"]
    return counts or None


def parse_response(data, web, meta):
    try:
        choice = data["choices"][0]
        message = choice["message"]
        meta["model"] = data.get("model")
        meta["usage"] = usage(data)
        if choice.get("finish_reason") == "length" or not (message.get("content") or "").strip():
            raise ValueError("Incomplete openrouter response")
        answer = json.loads(unfence(message["content"]))
        cited = [
            a["url_citation"]["url"]
            for a in message.get("annotations") or []
            if a.get("type") == "url_citation"
        ]
    except (KeyError, IndexError, TypeError, AttributeError, json.JSONDecodeError) as e:
        raise ValueError("Malformed openrouter response") from e
    if not isinstance(answer, dict):
        raise ValueError("Malformed openrouter response")  # noqa: TRY004
    meta["tools"] = [tool_event("web", url) for url in cited] if web else []
    if web:
        sources = {normalize(url) for url in cited}
        for finding in answer.get("findings") or []:
            url = finding.get("url") if isinstance(finding, dict) else None
            if isinstance(url, str) and normalize(url) not in sources:
                raise ValueError("Finding not among OpenRouter search results")
    return answer
