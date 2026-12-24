"""OpenRouter chat completions as a backend. Never store the API key or raw responses."""

import os
from collections.abc import Mapping
from pathlib import Path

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
