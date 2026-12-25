"""Keys from the environment or a local .env file. Never log the values."""

import os
from collections.abc import Mapping
from pathlib import Path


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


def lookup(name: str, environ: Mapping[str, str] = os.environ, path: Path = Path(".env")):
    """The environment wins over .env. Missing and empty values are None."""
    return environ.get(name) or read_env_file(path).get(name) or None


def secret(name: str, environ: Mapping[str, str] = os.environ, path: Path = Path(".env")) -> str:
    value = lookup(name, environ, path)
    if not value:
        raise ValueError(f"{name} not set")
    return value
