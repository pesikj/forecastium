"""The only live agent entry points. Never interpret model text as a command."""

import asyncio
import json
import os
import shutil
import signal
from contextlib import suppress
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import urlsplit

from .models import Research


def output_schema(model):
    # Both CLIs support a subset of JSON Schema. Keep value checks in Pydantic.
    def strip(value):
        if isinstance(value, dict):
            return {
                k: strip(v)
                for k, v in value.items()
                if k
                not in {
                    "minimum",
                    "maximum",
                    "maxItems",
                    "minItems",
                    "minLength",
                    "maxLength",
                    "format",
                    "title",
                }
            }
        if isinstance(value, list):
            return [strip(v) for v in value]
        return value

    return json.dumps(strip(model.model_json_schema()))


def command(agent, schema, directory):
    backend = agent.backend
    web = schema is Research
    response = output_schema(schema)
    if backend == "codex":
        path = directory / "response.json"
        path.write_text(response)
        disabled = (
            "shell_tool",
            "multi_agent",
            "multi_agent_v2",
            "hooks",
            "plugins",
            "apps",
            "browser_use",
            "computer_use",
            "memories",
        )
        return [
            "exec",
            "--ignore-user-config",
            "--skip-git-repo-check",
            "--ephemeral",
            "--sandbox",
            "read-only",
            "-c",
            'approval_policy="never"',
            "-c",
            'web_search="live"' if web else 'web_search="disabled"',
            *[part for feature in disabled for part in ("--disable", feature)],
            *(["--model", agent.model] if agent.model else []),
            *(["-c", f'model_reasoning_effort="{agent.effort}"'] if agent.effort else []),
            "--output-schema",
            str(path),
            "--json",
            "-",
        ]
    if backend == "claude":
        tools = "WebSearch,WebFetch" if web else ""
        return [
            "--print",
            "--safe-mode",
            "--restricted",
            "--strict-mcp-config",
            "--no-session-persistence",
            "--no-chrome",
            "--permission-mode",
            "dontAsk",
            "--tools",
            tools,
            *(["--allowedTools", tools] if web else []),
            *(["--model", agent.model] if agent.model else []),
            *(["--effort", agent.effort] if agent.effort else []),
            "--output-format",
            "stream-json",
            "--verbose",
            "--json-schema",
            response,
        ]
    raise ValueError("Unsupported CLI")


async def process(executable, args, cwd, message):
    proc = await asyncio.create_subprocess_exec(
        executable,
        *args,
        cwd=cwd,
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
        start_new_session=True,
    )
    try:
        stdout, stderr = await proc.communicate(message.encode())
    except asyncio.CancelledError:
        # Stop any descendants holding pipes open as well as the CLI itself.
        with suppress(ProcessLookupError):
            os.killpg(proc.pid, signal.SIGKILL)
        await proc.wait()
        raise
    return proc.returncode, stdout, stderr


def failure(stderr):
    text = stderr.lower()
    if any(w in text for w in (b"login", b"unauthorized", b"authentication", b"sign in")):
        return "CLI authentication required"
    if any(w in text for w in (b"unknown option", b"unexpected argument", b"unknown feature")):
        return "CLI does not support required options"
    if any(w in text for w in (b"network", b"connect", b"dns")):
        return "CLI network failure"
    if b"permission denied" in text or b"operation not permitted" in text:
        return "CLI permission error"
    return "CLI failed. Check sign-in, connectivity and CLI version"


def usage_counts(event):
    usage = {
        key: value
        for key, value in (event.get("usage") or {}).items()
        if key.endswith("_tokens") and isinstance(value, (int, float))
    }
    cost = event.get("total_cost_usd")
    if isinstance(cost, (int, float)):
        usage["total_cost_usd"] = cost
    return usage or None


def tool_event(name, query):
    if isinstance(query, str) and query.startswith(("https://", "http://")):
        url = urlsplit(query)
        query = f"{url.scheme}://{url.hostname}{url.path}"
    return {"tool": name, "query": query if isinstance(query, str) else None}


def parse_events(backend, raw, web, meta):
    completed = False
    tools = meta["tools"] = []
    answer = None
    final = False
    for line in raw.splitlines():
        if not line.strip():
            continue
        event = json.loads(line)
        kind = event["type"]
        if backend == "codex":
            if kind in ("turn.failed", "error"):
                raise ValueError("Codex reported an error")
            if kind == "turn.completed":
                meta["usage"] = usage_counts(event)
                completed = True
            if kind.startswith("item."):
                item = event["item"]
                name = item["type"]
                if name == "web_search" and web:
                    if kind == "item.completed":
                        tools.append(tool_event(name, item.get("query")))
                elif name == "agent_message":
                    # Codex 0.179+ tags progress notes "commentary"; keep the final answer.
                    if kind == "item.completed" and not final:
                        answer = item["text"]
                        final = item.get("phase") == "final_answer"
                elif name == "tool_call" and web and item.get("tool") == "exec":
                    # Codex 0.179+ wraps each web search in an "exec" tool call; the
                    # search itself arrives as its own web_search item.
                    pass
                elif name not in ("reasoning", "todo_list"):
                    raise ValueError("Unexpected Codex tool or item")
        elif kind == "system" and event.get("subtype") == "init":
            meta["model"] = event.get("model")
        elif kind == "assistant":
            for block in event["message"]["content"]:
                if block["type"] != "tool_use":
                    continue
                name = block["name"]
                if name == "StructuredOutput":
                    continue
                if not web or name not in ("WebSearch", "WebFetch"):
                    raise ValueError("Unexpected Claude tool")
                params = block.get("input", {})
                tools.append(tool_event(name, params.get("query") or params.get("url")))
        elif kind == "result":
            if event.get("is_error") or event.get("permission_denials"):
                raise ValueError("Claude reported an error or permission denial")
            answer = event.get("structured_output") or event.get("result")
            meta["usage"] = usage_counts(event)
            completed = True
    if not completed:
        raise ValueError(f"{backend} returned an incomplete turn")
    if isinstance(answer, str):
        answer = json.loads(answer)
    if not isinstance(answer, dict):
        raise TypeError("No structured output from CLI")
    if web and answer.get("findings") and not tools:
        raise ValueError("Research sources require observed web activity")
    return answer


class LocalAgents:
    mode = "live"

    def __init__(self, openrouter_transport=None):
        self.versions = {}
        self.openrouter_transport = openrouter_transport

    async def invoke(self, task, agent, message, schema, metadata):
        backend = agent.backend
        if backend == "openrouter":
            # Imported here because openrouter.py reuses this module's schema and tool helpers.
            from . import openrouter

            return await openrouter.invoke(
                agent, message, schema, metadata, transport=self.openrouter_transport
            )
        with TemporaryDirectory(prefix="forecastium-") as directory:
            args = command(agent, schema, Path(directory))
            executable = shutil.which(backend)
            if not executable:
                raise ValueError(f"{backend} unavailable on PATH")
            executable = os.path.abspath(executable)
            if executable not in self.versions:
                code, out, err = await process(executable, ["--version"], directory, "")
                if code or not out.strip():
                    raise ValueError(f"Unable to check {backend} version")
                self.versions[executable] = out.decode().strip().splitlines()[-1]
            metadata.update(version=self.versions[executable], exit_code=None, launched=True)
            code, out, err = await process(executable, args, directory, message)
            metadata["exit_code"] = code
            if code:
                raise ValueError(failure(err + out))
            try:
                return parse_events(backend, out, schema is Research, metadata)
            except (TypeError, KeyError, AttributeError, json.JSONDecodeError, UnicodeError) as e:
                raise ValueError(f"Malformed {backend} event stream") from e
