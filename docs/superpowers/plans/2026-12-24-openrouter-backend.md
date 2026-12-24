# OpenRouter Backend Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add `openrouter` as a third backend, selectable per role with `model` and `effort`. Research roles use OpenRouter's web search.

**Architecture:**
- A new module `forecastium/openrouter.py` calls OpenRouter's chat completions API with async `httpx`.
- It loads the API key, builds the request body, parses the response and maps errors to fixed messages.
- `LocalAgents.invoke` in `forecastium/agents.py` sends `openrouter` roles to it. Codex and Claude are unchanged.
- Research findings are accepted only if their URL is among the `url_citation` annotations OpenRouter returned.

**Tech Stack:** Python 3.11+, Pydantic 2, httpx 0.29 (already installed through LangGraph and LangSmith, declared as a direct dependency here), unittest, `httpx.MockTransport` for tests.

**Spec:** `docs/superpowers/specs/2026-12-24-openrouter-backend-design.md`

## Global Constraints

- **Branch:** work on a new branch `feature/openrouter` from `main`. Commit the spec and this plan as the first commit.
- **Endpoint and headers:** `POST https://openrouter.ai/api/v1/chat/completions` with `Authorization: Bearer <key>` and `X-OpenRouter-Title: Forecastium`.
- **Effort values:** `openrouter` accepts `none`, `minimal`, `low`, `medium`, `high`, `xhigh` and `max`.
- **Model is required:** `model` is mandatory when `backend: openrouter`.
- **Provider settings:** every request sends `provider: {require_parameters: true, data_collection: "deny"}`.
- **Research search:** research requests send `plugins: [{id: "web", max_results: 5}]`. Non-research requests send no `plugins`.
- **API key source:** `OPENROUTER_API_KEY` from the environment if it's set and non-empty, otherwise from `.env` in the current working directory.
- **Missing key:** stop with the error `OPENROUTER_API_KEY not set` before any request is sent.
- **Key secrecy:** the key never appears in the journal, metadata, exception messages or output. Response bodies are never stored.
- **Error messages, exact text:**
  - 401: `OpenRouter authentication required`
  - 402: `OpenRouter credits exhausted`
  - 429: `OpenRouter rate limit`
  - network error: `OpenRouter network failure`
  - other status: `OpenRouter request failed (<status>)`
  - a finding whose URL wasn't cited: `Finding not among OpenRouter search results`
- **Metadata:** `version: "openrouter-api"`, plus the served `model` from the response.
- **No retries and no fallback.**
- **Don't change** `configs/metaculus.yaml` or any prompt file.
- **Tests:** all raised errors are `ValueError`, so the existing `AgentExecutor` handling applies. Tests use `unittest` and never touch the network.
- **Lint:** line length 100. `uvx ruff check forecastium tests` and `uvx ruff format --check forecastium tests` must be clean.

## Review Focus

1. **A cheap model wraps its JSON in ```` ```json ```` code fences** despite the strict schema. The expected behaviour is to strip the fences and parse. This is tested in Task 3 (`test_fenced_json_is_parsed`).
2. **A finding URL differs from the cited URL only by an uppercase host, a trailing slash, a query or a fragment.** It should still be accepted. A different path should be rejected. Tested in Task 3 (`test_citation_matching_normalizes_urls`).
3. **`.env` written as `export OPENROUTER_API_KEY="sk-…"`, with spaces around `=`, or with a comment line.** The key should still be read. Tested in Task 2 (`test_env_file_variants`).
4. **The environment variable is set but empty** (`OPENROUTER_API_KEY=` in the shell). It should fall back to `.env`, not send an empty key. Tested in Task 2 (`test_empty_environment_value_falls_back_to_file`).
5. **A 200 response without `choices`, or with an `error` object.** This should give a clean `ValueError("Malformed openrouter response")`, not a `KeyError`. Tested in Task 3 (`test_malformed_response_is_value_error`).

---

### Task 1: Config accepts the `openrouter` backend

**Files:**
- Modify: `forecastium/models.py` (`Backend`, `EFFORTS`, `Agent.check_effort`)
- Test: `tests/test_lab.py` (`test_config_sets_model_and_effort_per_role` neighbourhood)

**Interfaces:**
- Produces: `Backend = Literal["codex", "claude", "openrouter"]`. `EFFORTS["openrouter"] == ("none", "minimal", "low", "medium", "high", "xhigh", "max")`. `Agent(backend="openrouter")` without `model` raises `ValidationError`.

- [ ] **Step 1: Create the branch and commit the docs**

```bash
git checkout main && git pull -q && git checkout -b feature/openrouter
git add docs/superpowers && git commit -m "Add OpenRouter backend design and plan"
```

- [ ] **Step 2: Write the failing test** `test_openrouter_config_requires_model` in `LabTest`:

```python
def test_openrouter_config_requires_model(self):
    from pydantic import ValidationError
    from forecastium.models import Agent, Config

    agent = Agent(backend="openrouter", model="mistralai/magistral-medium-2506", effort="none")
    self.assertEqual(agent.effort, "none")
    Config.model_validate({"critic": {"backend": "openrouter", "model": "mistralai/mistral-small"}})
    for bad in (
        {"backend": "openrouter"},
        "openrouter",
        {"backend": "openrouter", "model": "m", "effort": "extreme"},
    ):
        with self.assertRaises(ValidationError):
            Config.model_validate({"critic": bad})
```

- [ ] **Step 3: Run it and check that it fails**

Run: `uv run --frozen python -m unittest tests.test_lab.LabTest.test_openrouter_config_requires_model -v`
Expected: FAIL with a `ValidationError` on the first `Agent(...)` call.

- [ ] **Step 4: Implement it.** Add `"openrouter"` to `Backend`, add the `EFFORTS` entry, and in `Agent.check_effort` raise `ValueError("openrouter requires a model")` when `backend == "openrouter"` and `model is None`.

- [ ] **Step 5: Run the full suite and check that it passes**

Run: `uv run --frozen python -m unittest`
Expected: OK, 43 tests.

- [ ] **Step 6: Commit**

```bash
git add forecastium/models.py tests/test_lab.py
git commit -m "Accept openrouter backend in agent configuration"
```

---

### Task 2: API key loading

**Files:**
- Create: `forecastium/openrouter.py`
- Test: `tests/test_openrouter.py` (new, `unittest.TestCase` class `KeyLoading`)

**Interfaces:**
- Produces: `api_key(environ: Mapping[str, str] = os.environ, path: Path = Path(".env")) -> str`. It raises `ValueError("OPENROUTER_API_KEY not set")` when no non-empty key is found. A missing `.env` file is not an error.

- [ ] **Step 1: Write the failing tests.** Each test writes a temporary `.env` and passes its path:
  - `test_environment_wins_over_file`: `api_key({"OPENROUTER_API_KEY": "env"}, file containing OPENROUTER_API_KEY=file)` returns `"env"`.
  - `test_empty_environment_value_falls_back_to_file`: `{"OPENROUTER_API_KEY": ""}` with the file containing `OPENROUTER_API_KEY=file` returns `"file"`.
  - `test_env_file_variants`: these files each return `"sk-1"`:
    - `"# comment\n\nOPENROUTER_API_KEY=sk-1\n"`
    - `'export OPENROUTER_API_KEY="sk-1"\n'`
    - `"OPENROUTER_API_KEY = 'sk-1'\n"`
    - `"OTHER=x\nOPENROUTER_API_KEY=sk-1"`
  - `test_missing_key_raises`: `api_key({}, nonexistent_path)` and `api_key({}, file containing "OPENROUTER_API_KEY=\n")` both raise `ValueError` with the message `OPENROUTER_API_KEY not set`.

- [ ] **Step 2: Run them and check that they fail**

Run: `uv run --frozen python -m unittest tests.test_openrouter -v`
Expected: ERROR with `ModuleNotFoundError: forecastium.openrouter`.

- [ ] **Step 3: Implement `api_key`.** Use a line parser: skip blank lines and lines starting with `#`, drop a leading `export `, split on the first `=`, strip whitespace, and strip one pair of matching quotes. Use no new dependency.

- [ ] **Step 4: Run them and check that they pass**

Run: `uv run --frozen python -m unittest tests.test_openrouter -v`
Expected: OK.

- [ ] **Step 5: Commit**

```bash
git add forecastium/openrouter.py tests/test_openrouter.py
git commit -m "Load OpenRouter API key from environment or .env"
```

---

### Task 3: Request body and response parsing

**Files:**
- Modify: `forecastium/openrouter.py`
- Test: `tests/test_openrouter.py` (class `Payload`)

**Interfaces:**
- Consumes: `Agent` (Task 1). `output_schema(model) -> str` and `tool_event(name, query) -> dict` from `forecastium/agents.py`. Import them there. Don't duplicate them.
- Produces:
  - `request_body(agent: Agent, schema: type[BaseModel], message: str) -> dict`
  - `parse_response(data: dict, web: bool, meta: dict) -> dict`, which sets `meta["model"]`, `meta["tools"]` and `meta["usage"]` and returns the answer dict
  - `normalize(url: str) -> str`

- [ ] **Step 1: Write the failing tests**
  - `test_research_body`: `request_body(Agent(backend="openrouter", model="m", effort="high"), Research, "hi")` has these fields:
    - `model == "m"`
    - `messages == [{"role": "user", "content": "hi"}]`
    - `response_format["type"] == "json_schema"`, with `response_format["json_schema"]["strict"] is True` and `"findings" in response_format["json_schema"]["schema"]["required"]`
    - `provider == {"require_parameters": True, "data_collection": "deny"}`
    - `reasoning == {"effort": "high"}`
    - `plugins == [{"id": "web", "max_results": 5}]`
  - `test_plain_body_has_no_plugins_or_reasoning`: for `Plan` and an agent without effort, neither `"plugins"` nor `"reasoning"` is in the body.
  - `test_research_accepts_cited_findings`: a response with content `{"findings":[{"claim":"c","excerpt":"e","url":"https://abs.gov.au/census","published":null}],"limitations":"l"}` and an annotation `{"type":"url_citation","url_citation":{"url":"https://abs.gov.au/census","title":"t"}}`. Check:
    - it returns the answer
    - `meta["tools"] == [{"tool": "web", "query": "https://abs.gov.au/census"}]`
    - `meta["model"]` equals the response's `model`
    - with `usage: {"prompt_tokens": 3, "completion_tokens": 4, "total_tokens": 7, "cost": 0.001, "completion_tokens_details": {"reasoning_tokens": 2}}`, `meta["usage"] == {"prompt_tokens": 3, "completion_tokens": 4, "total_tokens": 7, "reasoning_tokens": 2, "total_cost_usd": 0.001}`
  - `test_research_rejects_uncited_finding`: the same finding with an annotation for a different URL raises `ValueError("Finding not among OpenRouter search results")`. With no annotations at all it raises the same error.
  - `test_research_without_findings_needs_no_citations`: `{"findings": [], "limitations": "none"}` without annotations is accepted.
  - `test_citation_matching_normalizes_urls`:
    - `normalize("https://ABS.gov.au/census/?a=1#x") == normalize("https://abs.gov.au/census")`
    - `normalize("https://abs.gov.au/other") != normalize("https://abs.gov.au/census")`
  - `test_fenced_json_is_parsed`: content `` "```json\n{\"reason\":\"r\",\"tasks\":[]}\n```" `` with `web=False` returns `{"reason": "r", "tasks": []}`.
  - `test_truncated_or_empty_output_rejected`: `finish_reason: "length"`, and separately content `""`, each raise `ValueError`.
  - `test_malformed_response_is_value_error`: `{}`, `{"error": {"code": 500, "message": "x"}}` and `{"choices": []}` each raise `ValueError("Malformed openrouter response")`.

- [ ] **Step 2: Run them and check that they fail**

Run: `uv run --frozen python -m unittest tests.test_openrouter.Payload -v`
Expected: FAIL or ERROR with `ImportError` on `request_body`.

- [ ] **Step 3: Implement it**
  - `normalize`: lowercase the scheme and host, and keep the path with a trailing `/` stripped. Drop the query and fragment.
  - `parse_response`: wrap `KeyError`, `IndexError`, `TypeError` and `json.JSONDecodeError` into `ValueError("Malformed openrouter response")`. Strip a leading ```` ```json ```` or ```` ``` ```` fence and the trailing ```` ``` ```` before `json.loads`. Record citations through `tool_event("web", url)` only when `web` is true.

- [ ] **Step 4: Run them and check that they pass**

Run: `uv run --frozen python -m unittest tests.test_openrouter -v`
Expected: OK.

- [ ] **Step 5: Commit**

```bash
git add forecastium/openrouter.py tests/test_openrouter.py
git commit -m "Build OpenRouter requests and validate cited research"
```

---

### Task 4: HTTP call, error mapping and dispatch

**Files:**
- Modify: `forecastium/openrouter.py`, `forecastium/agents.py` (`LocalAgents.invoke`), `pyproject.toml` and `uv.lock` (declare `httpx>=0.27,<1`)
- Test: `tests/test_openrouter.py` (class `Calls`, `unittest.IsolatedAsyncioTestCase`)

**Interfaces:**
- Consumes: `api_key`, `request_body` and `parse_response` (Tasks 2 and 3).
- Produces:
  - `async invoke(agent: Agent, message: str, schema: type[BaseModel], metadata: dict, *, transport: httpx.AsyncBaseTransport | None = None, environ=os.environ, env_path=Path(".env")) -> dict`
  - `LocalAgents.__init__(self, openrouter_transport=None)`, which stores the transport and passes it to `openrouter.invoke`. When `agent.backend == "openrouter"`, `LocalAgents.invoke` returns `await openrouter.invoke(agent, message, schema, metadata, transport=self.openrouter_transport)` before any CLI lookup.

- [ ] **Step 1: Write the failing tests.** Use an `httpx.MockTransport` handler that records the request.
  - `test_request_headers_and_metadata`: the handler asserts:
    - `request.url == "https://openrouter.ai/api/v1/chat/completions"`
    - `request.headers["Authorization"] == "Bearer sk-secret"`
    - `request.headers["X-OpenRouter-Title"] == "Forecastium"`

    The handler returns a valid `Plan` response. Call `LocalAgents(openrouter_transport=t).invoke("plan", Agent(backend="openrouter", model="m"), "assignment", Plan, meta)` with `environ={"OPENROUTER_API_KEY": "sk-secret"}`, patched through `unittest.mock.patch.dict(os.environ, ...)`. Check that it returns the answer, `meta["version"] == "openrouter-api"`, `meta["launched"] is True`, and `"sk-secret" not in json.dumps(meta)`.
  - `test_status_errors_are_mapped`: statuses `401`, `402`, `429` and `500`, each with the body `{"error":{"code":N,"message":"sk-secret leaked"}}`, raise `ValueError` with exactly:
    - `OpenRouter authentication required`
    - `OpenRouter credits exhausted`
    - `OpenRouter rate limit`
    - `OpenRouter request failed (500)`

    In each case `"sk-secret" not in str(err) + json.dumps(meta)`.
  - `test_network_error_is_mapped`: the handler raises `httpx.ConnectError("boom")`, and the call raises `ValueError("OpenRouter network failure")`.
  - `test_missing_key_sends_nothing`: call `openrouter.invoke(...)` directly with `environ={}` and an `env_path` that doesn't exist. It raises `ValueError("OPENROUTER_API_KEY not set")` and the handler is never called. Never let a test read the repository's real `.env`.
  - `test_openrouter_needs_no_cli`: patch `PATH` to an empty temporary directory, as `LocalControl` does in `tests/test_agents.py`. An `openrouter` role still succeeds through the mock transport, so dispatch happens before any `shutil.which` lookup.

- [ ] **Step 2: Run them and check that they fail**

Run: `uv run --frozen python -m unittest tests.test_openrouter.Calls -v`
Expected: FAIL or ERROR, because `invoke` and the `openrouter_transport` parameter don't exist yet.

- [ ] **Step 3: Implement `invoke`, the dispatch and the dependency**
  - `invoke` uses `httpx.AsyncClient(transport=transport)` with no client-level timeout. The executor's `asyncio.timeout` bounds the call.
  - Map `httpx.HTTPError` (other than an HTTP status error) to the network failure message.
  - Never include the response text in exceptions.
  - Set `metadata.update(version="openrouter-api", exit_code=None, launched=True)` before the request.
  - Run `uv add --frozen "httpx>=0.27,<1"`, then `uv lock`.

- [ ] **Step 4: Run the full suite and check that it passes**

Run: `uv run --frozen python -m unittest && uvx ruff check forecastium tests && uvx ruff format --check forecastium tests`
Expected: OK, and both lint checks clean.

- [ ] **Step 5: Commit**

```bash
git add forecastium tests pyproject.toml uv.lock
git commit -m "Call OpenRouter for openrouter roles"
```

---

### Task 5: Documentation and example config

**Files:**
- Modify: `README.md` (step 3 of "Forecast a real question", the `agents.py` bullet), `examples/config.yaml` (comment block only)
- Test: the existing `test_config_sets_model_and_effort_per_role` must still pass unchanged.

- [ ] **Step 1: Update the README.** Document these points:
  - `backend: openrouter` with a required `model`, using an OpenRouter model ID such as `mistralai/mistral-small-3.2-24b-instruct`, and effort `none` through `max`
  - the key in `.env` as `OPENROUTER_API_KEY=…`, with the shell environment taking priority
  - research uses OpenRouter web search at about $0.007 per search plus model cost, and findings must cite a page OpenRouter returned
  - questions and evidence are sent to OpenRouter and its providers, but only to providers that don't store prompts
  - effort is ignored by non-reasoning models such as most Mistral models

  Also update step 2 so that OpenRouter needs no CLI login.

- [ ] **Step 2: Update `examples/config.yaml`.** Append a commented example after `critic`. Keep every active value unchanged:

```yaml
# OpenRouter example: needs OPENROUTER_API_KEY in .env.
# critic:
#   backend: openrouter
#   model: mistralai/magistral-medium-2506
#   effort: high
```

- [ ] **Step 3: Run the suite and check that it passes**

Run: `uv run --frozen python -m unittest`
Expected: OK.

- [ ] **Step 4: Commit**

```bash
git add README.md examples/config.yaml
git commit -m "Document the OpenRouter backend"
```
