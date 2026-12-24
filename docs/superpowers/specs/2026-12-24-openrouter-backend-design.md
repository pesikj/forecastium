# OpenRouter backend

## Intent

Run roles on cheap open models such as Mistral through OpenRouter, to lower the cost of forecasting runs. Research calls are most of a run, so OpenRouter has to work for every role, research included.

## Goals

- `openrouter` becomes a third backend next to `codex` and `claude`, selectable per role with `model` and `effort`.
- The config format does not change. Only the backend name and model names are new:

  ```yaml
  current:
    backend: openrouter
    model: mistralai/mistral-small-3.2-24b-instruct
  forecaster:
    backend: openrouter
    model: mistralai/magistral-medium-2506
    effort: high
  ```

- The API key comes from `OPENROUTER_API_KEY`, read from `.env` in the working directory.

## Non-goals

- No search tool loop run by Forecastium. Search is OpenRouter's web plugin.
- No automatic fallback to another backend or model when OpenRouter fails.
- No retries. A failed call fails the assignment, as CLI failures do today.

## Anti-goals

- The API key must never appear in the journal, trace, error messages or output.
- Research must not be accepted without sources OpenRouter actually returned.

## Approaches considered

- **A. Non-research roles only.** Simple and keeps the evidence rules unchanged, but research calls stay on the expensive CLIs, so the savings are small.
- **B. All roles, with OpenRouter's web search for research (chosen).** This gives the largest savings. Research findings are accepted only if their URL is one of the pages OpenRouter's search cited. Each search adds a small fee, about $0.007 per request with the default Exa engine.
- **C. Forecastium runs searches and offers them as tools.** This gives the most control, but it needs a separate search service, and cheap models handle tool calls poorly. Dropped.

The user picked B.

## Design

**Config (`models.py`).**
- `Backend` gains `openrouter`.
- OpenRouter accepts effort `none`, `minimal`, `low`, `medium`, `high`, `xhigh` and `max`.
- `model` is required for `openrouter`, because OpenRouter has no sensible default.
- Model names keep the existing check: they must not start with `-` and must be printable.

**API key.**
- If `OPENROUTER_API_KEY` is set in the environment, it wins. Otherwise Forecastium reads it from `.env` in the current working directory.
- `.env` gets a minimal `KEY=VALUE` parser that ignores comments and blank lines and strips quotes. There is no new dependency.
- A missing key stops the assignment before any request, with the error "OPENROUTER_API_KEY not set".
- `.gitignore` already excludes `.env*`.

**Request (new `forecastium/openrouter.py`, async `httpx`, already installed).**
- `POST https://openrouter.ai/api/v1/chat/completions` with `Authorization: Bearer <key>` and `X-OpenRouter-Title: Forecastium`.
- The body contains:
  - `model`
  - `messages: [{role: user, content: <rendered prompt>}]`
  - `response_format: {type: json_schema, json_schema: {name, strict: true, schema}}`, using the same simplified schema the CLIs get
  - `provider: {require_parameters: true, data_collection: "deny"}`
  - `reasoning: {effort}`, only when effort is set
  - for research only, `plugins: [{id: web, max_results: 5}]`
- `require_parameters` sends the call only to providers that honor the JSON schema and reasoning settings. `data_collection: "deny"` excludes providers that store or train on prompts. Both are builder calls the user can revisit. If `deny` leaves too few cheap providers, relax it.

**Response.**
- The answer is parsed from `choices[0].message.content` as JSON.
- `finish_reason: "length"` or empty content is an error.
- `url_citation` annotations become recorded tool events, `{tool: "web", query: <url>}`, through the existing `tool_event` URL scrubbing.
- **Evidence rule for research:** every finding's URL must match a cited URL after normalization (scheme, host and path, ignoring the trailing slash and fragment). Otherwise the assignment fails with "Finding not among OpenRouter search results". This is stricter than the CLI rule, which only requires some web activity.
- `usage` is recorded as `prompt_tokens`, `completion_tokens`, `total_tokens` and `reasoning_tokens`, with `cost` stored as `total_cost_usd`.
- Metadata gets the served `model` from the response and `version: "openrouter-api"`.

**Errors.**
- 401 gives "OpenRouter authentication required".
- 402 gives "OpenRouter credits exhausted".
- 429 gives "OpenRouter rate limit".
- Network errors give "OpenRouter network failure".
- Any other status gives "OpenRouter request failed (<status>)".
- Response bodies are never stored, following how the CLI path avoids raw diagnostics.
- The existing per-assignment timeout cancels the request.

**Dispatch.** `LocalAgents.invoke` sends `openrouter` to the new module. Codex and Claude are unchanged.

**Docs and config.**
- The README documents the backend, the `.env` key, the extra search fee, and that questions and evidence go to OpenRouter and its providers.
- `examples/config.yaml` gets a commented OpenRouter example.
- `configs/metaculus.yaml` is not changed, so the pilot cohort stays consistent.

**Tests.**
- Use `httpx.MockTransport`, with no network.
- Check the request body for research and non-research roles, with and without effort.
- Check citation-based acceptance and rejection, error mapping, and that the key is not stored.
- Check `.env` loading, environment priority, and config validation for the new backend.

## Left to the builder

- How exactly the `httpx` client and transport are injected for tests.
- Whether the researcher prompt needs a sentence for models without their own search tools. Any prompt edit changes the run fingerprint.
