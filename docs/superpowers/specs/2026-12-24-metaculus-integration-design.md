# Metaculus integration

## Intent

The user picks a question on Metaculus, runs Forecastium on it, and either sees the forecast in the terminal or publishes it to their own Metaculus account. Metaculus becomes the only source of questions. Hand-written question files, canned answers and the offline demo go away, so every run is a real forecast on a real question.

## Goals

- `forecastium run <question>` takes a Metaculus question URL or post number, fetches the question and forecasts it with the configured agents.
- By default the run shows the forecast and sends nothing to Metaculus.
- `--publish` also submits the forecast to Metaculus with the user's API key.
- The submitted value matches Metaculus's binary format: `probability_yes` between 0.001 and 0.999.
- Closed questions are refused before any agent starts, so no money is spent on them.

## Non-goals

- Question types other than binary (multiple choice, numeric, date, conditional, group).
- Reasoning comments on Metaculus. Only the probability is submitted.
- Updating or withdrawing an earlier forecast. Re-running a question still needs a fresh database.
- Retrying a failed publish. If publishing fails, the forecast stays in the journal, and the way to publish is a full re-run in a fresh database. The user chose this over a `publish` command.
- Fetching resolutions from Metaculus. `resolve` stays manual.
- Bot accounts and tournaments. The key is the user's own account.

## Anti-goals

- A human must never be able to run Forecastium on canned answers or a local question file. No CLI flag, documented path or installed module may read recorded responses.
- The API key must never appear in the journal, trace, output or error messages.
- Nothing is published unless `--publish` was given and the forecast completed with a probability.
- No agent may start on a question that is closed, not binary, or past its close time.

## Constraints

- The API is mostly undocumented. These shapes come from Metaculus's `forecasting-tools` client and a live read of post 12298:
  - Base URL `https://www.metaculus.com/api`, header `Authorization: Token <key>`.
  - `GET /api/posts/{post_id}/` works without a key. The response has the post `id`, a top-level `status` (for example `"open"`), and a nested `question` object with `id`, `type` (`"binary"`), `status`, `title`, `description`, `resolution_criteria`, `fine_print`, `scheduled_close_time`, `scheduled_resolve_time` and `aggregations`, which holds the community prediction.
  - The number in `metaculus.com/questions/<n>/…` is the post id. The question id is `post["question"]["id"]`, and the two can differ.
  - Submitting is `POST /api/questions/forecast/` with the JSON array `[{"question": <question_id>, "source": "api", "probability_yes": <p>}]`. The client clamps p to 0.001–0.999.
  - Error bodies and status codes are undocumented.
- The key is `METACALCULUS_API_KEY`, the user's own spelling, read from the environment or from `.env` in the working directory. The environment wins. `OPENROUTER_API_KEY` already loads this way.
- Question content from Metaculus is untrusted input. The shared prompt already tells agents to ignore instructions inside input data.

## Approaches considered

- **Small `httpx` client in `forecastium/metaculus.py` (chosen).** Forecastium needs only two calls, a fetch and a submit. This matches the OpenRouter module, adds no dependency and can be tested with `httpx.MockTransport`.
- **Metaculus's `forecasting-tools` library.** Rejected. It brings its own LLM stack and many dependencies for two HTTP calls.
- **Scraping the question web page.** Rejected. It's fragile, and the JSON API isn't needed.

## Decisions

**Input.**
- `run` takes one positional argument, either a post number (`12298`) or a URL on `www.metaculus.com` or `metaculus.com` whose path starts with `/questions/<n>/`.
- Anything else is refused with exit code 2 before any network call.

**Removed.**
- `--responses`, `--live`, `examples/question.json`, `examples/responses.json` and the README "Try it offline" section.
- Every run is live, so the `mode` stored by the journal is always `"live"`.
- The `Simulation` runner moves from `forecastium/execution.py` into the test suite (`tests/support.py`), and `forecastium.lab` stops exporting it.
- The question and response fixtures move to `tests/fixtures/`.
- Tests that ran the CLI as a subprocess with `--responses` call `main()` in-process instead, with the Metaculus client and the agents replaced by test doubles.
- `AgentExecutor.runner` keeps accepting any object with `mode` and `invoke`.

**Fetching and converting.** `metaculus.py` fetches the post and builds a Forecastium `Question`:
- `id`: `metaculus-<post_id>`.
- `question`: the question `title`.
- `yes`: `resolution_criteria`.
- `no`: `"Resolves No if the Yes criteria above are not met."`, followed by `fine_print` when it's non-empty.
- `background`: `description`, or none if it's empty. This is a new optional field on `Question`, so prompts include it.
- `source`: the post URL, `https://www.metaculus.com/questions/<post_id>/`.
- `deadline`: `scheduled_close_time`.
- `resolve_at`: `scheduled_resolve_time`. If it's null or earlier than the close time, use the close time instead. It's only checked for consistency and shown to the agents. *(Builder call.)*
- `aggregations` is never copied, so agents don't see the community prediction.
- The question id (`post["question"]["id"]`) travels with the run as a separate value for publishing. It isn't part of `Question`.

**Pre-run checks.** A refused question exits with code 2, and no agent is started. Refuse it when:
- the post doesn't exist (404), or its `question` is missing because it's a group or conditional post
- `title` or `resolution_criteria` is empty, so there's nothing to forecast against
- `type` isn't `"binary"`
- the post `status` or the question `status` isn't exactly `"open"`. Upcoming, closed and resolved questions are all refused, because an upcoming question can't take forecasts yet. *(Builder call.)*
- `scheduled_close_time` has already passed
- `--publish` is set but `METACALCULUS_API_KEY` is missing, which is checked before the run so the cost isn't wasted on a forecast that can't be published

The key is sent with the fetch when it's present, and the fetch is anonymous otherwise. A rejected key on the fetch isn't retried anonymously, because the same key would fail at publish time anyway. *(Builder call.)*

Fetch errors exit 2 with fixed messages:
- 404: "Metaculus question <n> not found"
- 401 or 403: "Metaculus authentication failed"
- network error: "Metaculus network failure"
- other status: "Metaculus request failed (<status>)"

Response bodies and the key never appear in these messages.

**Re-runs.** The journal id is `metaculus-<post_id>`, so a second run of the same question in the same database fails at `journal.start` with the existing "already attempted" error. That happens before any agent starts, and it exits 2. A run in a fresh database that publishes again replaces the earlier forecast on Metaculus, which only keeps the latest one. That's harmless. *(Builder call.)*

**Which forecast is published.**
- `--strategy paired` publishes the adaptive result. `single` or `adaptive` publishes that strategy's result.
- A result is published only when its status is completed and its probability isn't null.
- If the chosen result failed or abstained, nothing is published. Paired never falls back to single.

**Publishing.**
- Clamp the probability to [0.001, 0.999].
- POST `[{"question": question_id, "source": "api", "probability_yes": p}]`.
- Before sending, check the close time again, because a long run may outlast it. If it has passed, don't send, and report "question closed during the run".
- Journal a `publish` event through the existing `Journal.event`, so `replay` includes it and `trace` shows it as one line. `__main__` calls it after `Lab.run` returns. The event records the question id, the probability sent and the status: `published`, `skipped` with a reason, or `failed` with a fixed message.
- Error mapping:
  - 401 or 403: "Metaculus authentication failed"
  - 400: "Metaculus rejected the forecast (400)"
  - network error: "Metaculus network failure"
  - other status: "Metaculus request failed (<status>)"
- Response bodies are never stored. There are no retries.

**Output and exit codes.**
- stdout stays the JSON run summary, plus a `publication` object with the status, the strategy that was published and the value sent.
- When progress isn't `--quiet`, stderr ends with one summary line, for example `Forecast 31% (adaptive) · published to Metaculus` or `Forecast 31% (adaptive) · not published (run with --publish)`.
- Exit codes stay as they are today: 0 for a completed run, 1 for a failed strategy, 2 for invalid input. A publish that fails or is skipped because the question closed also exits 1.

**Key loading.** Generalise `openrouter.api_key` into a shared `secret(name, environ, path)` helper in a new `forecastium/env.py`. OpenRouter and Metaculus both use it. The OpenRouter error message stays the same.

**Docs.**
- The README starts from picking a Metaculus question. It documents `--publish`, `METACALCULUS_API_KEY`, binary-only support, that the agents don't see the community prediction, and that the question text is sent to the configured backends.
- The "First pilot" section is updated to use Metaculus questions.

## Left to the builder

- The exact layout of the test doubles and fixtures.
- How the post URL is parsed, as long as the cases above are covered.
- Where in `__main__.py` the fetch, the checks and the publish step live, as long as they run in the order: parse, fetch, check, run, publish.
