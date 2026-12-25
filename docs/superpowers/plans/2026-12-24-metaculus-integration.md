# Metaculus Integration Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** `forecastium run <Metaculus URL or post number>` fetches a binary question from Metaculus and forecasts it. With `--publish` it also submits the forecast. Question files, canned answers and the offline demo are removed from the product.

**Architecture:**
- A new `forecastium/metaculus.py` parses the question reference, fetches the post and converts it to a `Question` after the pre-run checks. It also submits forecasts. It uses async `httpx`, as `forecastium/openrouter.py` does.
- A new `forecastium/env.py` holds the `.env` key loading that OpenRouter and Metaculus share.
- `forecastium/__main__.py` runs these steps in order: parse, config, key, fetch, check, run, publish. The publish outcome is journaled as a `publish` event that `Trace` renders.
- The `Simulation` runner and the fixtures move into `tests/`. The CLI tests call `main(argv)` in-process and patch two seams.

**Tech Stack:** Python 3.11+, Pydantic 2, httpx 0.29, unittest, `httpx.MockTransport`.

**Spec:** `docs/superpowers/specs/2026-12-24-metaculus-integration-design.md`

## Global Constraints

- **Branch:** `feature/metaculus` (already checked out, from `main`). The first commit adds the spec and this plan.
- **API:** base URL `https://www.metaculus.com/api`, header `Authorization: Token <key>`.
- **Fetch:** `GET /api/posts/{post_id}/`. Submit: `POST /api/questions/forecast/` with the body `[{"question": <question_id>, "source": "api", "probability_yes": <p>}]`.
- **Key:** `METACALCULUS_API_KEY`, the user's spelling. Read it from the environment first, then from `.env` in the working directory. An empty value counts as missing.
- **Clamp:** clamp `probability_yes` to `[0.001, 0.999]`.
- **Journal id:** `metaculus-<post_id>`. Question `source` is `https://www.metaculus.com/questions/<post_id>/`.
- **`no` text:** `"Resolves No if the Yes criteria above are not met."`, plus `" " + fine_print` when `fine_print` is non-empty.
- **Never copied:** `aggregations`, the community prediction.
- **Secrecy:** the key never appears in the journal, output or exceptions. Response bodies are never stored or echoed. There are no retries.
- **Exit codes:** 2 for invalid input or a pre-run refusal (no agent started). 1 for a failed strategy, a failed publish, or a publish skipped because the question closed. 0 otherwise, including abstention.
- **Strategy results:** status values are `"ok"`, `"abstained"` and `"failed"`. "Completed" in the spec means `"ok"`. The probability is at `result["forecast"]["probability"]`.
- **Lint:** line length 100. `uvx ruff check forecastium tests` and `uvx ruff format --check forecastium tests` must be clean. Tests run with `uv run --frozen python -m unittest` and never touch the network.
- **Fixed messages**, exact text:

  | Case | Message |
  |---|---|
  | bad reference | `Expected a Metaculus question URL or number` |
  | not found | `Metaculus question <n> not found` |
  | auth | `Metaculus authentication failed` |
  | network | `Metaculus network failure` |
  | other fetch or submit status | `Metaculus request failed (<status>)` |
  | submit 400 | `Metaculus rejected the forecast (400)` |
  | no single question | `Metaculus post <n> is not a single question` |
  | wrong type | `Only binary questions are supported (got <type>)` |
  | not open | `Metaculus question <n> is not open (<status>)` |
  | closed | `Metaculus question <n> has closed` |
  | empty text | `Metaculus question <n> has no title or resolution criteria` |
  | publish without key | `METACALCULUS_API_KEY not set` |
  | closed during the run | `question closed during the run` |

## Review Focus

1. **URL variants a person pastes:**
   - accepted: a trailing slug, no trailing slash, a query string or fragment, `http://`, and no `www.`
   - rejected: any other host, or a path that isn't `/questions/<n>`

   Tested in Task 2, `test_post_id_variants`.
2. **The question closes while agents run.** Nothing is POSTed, the publish event is `skipped` with the reason `question closed during the run`, and the run exits 1. Tested in Task 5, `test_closed_during_run_skips_publish`.
3. **The forecast is exactly 0 or 1.** The values sent are 0.001 and 0.999. Tested in Task 3, `test_clamp`, and Task 5, `test_publishes_adaptive_clamped`.
4. **`--publish` without a key.** It exits 2 before the fetch, and no runner is created. Tested in Task 4, `test_publish_without_key_spends_nothing`.
5. **A rejected key on the fetch (401).** It exits 2 with `Metaculus authentication failed`, and the key isn't in stdout, stderr or the database. Tested in Task 4, `test_rejected_key_on_fetch`.

---

### Task 1: Shared key loading

**Files:**
- Create: `forecastium/env.py`
- Modify: `forecastium/openrouter.py` (`read_env_file` and `api_key` delegate to `env`)
- Test: `tests/test_env.py`, and the existing `tests/test_openrouter.py` `KeyLoading` tests, unchanged

**Interfaces:**
- Produces: `env.lookup(name: str, environ: Mapping[str, str] = os.environ, path: Path = Path(".env")) -> str | None`, which returns `None` when the value is missing or empty, and `env.secret(name, environ=os.environ, path=Path(".env")) -> str`, which raises `ValueError(f"{name} not set")`. `openrouter.api_key(environ, path)` keeps its signature and returns `env.secret("OPENROUTER_API_KEY", environ, path)`.

- [ ] **Step 1: Commit the docs.** Run `git add docs/superpowers && git commit -m "Add Metaculus integration design and plan"`.
- [ ] **Step 2: Write the failing tests** in `tests/test_env.py`:
  - `test_lookup_prefers_environment`: with a temporary `.env` containing `METACALCULUS_API_KEY=file`, `lookup("METACALCULUS_API_KEY", {"METACALCULUS_API_KEY": "env"}, path) == "env"` and `lookup(..., {}, path) == "file"`.
  - `test_lookup_missing_is_none`: `lookup("X", {}, missing_path) is None`, and so is `lookup("X", {"X": ""}, missing_path)`.
  - `test_secret_names_the_variable`: `secret("METACALCULUS_API_KEY", {}, missing_path)` raises `ValueError` with the message `METACALCULUS_API_KEY not set`.
- [ ] **Step 3: Run them and check that they fail.** Run `uv run --frozen python -m unittest tests.test_env -v`. Expected: `ModuleNotFoundError: forecastium.env`.
- [ ] **Step 4: Implement it.** Move the `.env` parser from `openrouter.py` into `env.py` unchanged, and make `openrouter.api_key` delegate to it.
- [ ] **Step 5: Run the full suite and check that it passes.** Run `uv run --frozen python -m unittest`. Expected: OK. The `KeyLoading` tests still pass.
- [ ] **Step 6: Commit.** Message: `Share .env key loading between backends`.

---

### Task 2: Question reference parsing and conversion

**Files:**
- Create: `forecastium/metaculus.py`
- Modify: `forecastium/models.py` (`Question` gains `background: Text | None = None`)
- Create: `tests/fixtures/metaculus_post.json`
- Test: `tests/test_metaculus.py` (class `Convert`)

**Interfaces:**
- Produces:
  - `post_id(ref: str) -> int`
  - `@dataclass(frozen=True) class Target: post_id: int; question_id: int; question: Question`
  - `to_target(post: dict, at: datetime) -> Target`, which raises `ValueError` with the fixed messages and uses `at` as the current time
- The fixture is a trimmed Metaculus post with the real response shape:
  - post `id` 1001, `status` `"open"`
  - `question.id` 2002, `type` `"binary"`, `status` `"open"`
  - `title`: the transit question, "Will the fictional Metro Authority report over one million trips for March 2030?"
  - `resolution_criteria`: the old `yes` text
  - `fine_print`: the old `no` text
  - `description`: one sentence
  - `scheduled_close_time` `"2030-03-01T00:00:00Z"`, `scheduled_resolve_time` `"2030-05-01T00:00:00Z"`
  - `aggregations: {"recency_weighted": {"latest": {"centers": [0.42]}}}`

- [ ] **Step 1: Write the failing tests:**
  - `test_post_id_variants`:
    - `12298`, `" 12298 "`, `https://www.metaculus.com/questions/12298/australia-no-religion-majority-2026-census/`, `https://metaculus.com/questions/12298`, `http://www.metaculus.com/questions/12298/?sub=1#c` all return `12298`.
    - `https://example.com/questions/12298/`, `https://www.metaculus.com/tournament/x/`, `abc`, `-5` and `0` raise `ValueError("Expected a Metaculus question URL or number")`.
  - `test_converts_binary_post`: for `to_target(post, datetime(2026, 12, 25, tzinfo=UTC))`:
    - `post_id == 1001` and `question_id == 2002`
    - `question.id == "metaculus-1001"` and `question.source == "https://www.metaculus.com/questions/1001/"`
    - `question.yes` equals the fixture's `resolution_criteria`
    - `question.no == "Resolves No if the Yes criteria above are not met. " + fine_print`
    - `question.background` equals the description
    - `question.deadline == datetime(2030, 3, 1, tzinfo=UTC)`
    - `"0.42" not in question.model_dump_json()`
  - `test_no_text_without_fine_print`: with `fine_print = ""`, `question.no == "Resolves No if the Yes criteria above are not met."`. With `description = ""`, `background is None`.
  - `test_resolve_time_falls_back_to_close`: a null `scheduled_resolve_time`, or one earlier than the close time, gives `resolve_at == deadline`.
  - `test_refusals`: each case raises `ValueError` with its exact message:
    - `question` missing gives `Metaculus post 1001 is not a single question`
    - `type` `"numeric"` gives `Only binary questions are supported (got numeric)`
    - post `status` `"upcoming"` gives `Metaculus question 1001 is not open (upcoming)`
    - question `status` `"closed"` gives `... is not open (closed)`
    - `at` after the close time gives `Metaculus question 1001 has closed`
    - `resolution_criteria` `""` gives `Metaculus question 1001 has no title or resolution criteria`
- [ ] **Step 2: Run them and check that they fail.** Run `uv run --frozen python -m unittest tests.test_metaculus -v`. Expected: `ModuleNotFoundError`.
- [ ] **Step 3: Implement it.**
  - `post_id` accepts a bare positive integer, or a URL whose scheme is `http` or `https`, whose host is `www.metaculus.com` or `metaculus.com`, and whose path matches `^/questions/(\d+)(/|$)`.
  - `to_target` runs the checks in the order of the test list, and only then builds the `Question`. Catch the `ValidationError` from building `Question` and re-raise it as `ValueError`, keeping its message.
- [ ] **Step 4: Run the full suite and check that it passes.** Run `uv run --frozen python -m unittest`. Expected: OK.
- [ ] **Step 5: Commit.** Message: `Convert Metaculus posts into questions`.

---

### Task 3: Metaculus HTTP client

**Files:**
- Modify: `forecastium/metaculus.py`
- Test: `tests/test_metaculus.py` (class `Client`, `IsolatedAsyncioTestCase`)

**Interfaces:**
- Consumes: `post_id` and the fixture from Task 2.
- Produces:
  - `async fetch(post_id: int, key: str | None, *, transport: httpx.AsyncBaseTransport | None = None) -> dict`
  - `clamp(p: float) -> float`
  - `async submit(question_id: int, probability: float, key: str, *, transport=None) -> float`, which returns the value sent

- [ ] **Step 1: Write the failing tests.** Use a `MockTransport` handler that records requests.
  - `test_fetch_sends_key_only_when_present`:
    - `fetch(1001, "k1")` requests `GET https://www.metaculus.com/api/posts/1001/` with `Authorization: Token k1` and returns the fixture dict.
    - `fetch(1001, None)` sends no `Authorization` header.
  - `test_fetch_errors`, with each status's body containing `"k1 leaked"`:
    - 404 gives `Metaculus question 1001 not found`
    - 401 and 403 give `Metaculus authentication failed`
    - 500 gives `Metaculus request failed (500)`
    - `httpx.ConnectError` gives `Metaculus network failure`
    - a 200 response with a non-JSON body, or a JSON list, gives `Metaculus request failed (200)`

    In every case `"k1"` isn't in the message.
  - `test_clamp`: `clamp(0.0) == 0.001`, `clamp(1.0) == 0.999` and `clamp(0.31) == 0.31`.
  - `test_submit_body`: `submit(2002, 1.0, "k1")` POSTs to `https://www.metaculus.com/api/questions/forecast/` with the JSON body `[{"question": 2002, "source": "api", "probability_yes": 0.999}]` and `Authorization: Token k1`, and returns `0.999`. Statuses 200 and 201 both succeed.
  - `test_submit_errors`:
    - 400 gives `Metaculus rejected the forecast (400)`
    - 401 and 403 give `Metaculus authentication failed`
    - 502 gives `Metaculus request failed (502)`
    - a network error gives `Metaculus network failure`

    No body text appears in any message.
- [ ] **Step 2: Run them and check that they fail.** Run `uv run --frozen python -m unittest tests.test_metaculus.Client -v`. Expected: `AttributeError` or `ImportError`.
- [ ] **Step 3: Implement it.** Use `httpx.AsyncClient(transport=transport, timeout=30)` and `Accept: application/json`. Map `httpx.HTTPError` to the network message.
- [ ] **Step 4: Run the full suite and check that it passes.** Run `uv run --frozen python -m unittest`. Expected: OK.
- [ ] **Step 5: Commit.** Message: `Fetch posts from and submit forecasts to Metaculus`.

---

### Task 4: `run` takes Metaculus questions; offline mode removed

**Files:**
- Modify:
  - `forecastium/__main__.py`
  - `forecastium/execution.py` (delete `Simulation`; `AgentExecutor.runner` is typed as a `Runner` Protocol with `mode: str` and `async invoke(task, agent, message, schema, metadata) -> dict`)
  - `forecastium/lab.py` (stop importing and exporting `Simulation`)
- Create:
  - `tests/support.py`, holding `Simulation` (moved verbatim), `post() -> dict` (a fresh copy of the fixture), `responses() -> dict` and `question() -> Question` (`to_target(post(), now()).question`)
  - `tests/fixtures/responses.json`, moved from `examples/responses.json` with `git mv`
- Delete: `examples/question.json`.
- Modify tests:
  - `tests/test_lab.py`, `tests/test_graph.py` and `tests/test_agents.py` import from `tests.support` instead of `forecastium.lab`.
  - Change `transit-demo` to `metaculus-1001` throughout.

**Interfaces:**
- Consumes: `post_id`, `to_target`, `fetch` and `Target` (Tasks 2 and 3), and `env.lookup` and `env.secret` (Task 1).
- Produces:
  - `main(argv: list[str] | None = None) -> int`
  - two module-level test seams in `__main__`: `METACULUS_TRANSPORT = None`, which is passed to every `fetch` and `submit` call, and `def make_runner(): return LocalAgents()`
  - a parser in which `run` takes a positional `question: str`, plus `--config`, `--strategy`, `--quiet` and `--publish` (`store_true`). There's no `--responses` and no `--live`.
- `run` performs these steps in order, raising `ValueError` for exit 2:
  1. `post_id(args.question)`
  2. load the config
  3. `key = env.secret(KEY)` if `--publish`, else `env.lookup(KEY)`
  4. `fetch`
  5. `to_target(post, now())`
  6. `Lab(journal, make_runner(), target.question, config, strategy).run()`

  Publishing comes in Task 5. In this task, `run` returns the Lab output.

- [ ] **Step 1: Write the failing tests.**
  - Rewrite `LabTest` helpers so they call `main([...])` in-process:
    - Capture stdout and stderr with `contextlib.redirect_stdout` and `redirect_stderr`.
    - Patch `forecastium.__main__.make_runner` to return `Simulation(self.responses)`.
    - Patch `forecastium.__main__.METACULUS_TRANSPORT` with a `MockTransport` that serves `self.post` for `GET /api/posts/1001/` and records every request.
    - Patch `os.environ` with `METACALCULUS_API_KEY` removed, and `chdir` to the temporary directory, so the repository `.env` is never read.
  - Existing tests that mutated `self.question["deadline"]` now mutate `self.post["question"]["scheduled_close_time"]`. A naive timestamp still exits 2.
  - New tests:
    - `test_rejects_non_metaculus_input`: `main(["--db", db, "run", "question.json"])` returns 2 with `Expected a Metaculus question URL or number` on stderr, and no request is made.
    - `test_offline_flags_are_gone`: `main([... "run", "1001", "--responses", "x"])` and `[... "--live"]` each exit 2 through argparse's `SystemExit(2)`. Check the `SystemExit` code.
    - `test_refused_question_starts_no_agent`: with question `type` `"numeric"`, it returns 2 with `Only binary questions are supported (got numeric)`, and `make_runner` is never called. Patch it with a `Mock` and assert `not called`.
    - `test_publish_without_key_spends_nothing`: `run 1001 --publish` with no key returns 2 with `METACALCULUS_API_KEY not set`. There are zero transport requests, and `make_runner` isn't called.
    - `test_rejected_key_on_fetch`: with `METACALCULUS_API_KEY=sk-secret` in the environment and the transport returning 401, it returns 2 with `Metaculus authentication failed`. `sk-secret` isn't in stdout, stderr or the database bytes.
    - `test_rerun_same_question_refused`: a second `run 1001` against the same database returns 2 with `metaculus-1001 already attempted`.
- [ ] **Step 2: Run them and check that they fail.** Run `uv run --frozen python -m unittest tests.test_lab -v`. Expected: failures or errors, since `main` takes no `argv` and `run` expects a path.
- [ ] **Step 3: Implement it.** Wire `run` as described in Interfaces. Grep the package for `responses`, `Simulation` and `question.json`. Only `tests/` may still match.
- [ ] **Step 4: Run the full suite and check that it passes.** Run `uv run --frozen python -m unittest && grep -rn "Simulation\|--responses\|question.json" forecastium`. Expected: tests OK, and the grep prints nothing.
- [ ] **Step 5: Commit.** Message: `Read questions only from Metaculus; drop offline mode`.

---

### Task 5: Publishing and the result line

**Files:**
- Modify:
  - `forecastium/__main__.py`, with the publish step after `Lab.run`
  - `forecastium/trace.py`, so `Trace.event` renders `publish` events
- Test: `tests/test_lab.py` (class `Publish`, using the Task 4 helpers)

**Interfaces:**
- Consumes: `submit`, `clamp`, `Target` and `METACULUS_TRANSPORT`.
- Produces: the `publication` dict, which is also journaled as `journal.event(qid, "publish", **publication)` after every run. It has these keys:
  - `status`: `"published"`, `"not_requested"`, `"skipped"` or `"failed"`
  - `strategy`: `"adaptive"` for paired and adaptive runs, `"single"` for single runs
  - `probability`: the forecast's probability or `None`
  - `sent`: the clamped value, or `None`
  - `question_id`
  - `reason`: `None`, or a fixed string
- The decision order:
  1. If the chosen result isn't `"ok"`, or its probability is `None`, the status is `skipped` and the reason is `"<strategy> forecast <status>"`, for example `adaptive forecast abstained`.
  2. If `--publish` isn't set, the status is `not_requested`.
  3. If `now() >= deadline`, the status is `skipped` with the reason `question closed during the run`.
  4. Otherwise call `submit`. Success is `published`, and a `ValueError` is `failed` with its message as the reason.

  The run output gains `"publication": publication`.
- Exit 1 when the status is `failed`, or `skipped` with the reason `question closed during the run`, as well as for the existing failed-strategy rule.
- `Trace` writes one line for a `publish` event. Here `P` is `probability(value)` or `—` and `S` is the strategy:
  - `published`: `Forecast P (S) · published to Metaculus`
  - `not_requested`: `Forecast P (S) · not published (run with --publish)`
  - `skipped`: `Forecast P (S) · not published: <reason>`
  - `failed`: `Forecast P (S) · publish failed: <reason>`

- [ ] **Step 1: Write the failing tests:**
  - `test_default_run_prints_forecast_and_sends_nothing`: a paired run returns 0 and only the GET request is made. stderr ends with `Forecast 45% (adaptive) · not published (run with --publish)\n`. stdout JSON `publication` is `{"status": "not_requested", "strategy": "adaptive", "probability": 0.45, "sent": None, ...}`. The existing `test_progress_matches_stored_trace_and_preserves_json` still passes, including this line.
  - `test_publishes_adaptive_clamped`: set the adaptive response probability to `1.0` and add the key to the environment. `run 1001 --publish` returns 0. The POST body is `[{"question": 2002, "source": "api", "probability_yes": 0.999}]`, `publication.status == "published"`, and the replayed events contain one `publish` event with `sent == 0.999`.
  - `test_single_strategy_publishes_single`: with `--strategy single --publish`, the POSTed probability is the `single` response's `0.65`.
  - `test_abstained_publishes_nothing`: when evidence is unavailable, so adaptive abstains, `--publish` makes no POST, the status is `skipped` with the reason `adaptive forecast abstained`, and the run exits 0.
  - `test_paired_never_falls_back_to_single`: when the adaptive branch fails and single succeeds, there's no POST, the status is `skipped`, and the run exits 1 because of the failed strategy.
  - `test_closed_during_run_skips_publish`: patch `forecastium.__main__.now` so that it returns a time after the close time on the publish check only. There's no POST, the reason is `question closed during the run`, and the run exits 1.
  - `test_publish_failure_keeps_forecast`: the POST returns 400. The run exits 1, the status is `failed` with the reason `Metaculus rejected the forecast (400)`, `replay` still shows both results, and stderr has `· publish failed: Metaculus rejected the forecast (400)`.
- [ ] **Step 2: Run them and check that they fail.** Run `uv run --frozen python -m unittest tests.test_lab.Publish -v`. Expected: `KeyError: 'publication'` or assertion failures.
- [ ] **Step 3: Implement it** as described in Interfaces. Import `now` into `__main__` so the test can patch it.
- [ ] **Step 4: Run the full suite and lint, and check that they pass.** Run `uv run --frozen python -m unittest && uvx ruff check forecastium tests && uvx ruff format --check forecastium tests`. Expected: OK and clean.
- [ ] **Step 5: Commit.** Message: `Publish forecasts to Metaculus with --publish`.

---

### Task 6: Documentation

**Files:**
- Modify: `README.md`, `examples/config.yaml` (comments only, if they mention the demo)

- [ ] **Step 1: Rewrite the README.**
  - Remove "Try it offline" and every `--responses`, `--live` and `examples/question.json` reference.
  - "Forecast a real question" starts from a Metaculus URL. It shows `forecastium run <url>` and `forecastium run <url> --publish`.
  - It documents:
    - `METACALCULUS_API_KEY` in `.env`, needed only for `--publish`
    - binary-only support
    - the pre-run refusals
    - which strategy's forecast is published, and the 0.1%–99.9% clamp
    - that agents don't see the community prediction
    - that the question text goes to the configured backends
    - that a failed publish means a re-run in a fresh database
  - The `replay` and `trace` examples use `metaculus-<post id>` ids, and "First pilot" uses Metaculus questions.
  - Development notes that the tests use recorded responses internally and can't be run on real questions.
- [ ] **Step 2: Check that no stale references remain.** Run `grep -n "responses.json\|question.json\|--live\|--responses\|transit-demo" README.md examples/*`. Expected: no output.
- [ ] **Step 3: Run the suite and check that it passes.** Run `uv run --frozen python -m unittest`. Expected: OK.
- [ ] **Step 4: Commit.** Message: `Document the Metaculus workflow`.
