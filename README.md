# Forecastium

Forecastium runs a small experiment on binary questions. Does a targeted second round of research improve the forecast enough to justify the extra work?

LangGraph orchestrates local Codex CLI and Claude Code processes. Forecastium validates structured responses, records the evidence in SQLite and scores forecasts when you enter outcomes. The CLIs handle model access and web research. LangSmith tracing is disabled for these runs.

## Forecast a Metaculus question

Forecastium reads its questions from [Metaculus](https://www.metaculus.com) and nowhere else. Pick a question, give Forecastium its URL or number, and it fetches the title, resolution criteria, description and close time. Only binary (yes/no) questions are supported.

1. From the repository root, use Python 3.11+ and `uv`, then run `uv sync --frozen`.
2. Check that the selected local CLIs are available and signed in. Run `codex login status` and `claude auth status` in your terminal. Live operation requires CLI versions supporting the options in [agents.py](forecastium/agents.py). OpenRouter roles need no CLI or login. Put `OPENROUTER_API_KEY=…` in a `.env` file in the folder you run Forecastium from. A key set in your shell takes priority. `.env` files are ignored by git.
3. Review [examples/config.yaml](examples/config.yaml). The configuration is YAML. Each role takes a mapping with a `backend` (`codex`, `claude` or `openrouter`), a `model` and an optional `effort`. The model is optional for Codex and Claude, which then use their CLI defaults. A bare `codex` or `claude`, such as `verify: codex`, is shorthand for that CLI with its default model and effort. Claude Code accepts effort `low`, `medium`, `high`, `xhigh` or `max`, and model aliases such as `haiku`, `sonnet` or `opus` or a full model name. Codex accepts effort `minimal`, `low`, `medium`, `high` or `xhigh`. For example, `current: {backend: claude, model: haiku, effort: high}` runs Haiku at high effort and `critic: {backend: claude, model: opus, effort: low}` runs Opus at low effort. The example assigns historical research, verification, planning and forecasting to Codex. Claude Code handles current conditions and critique. [configs/metaculus.yaml](configs/metaculus.yaml) is a configuration for live Metaculus questions. `openrouter` needs an OpenRouter model ID, such as `mistralai/mistral-small-3.2-24b-instruct`, and accepts effort `none`, `minimal`, `low`, `medium`, `high`, `xhigh` or `max`. Non-reasoning models, including most Mistral models, ignore effort. Requests go only to providers that support the strict JSON format and the effort setting and that don't store prompts. OpenRouter researchers use OpenRouter's web search, about $0.007 per search plus the model cost. Each finding must cite a page that search returned. Questions and evidence are sent to OpenRouter and its providers. You can choose any backend, model and effort for every role. The journal and trace record each role's model and effort. Changing the assignment during a paired comparison would confound the experiment.
4. To publish forecasts, put `METACALCULUS_API_KEY=…` in `.env`, your Metaculus API token. It's needed only for `--publish`, and is sent with the question fetch when present. Forecasts go to the account the token belongs to.

Forecast a question and show the result without sending anything to Metaculus:

```sh
uv run --frozen python -m forecastium --db live.sqlite run https://www.metaculus.com/questions/12298/ --config configs/metaculus.yaml
```

Add `--publish` to also submit the forecast to Metaculus:

```sh
uv run --frozen python -m forecastium --db live.sqlite run 12298 --config configs/metaculus.yaml --publish
```

The last progress line says what happened, for example `Forecast 31% (adaptive) · published to Metaculus` or `Forecast 31% (adaptive) · not published (run with --publish)`. The JSON on stdout has a `publication` object with the same outcome.

- **Which forecast is published.** A paired run publishes the adaptive forecast. `--strategy single` or `--strategy adaptive` publishes that strategy's forecast. Probabilities are limited to 0.1%–99.9%, the range Metaculus accepts. Nothing is published if that forecast abstained or failed. A paired run never falls back to the single-pass forecast.
- **Refused before any agent starts, so nothing is spent:** questions that aren't binary or aren't open (upcoming, closed or resolved), questions past their close time, posts without a single question (groups and conditionals), questions without a title or resolution criteria, and `--publish` without `METACALCULUS_API_KEY`. These exit with status 2.
- **Checked again before publishing.** If the question closed while the agents worked, nothing is sent and the run exits with status 1.
- **What the agents see.** The question text, criteria, fine print and description go to the configured backends. The community prediction is never passed to them, so forecasts stay independent. Treat question text as public.
- **One attempt per database.** The journal id is `metaculus-<question number>`, and a question can be attempted once per database, including failures. If publishing fails, the forecast stays in the journal. To publish it, run the question again in a fresh database. Metaculus keeps only your latest forecast.

Inspect and resolve runs with the journal id:

```sh
uv run --frozen python -m forecastium --db live.sqlite replay metaculus-12298
uv run --frozen python -m forecastium --db live.sqlite resolve metaculus-12298 yes --source "PUBLIC_URL" --at "2027-12-31T10:00:00Z"
uv run --frozen python -m forecastium --db live.sqlite report
```

The output includes each probability, reasons, source excerpts, uncertainty and stop reason. Omit `--at` to record the current time. Future resolutions and outcomes predating the forecast are rejected. Corrections append to the history and the latest entry determines scoring. Outcomes can be `yes`, `no`, `ambiguous` or `annulled`. The last two are excluded from scoring.

## How to inspect and extend the lab

Edit the role instructions in [forecastium/prompts](forecastium/prompts). The researcher prompt covers all research assignments. The forecaster prompt covers drafts and final forecasts. Every role also receives the instructions in [shared.md](forecastium/prompts/shared.md). Prompt edits affect the fingerprint of new runs.

Use `graph` to see all possible routes as Mermaid text generated from the compiled LangGraph workflow. Use `trace` to see the path one question actually took. Both commands work offline.

```sh
uv run python -m forecastium graph > workflow.mmd
uv run python -m forecastium --db live.sqlite trace metaculus-12298
```

During a run, progress goes to stderr. Redirect stdout to save the JSON result while watching the agents work. Add `--quiet` to hide progress. The journal still records the run.

```sh
uv run python -m forecastium --db live.sqlite run 12298 > result.json
uv run python -m forecastium --db live.sqlite trace metaculus-12298
```

Times on the left are seconds since the run began. Arrows mark agent starts, check marks show completions and diamonds show routing decisions. Overlapping calls are marked as parallel. In paired runs the final difference is adaptive minus single, in percentage points. Use `replay` for full JSON including prompts and responses.

- [strategies.py](forecastium/strategies.py) builds the LangGraph workflow. Conditional edges read the current state. Each `Send` assigns a question to a researcher. History, current events, verification and follow-up have distinct nodes that share one researcher implementation. Initial reports converge at `aggregate_evidence`. Follow-up results go through `update_evidence`.
- [models.py](forecastium/models.py) defines the Pydantic `ForecastState` for one run. It holds the plan, named research reports, evidence, limitations, draft, critique, decision history and strategy results. Each `OrchestrationDecision` records the action, reason, requested tasks and applicable strategy. Parallel workers each return one named report. LangGraph combines those dictionaries before aggregation.
- [nodes.py](forecastium/nodes.py) contains the individual workflow steps. Each returns a partial state update. [evidence.py](forecastium/evidence.py) combines reports in planner order so citation IDs stay stable when workers finish out of order.
- [execution.py](forecastium/execution.py) supplies the journal and agent runner through LangGraph's runtime context. It renders prompts, applies deadlines and validates responses. Check cited excerpts against the claims when auditing a run.
- [lab.py](forecastium/lab.py) starts the experiment and saves each strategy result as the graph produces it. A paired run saves its single-pass forecast before follow-up research. A completed forecast survives an interruption during that research.
- [agents.py](forecastium/agents.py) launches each assignment in a fresh temporary directory, passes the prompt through stdin and requests restricted tool access. Only researchers get built-in web tools. Reported unexpected tool use or sourced findings without observed web activity invalidate the assignment. CLI controls depend on the installed versions and local policies. An unavailable CLI has no fallback provider. [openrouter.py](forecastium/openrouter.py) calls OpenRouter's chat completions API for `openrouter` roles. It never stores the API key or raw responses, and it doesn't retry. A failed call fails the assignment.
- [metaculus.py](forecastium/metaculus.py) fetches posts, converts them to questions, runs the pre-run checks and submits forecasts. It never stores the API token or response bodies, and it doesn't retry.
- [journal.py](forecastium/journal.py) stores configuration, code fingerprint, prompts, validated outputs, decision history, failures and available usage data. `replay` reads this history without rerunning the agents. Logs can contain question text and source excerpts. Keep the database private.

The CLI exits with 0 for a completed run including a deliberate abstention, 1 for a failed strategy or a failed publish, or 2 for invalid inputs, refused questions or storage errors. Use `replay` to inspect failures. A worker timeout closes its process group. A run interrupted externally may retain a partial trace.

## First pilot

Choose ten open binary Metaculus questions whose outcomes aren't known yet. Keep the same role configuration and a single fresh database for the cohort. Run each question once in paired mode. Record its outcome when available.

The report gives each strategy's coverage, abstentions, failures and mean Brier loss, calculated as the average of `(probability − outcome)²` with Yes = 1. The primary metric is `mean_delta`, adaptive loss minus single-pass loss on the same resolved questions. Negative favors adaptive. Inspect `paired_count` and `unmatched` alongside it. Ten questions can check the workflow but provide little evidence of a lasting accuracy advantage.

The question totals count shared work once. Strategy totals include the shared work each would need alone. Worker seconds add concurrent task durations. Elapsed seconds measure wall time. Missing usage is recorded as null. CLI-reported token and cost figures are observations only.

## Development

```sh
uv run --frozen python -m unittest
```

Tests exercise SQLite, scoring, policy decisions, deadlines, citation checks, the Metaculus and OpenRouter clients, and actual subprocess handling with deterministic CLI stand-ins. Internally they use recorded agent responses and a sample Metaculus post from [tests/fixtures](tests/fixtures). No command can run Forecastium on recorded responses. The tests require neither a login nor a network connection after dependency installation. Fetching resolutions from Metaculus, comments, and question types other than binary are outside this version.
