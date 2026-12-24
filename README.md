# Forecastium

Forecastium runs a small experiment on binary questions. Does a targeted second round of research improve the forecast enough to justify the extra work?

LangGraph orchestrates local Codex CLI and Claude Code processes. Forecastium validates structured responses, records the evidence in SQLite and scores forecasts when you enter outcomes. The CLIs handle model access and web research. LangSmith tracing is disabled for these runs.

## Try it offline

From the repository root, use Python 3.11+ and `uv`. The demo uses a fictional transit authority and fixed responses. It launches no agents.

```sh
uv sync --frozen
uv run --frozen python -m forecastium --db demo.sqlite run examples/question.json --responses examples/responses.json
uv run --frozen python -m forecastium --db demo.sqlite replay transit-demo
uv run --frozen python -m forecastium --db demo.sqlite resolve transit-demo no --source "Simulated first bulletin"
uv run --frozen python -m forecastium --db demo.sqlite report
```

The example shows the difference between revised historical figures and the first figures that decide the question. The shared draft gives 70%. After critique the single pass gives 65%. The adaptive strategy retrieves the first releases and gives 45%. For the simulated No outcome, squared errors are 0.4225 and 0.2025. The paired difference is −0.22. These figures illustrate scoring only.

A question ID can be attempted once per database, including failures. To repeat an experiment, use a fresh database name. Simulations and live runs must use separate databases.

## Forecast a real question

1. Copy [examples/question.json](examples/question.json) to `question.json`. Replace the fictional details with a unique ID, precise yes and no conditions, a public resolution source, the forecast deadline and expected resolution time. Include time zones, missing-data rules and whether revisions count.
2. Check that the selected local CLIs are available and signed in. Run `codex login status` and `claude auth status` in your terminal. Live operation requires CLI versions supporting the options in [agents.py](forecastium/agents.py). OpenRouter roles need no CLI or login. Put `OPENROUTER_API_KEY=…` in a `.env` file in the folder you run Forecastium from. A key set in your shell takes priority. `.env` files are ignored by git.
3. Review [examples/config.yaml](examples/config.yaml). The configuration is YAML. Each role takes a mapping with a `backend` (`codex`, `claude` or `openrouter`), a `model` and an optional `effort`. The model is optional for Codex and Claude, which then use their CLI defaults. A bare `codex` or `claude`, such as `verify: codex`, is shorthand for that CLI with its default model and effort. Claude Code accepts effort `low`, `medium`, `high`, `xhigh` or `max`, and model aliases such as `haiku`, `sonnet` or `opus` or a full model name. Codex accepts effort `minimal`, `low`, `medium`, `high` or `xhigh`. For example, `current: {backend: claude, model: haiku, effort: high}` runs Haiku at high effort and `critic: {backend: claude, model: opus, effort: low}` runs Opus at low effort. The example assigns historical research, verification, planning and forecasting to Codex. Claude Code handles current conditions and critique. [configs/metaculus.yaml](configs/metaculus.yaml) is a configuration for live Metaculus questions. `openrouter` needs an OpenRouter model ID, such as `mistralai/mistral-small-3.2-24b-instruct`, and accepts effort `none`, `minimal`, `low`, `medium`, `high`, `xhigh` or `max`. Non-reasoning models, including most Mistral models, ignore effort. Requests go only to providers that support the strict JSON format and the effort setting and that don't store prompts. OpenRouter researchers use OpenRouter's web search, about $0.007 per search plus the model cost. Each finding must cite a page that search returned. Questions and evidence are sent to OpenRouter and its providers. You can choose any backend, model and effort for every role. The journal and trace record each role's model and effort. Changing the assignment during a paired comparison would confound the experiment.
4. Start a live run explicitly. The question and supporting material will be passed to the configured CLIs and OpenRouter. Use public information and keep credentials out of inputs.

```sh
uv run --frozen python -m forecastium --db live.sqlite run question.json --config configs/metaculus.yaml --strategy paired --live
```

The output includes each probability, reasons, source excerpts, uncertainty and stop reason. Use the actual question ID, resolution time and official source in place of the placeholders below.

```sh
uv run --frozen python -m forecastium --db live.sqlite replay QUESTION_ID
uv run --frozen python -m forecastium --db live.sqlite resolve QUESTION_ID yes --source "PUBLIC_URL" --at "2030-05-01T10:00:00Z"
uv run --frozen python -m forecastium --db live.sqlite report
```

Omit `--at` to record the current time. Future resolutions and outcomes predating the forecast are rejected. Corrections append to the history and the latest entry determines scoring. Outcomes can be `yes`, `no`, `ambiguous` or `annulled`. The last two are excluded from scoring.

## How to inspect and extend the lab

Edit the role instructions in [forecastium/prompts](forecastium/prompts). The researcher prompt covers all research assignments. The forecaster prompt covers drafts and final forecasts. Every role also receives the instructions in [shared.md](forecastium/prompts/shared.md). Prompt edits affect the fingerprint of new runs.

Use `graph` to see all possible routes as Mermaid text generated from the compiled LangGraph workflow. Use `trace` to see the path one question actually took. Both commands work offline.

```sh
uv run python -m forecastium graph > workflow.mmd
uv run python -m forecastium --db live.sqlite trace rapid7-above-30-2027
```

During a run, progress goes to stderr. Redirect stdout to save the JSON result while watching the agents work. Add `--quiet` to hide progress. The journal still records the run.

```sh
uv run python -m forecastium --db demo.sqlite run examples/question.json --responses examples/responses.json > result.json
uv run python -m forecastium --db demo.sqlite trace transit-demo
```

Times on the left are seconds since the run began. Arrows mark agent starts, check marks show completions and diamonds show routing decisions. Overlapping calls are marked as parallel. In paired runs the final difference is adaptive minus single, in percentage points. Use `replay` for full JSON including prompts and responses.

- [strategies.py](forecastium/strategies.py) builds the LangGraph workflow. Conditional edges read the current state. Each `Send` assigns a question to a researcher. History, current events, verification and follow-up have distinct nodes that share one researcher implementation. Initial reports converge at `aggregate_evidence`. Follow-up results go through `update_evidence`.
- [models.py](forecastium/models.py) defines the Pydantic `ForecastState` for one run. It holds the plan, named research reports, evidence, limitations, draft, critique, decision history and strategy results. Each `OrchestrationDecision` records the action, reason, requested tasks and applicable strategy. Parallel workers each return one named report. LangGraph combines those dictionaries before aggregation.
- [nodes.py](forecastium/nodes.py) contains the individual workflow steps. Each returns a partial state update. [evidence.py](forecastium/evidence.py) combines reports in planner order so citation IDs stay stable when workers finish out of order.
- [execution.py](forecastium/execution.py) supplies the journal and agent runner through LangGraph's runtime context. It renders prompts, applies deadlines and validates responses. Check cited excerpts against the claims when auditing a run.
- [lab.py](forecastium/lab.py) starts the experiment and saves each strategy result as the graph produces it. A paired run saves its single-pass forecast before follow-up research. A completed forecast survives an interruption during that research.
- [agents.py](forecastium/agents.py) launches each assignment in a fresh temporary directory, passes the prompt through stdin and requests restricted tool access. Only researchers get built-in web tools. Reported unexpected tool use or sourced findings without observed web activity invalidate the assignment. CLI controls depend on the installed versions and local policies. An unavailable CLI has no fallback provider. [openrouter.py](forecastium/openrouter.py) calls OpenRouter's chat completions API for `openrouter` roles. It never stores the API key or raw responses, and it doesn't retry. A failed call fails the assignment.
- [journal.py](forecastium/journal.py) stores configuration, code fingerprint, prompts, validated outputs, decision history, failures and available usage data. `replay` reads this history without rerunning the agents. Logs can contain question text and source excerpts. Keep the database private.

The CLI exits with 0 for a completed run including a deliberate abstention, 1 for a failed strategy, or 2 for invalid inputs or storage errors. Use `replay` to inspect failures. A worker timeout closes its process group. A run interrupted externally may retain a partial trace.

## First pilot

Choose ten upcoming questions with public resolution criteria before their outcomes are known. Keep the same role configuration and a single fresh database for the cohort. Run each question once in paired mode. Record its outcome when available.

The report gives each strategy's coverage, abstentions, failures and mean Brier loss, calculated as the average of `(probability − outcome)²` with Yes = 1. The primary metric is `mean_delta`, adaptive loss minus single-pass loss on the same resolved questions. Negative favors adaptive. Inspect `paired_count` and `unmatched` alongside it. Ten questions can check the workflow but provide little evidence of a lasting accuracy advantage.

The question totals count shared work once. Strategy totals include the shared work each would need alone. Worker seconds add concurrent task durations. Elapsed seconds measure wall time. Missing usage is recorded as null. CLI-reported token and cost figures are observations only.

## Development

```sh
uv run --frozen python -m unittest
```

Tests exercise SQLite, scoring, policy decisions, deadlines, citation checks and actual subprocess handling with deterministic CLI stand-ins. They require neither a login nor a network connection after dependency installation. Live competition submissions and outcome polling are outside this version.
