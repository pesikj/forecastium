"""Exercise process boundaries with local, deterministic CLI stand-ins."""

import asyncio
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from forecastium.journal import Journal
from forecastium.lab import Lab
from forecastium.models import Agent, Config, Plan, Research
from tests.support import Simulation, question, responses


class LocalControl(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        env = patch.dict(os.environ, PATH=str(self.root) + os.pathsep + os.environ["PATH"])
        env.start()
        self.addCleanup(env.stop)
        from forecastium.agents import LocalAgents

        self.runner = LocalAgents()

    def install(self, name, script):
        path = self.root / name
        path.write_text(
            """#!/usr/bin/env python3
import json,sys,time,os
args=sys.argv[1:]
if '--version' in args:
    print('test 0.1')
    sys.exit(0)
assert sys.stdin.read() == 'assignment'
assert 'assignment' not in args
def emit(event):
    print(json.dumps(event))
"""
            + script
        )
        path.chmod(0o700)

    async def test_codex_search_evidence_and_token_count(self):
        self.install(
            "codex",
            """
assert '--ignore-user-config' in args and '--ephemeral' in args
assert args[args.index('--sandbox')+1]=='read-only'
assert {'plugins','apps','shell_tool','multi_agent','hooks'} <= set(args)
assert 'web_search="live"' in args
with open(args[args.index('--output-schema')+1]) as f:
    assert 'findings' in json.load(f)['required']
emit({'type':'item.completed','item':{'type':'web_search','query':'first release'}})
emit({'type':'item.completed','item':{'type':'agent_message','text':'{"findings":[], "limitations":"No archive"}'}})
emit({'type':'turn.completed','usage':{'input_tokens':7}})
""",
        )
        meta = {}
        result = await self.runner.invoke(
            "research1", Agent(backend="codex"), "assignment", Research, meta
        )
        self.assertEqual(result["limitations"], "No archive")
        self.assertEqual(meta["usage"]["input_tokens"], 7)
        self.assertEqual(meta["tools"][0]["query"], "first release")
        self.assertEqual(meta["version"], "test 0.1")

    async def test_claude_noresearch_permissions_and_output(self):
        self.install(
            "claude",
            """
assert {'--safe-mode','--restricted','--strict-mcp-config','--no-session-persistence'} <= set(args)
assert args[args.index('--tools')+1]==''
assert args[args.index('--permission-mode')+1]=='dontAsk'
emit({'type':'system','subtype':'init','model':'test','apiKeySource':'private'})
emit({'type':'result','is_error':False,'structured_output':{'reason':'clarify','tasks':[]},
      'usage':{'output_tokens':10},'total_cost_usd':0.02})
""",
        )
        meta = {}
        answer = await self.runner.invoke("plan", Agent(backend="claude"), "assignment", Plan, meta)
        self.assertEqual(answer["reason"], "clarify")
        self.assertNotIn("private", json.dumps(meta))
        self.assertEqual(meta["usage"]["total_cost_usd"], 0.02)

    async def test_claude_research_allows_only_web_tools(self):
        self.install(
            "claude",
            """
assert set(args[args.index('--tools')+1].split(','))=={'WebSearch','WebFetch'}
emit({'type':'assistant','message':{'content':[{'type':'tool_use','name':'WebSearch','input':{'query':'sample'}}]}})
emit({'type':'result','result':'{"findings":[], "limitations":"nothing"}','is_error':False})
""",
        )
        meta = {}
        await self.runner.invoke("research2", Agent(backend="claude"), "assignment", Research, meta)
        self.assertEqual(meta["tools"][0]["query"], "sample")

    async def test_reject_unauthorized_tool_and_unsourced_finding(self):
        self.install(
            "codex",
            """
emit({'type':'item.started','item':{'type':'command_execution','command':'secret'}})
emit({'type':'item.completed','item':{'type':'agent_message','text':'{}'}})
""",
        )
        with self.assertRaisesRegex(ValueError, "tool"):
            await self.runner.invoke("plan", Agent(backend="codex"), "assignment", Plan, {})
        self.install(
            "claude",
            """
emit({'type':'result','structured_output':{'findings':[{'claim':'fabricated'}]},'is_error':False})
""",
        )
        with self.assertRaisesRegex(ValueError, "web"):
            await self.runner.invoke(
                "research2", Agent(backend="claude"), "assignment", Research, {}
            )

    async def test_model_and_effort_reach_each_cli(self):
        self.install(
            "codex",
            """
assert args[args.index('--model')+1]=='gpt-test'
assert 'model_reasoning_effort="xhigh"' in args
emit({'type':'item.completed','item':{'type':'agent_message','text':'{"reason":"r","tasks":[]}'}})
emit({'type':'turn.completed'})
""",
        )
        agent = Agent(backend="codex", model="gpt-test", effort="xhigh")
        await self.runner.invoke("plan", agent, "assignment", Plan, {})
        self.install(
            "claude",
            """
assert args[args.index('--model')+1]=='haiku'
assert args[args.index('--effort')+1]=='high'
emit({'type':'result','is_error':False,'structured_output':{'reason':'r','tasks':[]}})
""",
        )
        agent = Agent(backend="claude", model="haiku", effort="high")
        await self.runner.invoke("plan", agent, "assignment", Plan, {})
        self.install(
            "claude",
            """
assert '--model' not in args and '--effort' not in args
emit({'type':'result','is_error':False,'structured_output':{'reason':'r','tasks':[]}})
""",
        )
        await self.runner.invoke("plan", Agent(backend="claude"), "assignment", Plan, {})

    async def test_failed_process_does_not_store_raw_diagnostics(self):
        self.install("codex", "print('secret',file=sys.stderr)\nsys.exit(1)")
        meta = {}
        with self.assertRaises(ValueError) as err:
            await self.runner.invoke("plan", Agent(backend="codex"), "assignment", Plan, meta)
        self.assertEqual(meta["exit_code"], 1)
        self.assertNotIn("secret", str(err.exception) + json.dumps(meta))

    async def test_timeout_terminates_process(self):
        pid = self.root / "pid"
        self.install("claude", f"open({str(pid)!r},'w').write(str(os.getpid()))\ntime.sleep(10)")
        with self.assertRaises(TimeoutError):
            await asyncio.wait_for(
                self.runner.invoke("plan", Agent(backend="claude"), "assignment", Plan, {}), 1
            )
        with self.assertRaises(ProcessLookupError):
            os.kill(int(pid.read_text()), 0)


class ResearchBehavior(unittest.IsolatedAsyncioTestCase):
    async def test_forecast_suppresses_ambient_langsmith_tracing(self):
        from langsmith.utils import tracing_is_enabled

        observed = []

        class Recorded(Simulation):
            async def invoke(self, task, *args):
                observed.append(tracing_is_enabled())
                return await super().invoke(task, *args)

        db = Journal(":memory:")
        self.addCleanup(db.close)
        q = question()
        runner = Recorded(responses())
        with patch.dict(os.environ, LANGSMITH_TRACING="true"):
            await Lab(db, runner, q, Config(), "paired").run()
        self.assertEqual(observed, [False] * 8)

    async def test_workers_overlap_and_one_timeout_retains_other_findings(self):
        started = asyncio.Event()

        class Delayed(Simulation):
            async def invoke(self, task, *args):
                if task == "research1":
                    await started.wait()
                elif task == "research2":
                    started.set()
                    await asyncio.sleep(10)
                return await super().invoke(task, *args)

        data = responses()
        for task in ("draft", "single"):
            data[task]["reasons"][0]["citations"] = ["research1.1"]
        q = question()
        db = Journal(":memory:")
        self.addCleanup(db.close)
        run = await Lab(db, Delayed(data), q, Config(timeout_seconds=0.1), "single").run()
        self.assertEqual(run["results"]["single"]["status"], "ok")
        trace = db.read(q.id, trace=True)
        errors = [e for e in trace["events"] if e["event"] == "failure"]
        self.assertEqual([e["task"] for e in errors], ["research2"])
        self.assertIn("timeout", errors[0]["reason"])


class Telemetry(unittest.TestCase):
    def test_bad_tool_permissions_and_credentials_in_cli_metadata(self):
        from forecastium.agents import parse_events

        meta = {}
        stream = b"\n".join(
            [
                json.dumps(event).encode()
                for event in [
                    {
                        "type": "assistant",
                        "message": {
                            "content": [
                                {
                                    "type": "tool_use",
                                    "name": "WebFetch",
                                    "input": {"url": "https://example.org/a?token=private"},
                                }
                            ]
                        },
                    },
                    {
                        "type": "result",
                        "is_error": False,
                        "structured_output": {"findings": [], "limitations": "none"},
                        "usage": {"input_tokens": 42, "other": "private"},
                    },
                ]
            ]
        )
        parse_events("claude", stream, True, meta)
        self.assertNotIn("private", json.dumps(meta))
        self.assertEqual(meta["usage"]["input_tokens"], 42)
        with self.assertRaisesRegex(ValueError, "tool"):
            parse_events("claude", stream, False, {})

    def test_partial_codex_stream_is_not_a_completed_turn(self):
        from forecastium.agents import parse_events

        raw = json.dumps(
            {"type": "item.completed", "item": {"type": "agent_message", "text": "{}"}}
        ).encode()
        with self.assertRaisesRegex(ValueError, "incomplete"):
            parse_events("codex", raw, False, {})

    def codex_stream(self, *items):
        events = [{"type": "thread.started"}, {"type": "turn.started"}]
        events += [{"type": kind, "item": item} for kind, item in items]
        events.append({"type": "turn.completed", "usage": {"input_tokens": 7}})
        return "\n".join(json.dumps(event) for event in events).encode()

    def test_codex_179_search_inside_exec_tool_call(self):
        from forecastium.agents import parse_events

        final = {"findings": [{"url": "https://www.abs.gov.au/x"}], "limitations": "none"}
        call = {"id": "item_1", "type": "tool_call", "tool": "exec"}
        search = {
            "id": "item_2",
            "type": "web_search",
            "call_id": "exec-1",
            "query": "site:abs.gov.au 2021 census no religion",
        }
        stream = self.codex_stream(
            (
                "item.completed",
                {"type": "agent_message", "text": "Checking", "phase": "commentary"},
            ),
            ("item.started", call),
            ("item.started", {**search, "query": ""}),
            ("item.completed", search),
            ("item.completed", call),
            (
                "item.completed",
                {"type": "agent_message", "text": json.dumps(final), "phase": "final_answer"},
            ),
        )
        meta = {}
        self.assertEqual(parse_events("codex", stream, True, meta), final)
        self.assertEqual(
            meta["tools"],
            [{"tool": "web_search", "query": "site:abs.gov.au 2021 census no religion"}],
        )

    def test_codex_exec_tool_call_rejected_without_web_research(self):
        from forecastium.agents import parse_events

        stream = self.codex_stream(
            ("item.started", {"type": "tool_call", "tool": "exec"}),
            ("item.completed", {"type": "agent_message", "text": "{}"}),
        )
        with self.assertRaisesRegex(ValueError, "Unexpected Codex"):
            parse_events("codex", stream, False, {})

    def test_codex_other_tool_call_rejected_during_research(self):
        from forecastium.agents import parse_events

        stream = self.codex_stream(
            ("item.started", {"type": "tool_call", "tool": "apply_patch"}),
            ("item.completed", {"type": "agent_message", "text": "{}"}),
        )
        with self.assertRaisesRegex(ValueError, "Unexpected Codex"):
            parse_events("codex", stream, True, {})

    def test_codex_final_answer_wins_over_later_commentary(self):
        from forecastium.agents import parse_events

        stream = self.codex_stream(
            (
                "item.completed",
                {"type": "agent_message", "text": '{"a": 1}', "phase": "final_answer"},
            ),
            ("item.completed", {"type": "agent_message", "text": "Done.", "phase": "commentary"}),
        )
        self.assertEqual(parse_events("codex", stream, False, {}), {"a": 1})

    def test_forecast_schema_tells_model_each_reason_needs_a_citation(self):
        from forecastium.agents import output_schema
        from forecastium.models import Forecast

        reason = json.loads(output_schema(Forecast))["$defs"]["Reason"]
        self.assertIn("at least one", reason["properties"]["citations"]["description"])

    def test_forecasting_sites_match_by_domain(self):
        from forecastium.execution import forecasting_site

        for url in (
            "https://www.metaculus.com/questions/12298/",
            "https://metaculus.com/x",
            "https://polymarket.com/event/a",
            "https://manifold.markets/u/q",
            "https://kalshi.com/markets/k",
            "https://www.predictit.org/markets/1",
            "https://www.gjopen.com/questions/1",
        ):
            self.assertTrue(forecasting_site(url), url)
        for url in (
            "https://www.abs.gov.au/x",
            "https://notmetaculus.com/",
            "https://example.org/",
        ):
            self.assertFalse(forecasting_site(url), url)

    def test_every_prompt_forbids_forecasts_for_this_question(self):
        from forecastium.execution import prompt
        from forecastium.models import Critique, Forecast, Plan, Research

        for schema in (Plan, Research, Forecast, Critique):
            text = prompt(question(), schema, {})
            self.assertIn("Metaculus", text)
            self.assertIn("prediction market", text)

    def test_empty_or_malformed_cli_data_fails_safely(self):
        from forecastium.agents import parse_events

        with self.assertRaises((ValueError, TypeError)):
            parse_events("claude", b"", False, {})
