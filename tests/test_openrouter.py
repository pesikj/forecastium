"""OpenRouter backend: key loading, payloads and HTTP handling without the network."""

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import httpx


class KeyLoading(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / ".env"

    def key(self, environ, text=None):
        from forecastium.openrouter import api_key

        if text is not None:
            self.path.write_text(text)
        return api_key(environ, self.path)

    def test_environment_wins_over_file(self):
        self.assertEqual(
            self.key({"OPENROUTER_API_KEY": "env"}, "OPENROUTER_API_KEY=file\n"), "env"
        )

    def test_empty_environment_value_falls_back_to_file(self):
        self.assertEqual(self.key({"OPENROUTER_API_KEY": ""}, "OPENROUTER_API_KEY=file\n"), "file")

    def test_env_file_variants(self):
        for text in (
            "# comment\n\nOPENROUTER_API_KEY=sk-1\n",
            'export OPENROUTER_API_KEY="sk-1"\n',
            "OPENROUTER_API_KEY = 'sk-1'\n",
            "OTHER=x\nOPENROUTER_API_KEY=sk-1",
        ):
            with self.subTest(text=text):
                self.assertEqual(self.key({}, text), "sk-1")

    def test_missing_key_raises(self):
        with self.assertRaisesRegex(ValueError, "^OPENROUTER_API_KEY not set$"):
            self.key({})
        with self.assertRaisesRegex(ValueError, "^OPENROUTER_API_KEY not set$"):
            self.key({}, "OPENROUTER_API_KEY=\n")


FINDING = {"claim": "c", "excerpt": "e", "url": "https://abs.gov.au/census", "published": None}


def response(content, annotations=None, finish="stop", usage=None):
    message = {"role": "assistant", "content": content}
    if annotations is not None:
        message["annotations"] = annotations
    data = {"model": "mistralai/served", "choices": [{"message": message, "finish_reason": finish}]}
    if usage is not None:
        data["usage"] = usage
    return data


def cite(url):
    return {"type": "url_citation", "url_citation": {"url": url, "title": "t"}}


class Payload(unittest.TestCase):
    def test_research_body(self):
        from forecastium.models import Agent, Research
        from forecastium.openrouter import request_body

        body = request_body(Agent(backend="openrouter", model="m", effort="high"), Research, "hi")
        self.assertEqual(body["model"], "m")
        self.assertEqual(body["messages"], [{"role": "user", "content": "hi"}])
        self.assertEqual(body["response_format"]["type"], "json_schema")
        self.assertIs(body["response_format"]["json_schema"]["strict"], True)
        self.assertIn("findings", body["response_format"]["json_schema"]["schema"]["required"])
        self.assertEqual(body["provider"], {"require_parameters": True, "data_collection": "deny"})
        self.assertEqual(body["reasoning"], {"effort": "high"})
        self.assertEqual(body["plugins"], [{"id": "web", "max_results": 5}])

    def test_plain_body_has_no_plugins_or_reasoning(self):
        from forecastium.models import Agent, Plan
        from forecastium.openrouter import request_body

        body = request_body(Agent(backend="openrouter", model="m"), Plan, "hi")
        self.assertNotIn("plugins", body)
        self.assertNotIn("reasoning", body)

    def test_research_accepts_cited_findings(self):
        import json

        from forecastium.openrouter import parse_response

        answer = {"findings": [FINDING], "limitations": "l"}
        usage = {
            "prompt_tokens": 3,
            "completion_tokens": 4,
            "total_tokens": 7,
            "cost": 0.001,
            "completion_tokens_details": {"reasoning_tokens": 2},
        }
        meta = {}
        data = response(json.dumps(answer), [cite("https://abs.gov.au/census")], usage=usage)
        self.assertEqual(parse_response(data, True, meta), answer)
        self.assertEqual(meta["tools"], [{"tool": "web", "query": "https://abs.gov.au/census"}])
        self.assertEqual(meta["model"], "mistralai/served")
        self.assertEqual(
            meta["usage"],
            {
                "prompt_tokens": 3,
                "completion_tokens": 4,
                "total_tokens": 7,
                "reasoning_tokens": 2,
                "total_cost_usd": 0.001,
            },
        )

    def test_research_rejects_uncited_finding(self):
        import json

        from forecastium.openrouter import parse_response

        content = json.dumps({"findings": [FINDING], "limitations": "l"})
        message = "^Finding not among OpenRouter search results$"
        for annotations in ([cite("https://example.org/other")], None):
            with self.subTest(annotations=annotations), self.assertRaisesRegex(ValueError, message):
                parse_response(response(content, annotations), True, {})

    def test_research_without_findings_needs_no_citations(self):
        from forecastium.openrouter import parse_response

        content = '{"findings": [], "limitations": "none"}'
        self.assertEqual(parse_response(response(content), True, {})["findings"], [])

    def test_citation_matching_normalizes_urls(self):
        from forecastium.openrouter import normalize

        self.assertEqual(
            normalize("https://ABS.gov.au/census/?a=1#x"), normalize("https://abs.gov.au/census")
        )
        self.assertNotEqual(
            normalize("https://abs.gov.au/other"), normalize("https://abs.gov.au/census")
        )

    def test_fenced_json_is_parsed(self):
        from forecastium.openrouter import parse_response

        data = response('```json\n{"reason":"r","tasks":[]}\n```')
        self.assertEqual(parse_response(data, False, {}), {"reason": "r", "tasks": []})

    def test_truncated_or_empty_output_rejected(self):
        from forecastium.openrouter import parse_response

        for data in (response('{"reason":"r"', finish="length"), response("")):
            with self.subTest(data=data), self.assertRaises(ValueError):
                parse_response(data, False, {})

    def test_malformed_response_is_value_error(self):
        from forecastium.openrouter import parse_response

        for data in ({}, {"error": {"code": 500, "message": "x"}}, {"choices": []}):
            malformed = self.assertRaisesRegex(ValueError, "^Malformed openrouter response$")
            with self.subTest(data=data), malformed:
                parse_response(data, False, {})


PLAN = {"reason": "r", "tasks": []}


class Calls(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.requests = []
        self.reply = httpx.Response(200, json=response(json.dumps(PLAN)))

    def handler(self, request):
        self.requests.append(request)
        if isinstance(self.reply, Exception):
            raise self.reply
        return self.reply

    def agent(self):
        from forecastium.models import Agent

        return Agent(backend="openrouter", model="m")

    async def run_local(self, meta):
        from forecastium.agents import LocalAgents
        from forecastium.models import Plan

        runner = LocalAgents(openrouter_transport=httpx.MockTransport(self.handler))
        with patch.dict(os.environ, OPENROUTER_API_KEY="sk-secret"):
            return await runner.invoke("plan", self.agent(), "assignment", Plan, meta)

    async def test_request_headers_and_metadata(self):
        meta = {}
        self.assertEqual(await self.run_local(meta), PLAN)
        request = self.requests[0]
        self.assertEqual(str(request.url), "https://openrouter.ai/api/v1/chat/completions")
        self.assertEqual(request.headers["Authorization"], "Bearer sk-secret")
        self.assertEqual(request.headers["X-OpenRouter-Title"], "Forecastium")
        self.assertEqual(json.loads(request.content)["model"], "m")
        self.assertEqual(meta["version"], "openrouter-api")
        self.assertIs(meta["launched"], True)
        self.assertNotIn("sk-secret", json.dumps(meta))

    async def test_status_errors_are_mapped(self):
        expected = {
            401: "OpenRouter authentication required",
            402: "OpenRouter credits exhausted",
            429: "OpenRouter rate limit",
            500: "OpenRouter request failed (500)",
        }
        for status, message in expected.items():
            with self.subTest(status=status):
                body = {"error": {"code": status, "message": "sk-secret leaked"}}
                self.reply = httpx.Response(status, json=body)
                meta = {}
                with self.assertRaises(ValueError) as err:
                    await self.run_local(meta)
                self.assertEqual(str(err.exception), message)
                self.assertNotIn("sk-secret", str(err.exception) + json.dumps(meta))

    async def test_network_error_is_mapped(self):
        self.reply = httpx.ConnectError("boom")
        with self.assertRaisesRegex(ValueError, "^OpenRouter network failure$"):
            await self.run_local({})

    async def test_missing_key_sends_nothing(self):
        from forecastium import openrouter
        from forecastium.models import Plan

        with (
            tempfile.TemporaryDirectory() as tmp,
            self.assertRaisesRegex(ValueError, "^OPENROUTER_API_KEY not set$"),
        ):
            await openrouter.invoke(
                self.agent(),
                "assignment",
                Plan,
                {},
                transport=httpx.MockTransport(self.handler),
                environ={},
                env_path=Path(tmp) / ".env",
            )
        self.assertEqual(self.requests, [])

    async def test_openrouter_needs_no_cli(self):
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, PATH=tmp):
            self.assertEqual(await self.run_local({}), PLAN)


class OddResearch(unittest.TestCase):
    def test_odd_research_shapes_fail_cleanly(self):
        from forecastium.openrouter import parse_response

        good = cite("https://abs.gov.au/census")
        cases = (
            ({"findings": 5, "limitations": "l"}, [good], "^Malformed openrouter response$"),
            (
                {"findings": [FINDING], "limitations": "l"},
                [{"type": "url_citation", "url_citation": {"url": 5}}],
                "^Malformed openrouter response$",
            ),
            (
                {"findings": [dict(FINDING, url="http://[x")], "limitations": "l"},
                [good],
                "^Finding not among OpenRouter search results$",
            ),
        )
        for answer, annotations, message in cases:
            data = response(json.dumps(answer), annotations)
            with self.subTest(answer=answer), self.assertRaisesRegex(ValueError, message):
                parse_response(data, True, {})
