"""OpenRouter backend: key loading, payloads and HTTP handling without the network."""

import tempfile
import unittest
from pathlib import Path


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
