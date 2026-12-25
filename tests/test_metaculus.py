"""Metaculus questions: references, conversion, checks and HTTP calls without the network."""

import json
import unittest
from datetime import UTC, datetime
from pathlib import Path

FIXTURE = Path(__file__).with_name("fixtures") / "metaculus_post.json"
NOW = datetime(2026, 12, 25, tzinfo=UTC)


def post():
    return json.loads(FIXTURE.read_text())


class Convert(unittest.TestCase):
    def test_post_id_variants(self):
        from forecastium.metaculus import post_id

        for ref in (
            "12298",
            " 12298 ",
            "https://www.metaculus.com/questions/12298/australia-no-religion-majority-2026-census/",
            "https://metaculus.com/questions/12298",
            "http://www.metaculus.com/questions/12298/?sub=1#c",
        ):
            with self.subTest(ref=ref):
                self.assertEqual(post_id(ref), 12298)
        for ref in (
            "https://example.com/questions/12298/",
            "https://www.metaculus.com/tournament/x/",
            "abc",
            "-5",
            "0",
        ):
            bad = self.assertRaisesRegex(
                ValueError, "^Expected a Metaculus question URL or number$"
            )
            with self.subTest(ref=ref), bad:
                post_id(ref)

    def test_converts_binary_post(self):
        from forecastium.metaculus import to_target

        data = post()
        target = to_target(data, NOW)
        q = target.question
        self.assertEqual((target.post_id, target.question_id), (1001, 2002))
        self.assertEqual(q.id, "metaculus-1001")
        self.assertEqual(q.source, "https://www.metaculus.com/questions/1001/")
        self.assertEqual(q.question, data["question"]["title"])
        self.assertEqual(q.yes, data["question"]["resolution_criteria"])
        self.assertEqual(
            q.no,
            "Resolves No if the Yes criteria above are not met. " + data["question"]["fine_print"],
        )
        self.assertEqual(q.background, data["question"]["description"])
        self.assertEqual(q.deadline, datetime(2030, 3, 1, tzinfo=UTC))
        self.assertEqual(q.resolve_at, datetime(2030, 5, 1, tzinfo=UTC))
        self.assertNotIn("0.42", q.model_dump_json())

    def test_no_text_without_fine_print(self):
        from forecastium.metaculus import to_target

        data = post()
        data["question"]["fine_print"] = ""
        data["question"]["description"] = ""
        q = to_target(data, NOW).question
        self.assertEqual(q.no, "Resolves No if the Yes criteria above are not met.")
        self.assertIsNone(q.background)

    def test_resolve_time_falls_back_to_close(self):
        from forecastium.metaculus import to_target

        for value in (None, "2029-01-01T00:00:00Z"):
            data = post()
            data["question"]["scheduled_resolve_time"] = value
            with self.subTest(value=value):
                q = to_target(data, NOW).question
                self.assertEqual(q.resolve_at, q.deadline)

    def test_refusals(self):
        from forecastium.metaculus import to_target

        def changed(where, key, value):
            data = post()
            target = data if where == "post" else data["question"]
            if value is KeyError:
                del target[key]
            else:
                target[key] = value
            return data

        cases = (
            (
                changed("post", "question", KeyError),
                NOW,
                "Metaculus post 1001 is not a single question",
            ),
            (
                changed("q", "type", "numeric"),
                NOW,
                "Only binary questions are supported (got numeric)",
            ),
            (
                changed("post", "status", "upcoming"),
                NOW,
                "Metaculus question 1001 is not open (upcoming)",
            ),
            (changed("q", "status", "closed"), NOW, "Metaculus question 1001 is not open (closed)"),
            (post(), datetime(2030, 3, 2, tzinfo=UTC), "Metaculus question 1001 has closed"),
            (
                changed("q", "resolution_criteria", ""),
                NOW,
                "Metaculus question 1001 has no title or resolution criteria",
            ),
        )
        for data, at, message in cases:
            with self.subTest(message=message), self.assertRaises(ValueError) as err:
                to_target(data, at)
            self.assertEqual(str(err.exception), message)


class OddData(unittest.TestCase):
    def test_odd_fields_are_refused_before_the_run(self):
        from forecastium.metaculus import to_target

        cases = (("title", 5), ("description", {"x": 1}), ("id", None), ("id", "x"), ("id", True))
        for key, value in cases:
            data = post()
            data["question"][key] = value
            with self.subTest(key=key, value=value), self.assertRaises(ValueError) as err:
                to_target(data, NOW)
            self.assertTrue(
                str(err.exception).startswith("Metaculus question 1001 has invalid data")
            )


class Client(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        import httpx

        self.httpx = httpx
        self.requests = []
        self.reply = httpx.Response(200, json=post())
        self.transport = httpx.MockTransport(self.handler)

    def handler(self, request):
        self.requests.append(request)
        if isinstance(self.reply, Exception):
            raise self.reply
        return self.reply

    async def test_fetch_sends_key_only_when_present(self):
        from forecastium.metaculus import fetch

        self.assertEqual(await fetch(1001, "k1", transport=self.transport), post())
        first = self.requests[0]
        self.assertEqual(first.method, "GET")
        self.assertEqual(str(first.url), "https://www.metaculus.com/api/posts/1001/")
        self.assertEqual(first.headers["Authorization"], "Token k1")
        await fetch(1001, None, transport=self.transport)
        self.assertNotIn("Authorization", self.requests[1].headers)

    async def test_fetch_errors(self):
        from forecastium.metaculus import fetch

        leak = {"detail": "k1 leaked"}
        cases = (
            (self.httpx.Response(404, json=leak), "Metaculus question 1001 not found"),
            (self.httpx.Response(401, json=leak), "Metaculus authentication failed"),
            (self.httpx.Response(403, json=leak), "Metaculus authentication failed"),
            (self.httpx.Response(500, json=leak), "Metaculus request failed (500)"),
            (self.httpx.ConnectError("k1 boom"), "Metaculus network failure"),
            (self.httpx.Response(200, text="<html>k1</html>"), "Metaculus request failed (200)"),
            (self.httpx.Response(200, json=["k1"]), "Metaculus request failed (200)"),
        )
        for reply, message in cases:
            self.reply = reply
            with self.subTest(message=message), self.assertRaises(ValueError) as err:
                await fetch(1001, "k1", transport=self.transport)
            self.assertEqual(str(err.exception), message)

    def test_clamp(self):
        from forecastium.metaculus import clamp

        self.assertEqual((clamp(0.0), clamp(1.0), clamp(0.31)), (0.001, 0.999, 0.31))

    async def test_submit_body(self):
        from forecastium.metaculus import submit

        for status in (200, 201):
            self.reply = self.httpx.Response(status, json={})
            with self.subTest(status=status):
                self.assertEqual(await submit(2002, 1.0, "k1", transport=self.transport), 0.999)
        request = self.requests[0]
        self.assertEqual(request.method, "POST")
        self.assertEqual(str(request.url), "https://www.metaculus.com/api/questions/forecast/")
        self.assertEqual(request.headers["Authorization"], "Token k1")
        self.assertEqual(
            json.loads(request.content),
            [{"question": 2002, "source": "api", "probability_yes": 0.999}],
        )

    async def test_submit_errors(self):
        from forecastium.metaculus import submit

        leak = {"detail": "k1 leaked"}
        cases = (
            (self.httpx.Response(400, json=leak), "Metaculus rejected the forecast (400)"),
            (self.httpx.Response(401, json=leak), "Metaculus authentication failed"),
            (self.httpx.Response(403, json=leak), "Metaculus authentication failed"),
            (self.httpx.Response(502, json=leak), "Metaculus request failed (502)"),
            (self.httpx.ConnectError("k1 boom"), "Metaculus network failure"),
        )
        for reply, message in cases:
            self.reply = reply
            with self.subTest(message=message), self.assertRaises(ValueError) as err:
                await submit(2002, 0.5, "k1", transport=self.transport)
            self.assertEqual(str(err.exception), message)
