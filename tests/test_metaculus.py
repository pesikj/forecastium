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
