import io
import json
import os
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import httpx

from tests.support import Simulation, post, responses

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


class CliHarness(unittest.TestCase):
    """Run the CLI in-process with Metaculus and the agents replaced by test doubles."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.db = self.root / "test.sqlite"
        self.post = post()
        self.responses = responses()
        self.requests = []
        self.submit_reply = httpx.Response(201, json={})
        self.fetch_reply = None
        self.make_runner = lambda: Simulation(self.responses)
        # Never read the repository's real .env or a key from the developer's shell.
        cwd = Path.cwd()
        os.chdir(self.root)
        self.addCleanup(os.chdir, cwd)
        env = dict(os.environ)
        env.pop("METACALCULUS_API_KEY", None)
        self.environ = patch.dict(os.environ, env, clear=True)
        self.environ.start()
        self.addCleanup(self.environ.stop)

    def serve(self, request):
        self.requests.append(request)
        if request.method == "POST":
            return self.submit_reply
        if self.fetch_reply is not None:
            return self.fetch_reply
        if request.url.path == f"/api/posts/{self.post['id']}/":
            return httpx.Response(200, json=self.post)
        return httpx.Response(404, json={})

    def posts(self):
        return [json.loads(r.content) for r in self.requests if r.method == "POST"]

    def command(self, *args, status=0):
        from forecastium.__main__ import main

        out, err = io.StringIO(), io.StringIO()
        with (
            redirect_stdout(out),
            redirect_stderr(err),
            patch("forecastium.__main__.make_runner", lambda: self.make_runner()),
            patch("forecastium.__main__.METACULUS_TRANSPORT", httpx.MockTransport(self.serve)),
        ):
            try:
                code = main(["--db", str(self.db), *map(str, args)])
            except SystemExit as e:
                code = e.code
        self.assertEqual(code, status, err.getvalue() + out.getvalue())
        return SimpleNamespace(stdout=out.getvalue(), stderr=err.getvalue(), returncode=code)

    def cli(self, *args, status=0):
        proc = self.command(*args, status=status)
        return json.loads(proc.stdout if proc.stdout else proc.stderr)

    def simulate(self, *args, status=0):
        return self.cli("run", self.post["id"], *args, status=status)


class LabTest(CliHarness):
    def test_config_sets_model_and_effort_per_role(self):
        from pydantic import ValidationError

        from forecastium.__main__ import load_config
        from forecastium.models import Config

        config = load_config(EXAMPLES / "config.yaml")
        self.assertEqual(
            config.current.model_dump(), {"backend": "claude", "model": "haiku", "effort": "high"}
        )
        self.assertEqual(
            config.critic.model_dump(), {"backend": "claude", "model": "opus", "effort": "low"}
        )
        self.assertEqual(
            config.verify.model_dump(), {"backend": "codex", "model": None, "effort": None}
        )
        for bad in (
            {"critic": {"backend": "codex", "effort": "max"}},
            {"critic": {"backend": "claude", "effort": "minimal"}},
            {"critic": {"backend": "claude", "model": "--dangerous"}},
            {"critic": {"backend": "gemini"}},
            {"critic": {"backend": "claude", "temperature": 1}},
        ):
            with self.assertRaises(ValidationError):
                Config.model_validate(bad)

    def test_openrouter_config_requires_model(self):
        from pydantic import ValidationError

        from forecastium.models import Agent, Config

        agent = Agent(backend="openrouter", model="mistralai/magistral-medium-2506", effort="none")
        self.assertEqual(agent.effort, "none")
        Config.model_validate(
            {"critic": {"backend": "openrouter", "model": "mistralai/mistral-small"}}
        )
        for bad in (
            {"backend": "openrouter"},
            "openrouter",
            {"backend": "openrouter", "model": "m", "effort": "extreme"},
        ):
            with self.assertRaises(ValidationError):
                Config.model_validate({"critic": bad})

    def test_rejects_non_metaculus_input(self):
        error = self.cli("run", "question.json", status=2)["error"]
        self.assertEqual(error, "Expected a Metaculus question URL or number")
        self.assertEqual(self.requests, [])

    def test_offline_flags_are_gone(self):
        self.command("run", "1001", "--responses", "x", status=2)
        self.command("run", "1001", "--live", status=2)
        self.assertEqual(self.requests, [])

    def test_refused_question_starts_no_agent(self):
        from unittest.mock import Mock

        self.post["question"]["type"] = "numeric"
        self.make_runner = Mock()
        error = self.cli("run", "1001", status=2)["error"]
        self.assertEqual(error, "Only binary questions are supported (got numeric)")
        self.make_runner.assert_not_called()

    def test_publish_without_key_spends_nothing(self):
        from unittest.mock import Mock

        self.make_runner = Mock()
        error = self.cli("run", "1001", "--publish", status=2)["error"]
        self.assertEqual(error, "METACALCULUS_API_KEY not set")
        self.assertEqual(self.requests, [])
        self.make_runner.assert_not_called()

    def test_rejected_key_on_fetch(self):
        os.environ["METACALCULUS_API_KEY"] = "sk-secret"
        self.fetch_reply = httpx.Response(401, json={"detail": "sk-secret is invalid"})
        run = self.command("run", "1001", status=2)
        self.assertIn("Metaculus authentication failed", run.stderr)
        stored = self.db.read_bytes() if self.db.exists() else b""
        self.assertNotIn("sk-secret", run.stdout + run.stderr)
        self.assertNotIn(b"sk-secret", stored)

    def test_rerun_same_question_refused(self):
        self.simulate()
        self.assertIn("metaculus-1001 already attempted", self.simulate(status=2)["error"])

    def test_graph_shows_specialist_routes_without_opening_database(self):
        diagram = self.command("graph").stdout
        self.assertFalse(self.db.exists())
        for role in ("historical", "current", "verification"):
            self.assertIn(f"{role}_research --> aggregate_evidence", diagram)
        self.assertIn("followup_research --> update_evidence", diagram)

    def test_progress_matches_stored_trace_and_preserves_json(self):
        run = self.command("run", "1001")
        qid = json.loads(run.stdout)["question"]["id"]
        self.assertEqual(self.command("trace", qid).stdout, run.stderr)
        self.assertIn("45% (-20.00 pp vs single)", run.stderr)
        events = self.cli("replay", qid)["events"]
        request = next(e for e in events if e.get("action") == "request_followup")
        self.assertEqual(request["requested_tasks"], [self.responses["critique"]["followup"]])

    def test_quiet_still_records_followup(self):
        run = self.command("run", "1001", "--quiet")
        self.assertEqual(run.stderr, "")
        self.assertIn("Follow-up research", self.command("trace", "metaculus-1001").stdout)

    def test_paired_forecasts_preserve_separate_evidence_and_count_shared_work_once(self):
        run = self.simulate()
        self.assertEqual(run["mode"], "simulation")
        self.assertEqual(run["results"]["single"]["forecast"]["probability"], 0.65)
        self.assertEqual(run["results"]["adaptive"]["forecast"]["probability"], 0.45)
        self.assertNotIn("followup.1", run["results"]["single"]["sources"])
        self.assertEqual(
            run["results"]["adaptive"]["sources"]["followup.1"]["url"],
            "https://example.org/archive",
        )
        trace = self.cli("replay", "metaculus-1001")
        starts = [e["task"] for e in trace["events"] if e["event"] == "start"]
        self.assertEqual(
            starts,
            [
                "plan",
                "research1",
                "research2",
                "draft",
                "critique",
                "single",
                "followup",
                "adaptive",
            ],
        )
        self.assertEqual(trace["results"], run["results"])
        self.assertEqual(self.cli("report")["paired_count"], 0)

    def test_resolution_correction_recomputes_scores_without_rewriting_history(self):
        original = self.simulate()
        for outcome, delta in [("yes", 0.18), ("no", -0.22), ("annulled", None)]:
            self.cli("resolve", "metaculus-1001", outcome, "--source", "test bulletin")
            report = self.cli("report")
            if delta is not None:
                self.assertAlmostEqual(report["mean_delta"], delta)
                self.assertEqual(report["paired_count"], 1)
            else:
                self.assertIsNone(report["mean_delta"])
                self.assertEqual(report["paired_count"], 0)
        trace = self.cli("replay", "metaculus-1001")
        self.assertEqual([x["outcome"] for x in trace["resolutions"]], ["yes", "no", "annulled"])
        self.assertEqual(trace["results"], original["results"])
        self.assertIn("error", self.simulate(status=2))

    def test_duplicate_followup_reuses_control(self):
        self.responses["critique"]["followup"]["query"] = " CHECK CURRENT SERVICE DISRUPTIONS! "
        result = self.simulate()["results"]
        self.assertEqual(result["adaptive"]["forecast"]["probability"], 0.65)
        self.assertIn("duplicate", result["adaptive"]["reason"])

    def test_no_new_information_records_the_attempt(self):
        self.responses["followup"]["findings"] = []
        self.assertEqual(self.simulate()["results"]["adaptive"]["forecast"]["probability"], 0.65)
        self.assertEqual(self.cli("report")["followups"], 1)

    def test_critic_can_stop_with_no_followup(self):
        self.responses["critique"]["followup"] = None
        self.assertEqual(self.simulate()["results"]["adaptive"]["forecast"]["probability"], 0.65)
        self.assertEqual(self.cli("report")["followups"], 0)

    def test_single_does_not_consume_followup(self):
        self.assertEqual(list(self.simulate("--strategy", "single")["results"]), ["single"])
        self.assertEqual(self.cli("report")["followups"], 0)

    def test_invented_citation_fails_only_the_affected_branch(self):
        self.responses["adaptive"]["reasons"][0]["citations"] = ["invented"]
        results = self.simulate(status=1)["results"]
        self.assertEqual(results["single"]["status"], "ok")
        self.assertEqual(results["adaptive"]["status"], "failed")
        self.assertIn("citation", results["adaptive"]["reason"])
        self.cli("resolve", "metaculus-1001", "yes", "--source", "test")
        report = self.cli("report")
        self.assertEqual(report["unmatched"], ["metaculus-1001"])
        self.assertEqual(report["strategies"]["adaptive"]["failures"], 1)

    def test_uncited_reason_is_dropped_instead_of_failing_the_forecast(self):
        self.responses["draft"]["reasons"].append({"text": "Hunch.", "citations": []})
        results = self.simulate()["results"]
        self.assertEqual(results["single"]["status"], "ok")
        self.assertEqual(results["adaptive"]["status"], "ok")
        draft = next(
            e
            for e in self.cli("replay", "metaculus-1001")["events"]
            if e["event"] == "response" and e["task"] == "draft"
        )
        self.assertEqual(draft["dropped_reasons"], 1)
        self.assertEqual(
            [r["text"] for r in draft["output"]["reasons"]],
            [self.responses["draft"]["reasons"][0]["text"]],
        )

    def draft_response(self):
        return next(
            e
            for e in self.cli("replay", "metaculus-1001")["events"]
            if e["event"] == "response" and e["task"] == "draft"
        )

    def test_unknown_citation_is_removed_when_reason_has_a_known_one(self):
        self.responses["draft"]["reasons"][0]["citations"] = ["research1.1", "invented"]
        results = self.simulate()["results"]
        self.assertEqual(results["single"]["status"], "ok")
        draft = self.draft_response()
        self.assertEqual(draft["unknown_citations"], ["invented"])
        self.assertEqual(draft["output"]["reasons"][0]["citations"], ["research1.1"])
        self.assertNotIn("dropped_reasons", draft)

    def test_reason_citing_only_unknown_ids_is_dropped(self):
        self.responses["draft"]["reasons"].append({"text": "Guess.", "citations": ["made.up"]})
        results = self.simulate()["results"]
        self.assertEqual(results["adaptive"]["status"], "ok")
        draft = self.draft_response()
        self.assertEqual(draft["dropped_reasons"], 1)
        self.assertEqual(draft["unknown_citations"], ["made.up"])
        self.assertEqual(len(draft["output"]["reasons"]), 1)

    def test_known_ids_listed_in_one_string_are_split(self):
        self.responses["draft"]["reasons"][0]["citations"] = ["research1.1, research2.1"]
        self.simulate()
        self.assertEqual(
            self.draft_response()["output"]["reasons"][0]["citations"],
            ["research1.1", "research2.1"],
        )

    def test_failure_names_the_unknown_ids_shortened(self):
        self.responses["draft"]["reasons"] = [
            {"text": "Guess.", "citations": ["invented", "x" * 200]}
        ]
        reason = self.simulate(status=1)["results"]["single"]["reason"]
        self.assertIn("Unknown evidence citation", reason)
        self.assertIn("invented", reason)
        self.assertNotIn("x" * 41, reason)

    def response(self, task):
        return next(
            e
            for e in self.cli("replay", "metaculus-1001")["events"]
            if e["event"] == "response" and e["task"] == task
        )

    def test_findings_from_forecasting_sites_never_become_evidence(self):
        self.responses["research2"]["findings"][0]["url"] = (
            "https://www.metaculus.com/questions/1001/"
        )
        results = self.simulate()["results"]
        self.assertEqual(results["single"]["status"], "ok")
        for result in results.values():
            self.assertNotIn("research2.1", result["sources"])
        research = self.response("research2")
        self.assertEqual(research["blocked_sources"], ["www.metaculus.com"])
        self.assertEqual(research["output"]["findings"], [])

    def test_forecast_with_only_uncited_reasons_still_fails(self):
        self.responses["draft"]["reasons"] = [{"text": "Hunch.", "citations": []}]
        results = self.simulate(status=1)["results"]
        self.assertEqual(results["single"]["status"], "failed")
        self.assertIn("draft", results["single"]["reason"])

    def test_control_failure_does_not_cancel_adaptive_followup(self):
        self.responses["single"]["reasons"][0]["citations"] = ["followup.1"]
        results = self.simulate(status=1)["results"]
        self.assertEqual(results["single"]["status"], "failed")
        self.assertEqual(results["adaptive"]["forecast"]["probability"], 0.45)

    def test_standalone_adaptive_finalizes_when_critic_requests_nothing(self):
        self.responses["critique"]["followup"] = None
        self.responses["adaptive"] = self.responses.pop("single")
        results = self.simulate("--strategy", "adaptive")["results"]
        self.assertEqual(results["adaptive"]["forecast"]["probability"], 0.65)
        self.assertEqual(self.cli("report")["followups"], 0)

    def test_unavailable_evidence_abstains_instead_of_guessing(self):
        for task in ("research1", "research2"):
            self.responses[task]["findings"] = []
        result = self.simulate()["results"]["single"]
        self.assertEqual(result["status"], "abstained")
        self.assertIsNone(result["forecast"])

    def test_date_or_probability_errors_are_not_silently_accepted(self):
        close = self.post["question"]
        close["scheduled_close_time"] = "2020-03-01T00:00:00Z"
        self.assertIn("error", self.simulate(status=2))
        close["scheduled_close_time"] = "2030-03-01T00:00:00"
        self.assertIn("error", self.simulate(status=2))
        close["scheduled_close_time"] += "Z"
        self.responses["draft"]["probability"] = 1.1
        self.assertEqual(self.simulate(status=1)["results"]["single"]["status"], "failed")

    def test_unapproved_command_rejected_before_launch(self):
        path = self.root / "bad.yaml"
        path.write_text("planner: python3\n")
        self.assertIn("planner", self.simulate("--config", path, status=2)["error"])
        path.write_text("planner: [codex\n")
        self.assertIn("Invalid YAML", self.simulate("--config", path, status=2)["error"])
        path.write_text("- codex\n")
        self.assertIn("mapping", self.simulate("--config", path, status=2)["error"])

    def test_strategy_usage_counts_shared_work_once_in_run_and_attributes_extra_work(self):
        self.simulate()
        report = self.cli("report")
        self.assertEqual(report["questions"][0]["assignments"], 8)
        self.assertEqual(report["questions"][0]["cli_invocations"], 0)
        self.assertEqual(report["strategies"]["single"]["assignments"], 6)
        self.assertEqual(report["strategies"]["adaptive"]["assignments"], 7)
        self.assertEqual(report["changes"], 1)

    def test_controls_share_the_same_finalization_when_no_change(self):
        self.responses["critique"]["followup"] = None
        self.simulate()
        report = self.cli("report")
        self.assertEqual(report["questions"][0]["assignments"], 6)
        self.assertEqual(report["strategies"]["adaptive"]["assignments"], 6)
        self.assertEqual(report["strategies"]["single"]["assignments"], 6)

    def test_standalone_adaptive_uses_only_adaptive_branch(self):
        run = self.simulate("--strategy", "adaptive")
        self.assertEqual(list(run["results"]), ["adaptive"])
        self.assertEqual(run["results"]["adaptive"]["forecast"]["probability"], 0.45)
        self.assertEqual(self.cli("report")["questions"][0]["assignments"], 7)

    def test_future_publication_cannot_enter_evidence_pool(self):
        self.responses["followup"]["findings"][0]["published"] = "2099-12-01"
        run = self.simulate()
        self.assertEqual(run["results"]["adaptive"]["forecast"]["probability"], 0.65)
        self.assertIn("future", run["results"]["adaptive"]["reason"])

    def test_multiple_excerpts_from_one_source_are_linked(self):
        self.responses["research2"]["findings"][0]["url"] = "https://example.org/revised#section"
        run = self.simulate()
        sources = run["results"]["single"]["sources"]
        self.assertEqual(sources["research1.1"]["source_id"], sources["research2.1"]["source_id"])

    def test_unobservable_resolution_does_not_count_as_no(self):
        self.simulate()
        self.cli("resolve", "metaculus-1001", "ambiguous", "--source", "no data")
        report = self.cli("report")
        self.assertIsNone(report["mean_delta"])
        self.assertEqual(report["strategies"]["single"]["scored"], 0)
        self.assertIn(
            "before",
            self.cli(
                "resolve",
                "metaculus-1001",
                "no",
                "--source",
                "early",
                "--at",
                "2021-01-01T00:00:00Z",
                status=2,
            )["error"],
        )

    def test_simulations_cannot_contaminate_live_scores(self):
        self.simulate()
        self.post["id"] = 1002
        self.make_runner = lambda: SimpleNamespace(mode="live")
        self.assertIn("separate", self.cli("run", "1002", status=2)["error"])

    def test_incomplete_paired_run_cannot_be_resolved_mid_forecast(self):
        from forecastium.journal import Journal
        from forecastium.models import Config, Resolution, now
        from tests.support import question

        journal = Journal(self.db)
        self.addCleanup(journal.close)
        q = question()
        journal.start(q, Config(), "paired", "simulation")
        journal.save(q.id, {"single": {"at": now().isoformat(), "status": "failed"}})
        with self.assertRaises(ValueError):
            journal.resolve(q.id, Resolution(outcome="no", source="early"))

    def test_grouping_of_duplicate_initial_assignments_is_visible(self):
        self.responses["plan"]["tasks"][1] = self.responses["plan"]["tasks"][0]
        self.responses["critique"]["followup"] = None
        for key in ("draft", "single"):
            self.responses[key]["reasons"][0]["citations"] = ["research1.1"]
        self.simulate()
        trace = self.cli("replay", "metaculus-1001")
        starts = [e["task"] for e in trace["events"] if e["event"] == "start"]
        self.assertNotIn("research2", starts)
        self.assertEqual(self.cli("report")["questions"][0]["assignments"], 5)

    def test_signed_source_urls_are_rejected_before_storage(self):
        self.responses["research2"]["findings"][0]["url"] = "https://example.org/a?token=private"
        self.responses["research1"]["findings"] = []
        self.simulate(status=1)
        self.assertNotIn("private", json.dumps(self.cli("replay", "metaculus-1001")))


class Publish(CliHarness):
    def setUp(self):
        super().setUp()
        os.environ["METACALCULUS_API_KEY"] = "sk-secret"

    def events(self):
        return [
            e for e in self.cli("replay", "metaculus-1001")["events"] if e["event"] == "publish"
        ]

    def test_default_run_prints_forecast_and_sends_nothing(self):
        run = self.command("run", "1001")
        self.assertEqual([r.method for r in self.requests], ["GET"])
        self.assertTrue(
            run.stderr.endswith("Forecast 45% (adaptive) · not published (run with --publish)\n")
        )
        publication = json.loads(run.stdout)["publication"]
        self.assertEqual(
            {k: publication[k] for k in ("status", "strategy", "probability", "sent")},
            {"status": "not_requested", "strategy": "adaptive", "probability": 0.45, "sent": None},
        )

    def test_publishes_adaptive_clamped(self):
        self.responses["adaptive"]["probability"] = 1.0
        run = self.cli("run", "1001", "--publish")
        self.assertEqual(
            self.posts(), [[{"question": 2002, "source": "api", "probability_yes": 0.999}]]
        )
        self.assertEqual(run["publication"]["status"], "published")
        [event] = self.events()
        self.assertEqual((event["status"], event["sent"]), ("published", 0.999))
        self.assertNotIn("sk-secret", json.dumps(self.cli("replay", "metaculus-1001")))

    def test_single_strategy_publishes_single(self):
        self.cli("run", "1001", "--strategy", "single", "--publish")
        self.assertEqual(self.posts()[0][0]["probability_yes"], 0.65)

    def test_abstained_publishes_nothing(self):
        for task in ("research1", "research2"):
            self.responses[task]["findings"] = []
        publication = self.cli("run", "1001", "--publish")["publication"]
        self.assertEqual(self.posts(), [])
        self.assertEqual(
            (publication["status"], publication["reason"]),
            ("skipped", "adaptive forecast abstained"),
        )

    def test_paired_never_falls_back_to_single(self):
        self.responses["adaptive"]["reasons"][0]["citations"] = ["invented"]
        run = self.cli("run", "1001", "--publish", status=1)
        self.assertEqual(run["results"]["single"]["status"], "ok")
        self.assertEqual(self.posts(), [])
        self.assertEqual(run["publication"]["status"], "skipped")

    def test_closed_during_run_skips_publish(self):
        from datetime import UTC, datetime

        late = datetime(2030, 3, 2, tzinfo=UTC)
        with patch("forecastium.__main__.publish_time", lambda: late):
            run = self.cli("run", "1001", "--publish", status=1)
        self.assertEqual(self.posts(), [])
        self.assertEqual(run["publication"]["reason"], "question closed during the run")

    def test_closed_question_reason_wins_over_deadline_failure(self):
        from datetime import UTC, datetime

        # A real mid-run close also fails the branch with "Forecast deadline passed".
        self.responses["adaptive"]["reasons"][0]["citations"] = ["invented"]
        late = datetime(2030, 3, 2, tzinfo=UTC)
        with patch("forecastium.__main__.publish_time", lambda: late):
            run = self.cli("run", "1001", "--publish", status=1)
        self.assertEqual(self.posts(), [])
        self.assertEqual(run["publication"]["reason"], "question closed during the run")

    def test_publish_failure_keeps_forecast(self):
        self.submit_reply = httpx.Response(400, json={"detail": "sk-secret nope"})
        run = self.command("run", "1001", "--publish", status=1)
        publication = json.loads(run.stdout)["publication"]
        self.assertEqual(
            (publication["status"], publication["reason"]),
            ("failed", "Metaculus rejected the forecast (400)"),
        )
        self.assertIn("· publish failed: Metaculus rejected the forecast (400)", run.stderr)
        self.assertEqual(
            set(self.cli("replay", "metaculus-1001")["results"]), {"single", "adaptive"}
        )
        self.assertNotIn("sk-secret", run.stdout + run.stderr)
