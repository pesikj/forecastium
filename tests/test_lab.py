import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


class LabTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.db = self.root / "test.sqlite"
        self.question = json.loads((EXAMPLES / "question.json").read_text())
        self.responses = json.loads((EXAMPLES / "responses.json").read_text())

    def command(self, *args, status=0):
        proc = subprocess.run(
            [sys.executable, "-m", "forecastium", "--db", self.db, *args],
            check=False,
            text=True,
            capture_output=True,
            timeout=10,
        )
        self.assertEqual(proc.returncode, status, proc.stderr + proc.stdout)
        return proc

    def cli(self, *args, status=0):
        proc = self.command(*args, status=status)
        return json.loads(proc.stdout if proc.stdout else proc.stderr)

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

    def test_graph_shows_specialist_routes_without_opening_database(self):
        diagram = self.command("graph").stdout
        self.assertFalse(self.db.exists())
        for role in ("historical", "current", "verification"):
            self.assertIn(f"{role}_research --> aggregate_evidence", diagram)
        self.assertIn("followup_research --> update_evidence", diagram)

    def test_progress_matches_stored_trace_and_preserves_json(self):
        run = self.command(
            "run", EXAMPLES / "question.json", "--responses", EXAMPLES / "responses.json"
        )
        qid = json.loads(run.stdout)["question"]["id"]
        self.assertEqual(self.command("trace", qid).stdout, run.stderr)
        self.assertIn("45% (-20.00 pp vs single)", run.stderr)
        events = self.cli("replay", qid)["events"]
        request = next(e for e in events if e.get("action") == "request_followup")
        self.assertEqual(request["requested_tasks"], [self.responses["critique"]["followup"]])

    def test_quiet_still_records_followup(self):
        run = self.command(
            "run", EXAMPLES / "question.json", "--responses", EXAMPLES / "responses.json", "--quiet"
        )
        self.assertEqual(run.stderr, "")
        self.assertIn("Follow-up research", self.command("trace", "transit-demo").stdout)

    def simulate(self, *args, status=0):
        q, r = self.root / "q.json", self.root / "r.json"
        q.write_text(json.dumps(self.question))
        r.write_text(json.dumps(self.responses))
        return self.cli("run", q, "--responses", r, *args, status=status)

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
        trace = self.cli("replay", "transit-demo")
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
            self.cli("resolve", "transit-demo", outcome, "--source", "test bulletin")
            report = self.cli("report")
            if delta is not None:
                self.assertAlmostEqual(report["mean_delta"], delta)
                self.assertEqual(report["paired_count"], 1)
            else:
                self.assertIsNone(report["mean_delta"])
                self.assertEqual(report["paired_count"], 0)
        trace = self.cli("replay", "transit-demo")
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
        self.cli("resolve", "transit-demo", "yes", "--source", "test")
        report = self.cli("report")
        self.assertEqual(report["unmatched"], ["transit-demo"])
        self.assertEqual(report["strategies"]["adaptive"]["failures"], 1)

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
        self.question["deadline"] = "2020-03-01T00:00:00Z"
        self.assertIn("error", self.simulate(status=2))
        self.question["deadline"] = "2030-03-01T00:00:00"
        self.assertIn("error", self.simulate(status=2))
        self.question["deadline"] += "Z"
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
        self.cli("resolve", "transit-demo", "ambiguous", "--source", "no data")
        report = self.cli("report")
        self.assertIsNone(report["mean_delta"])
        self.assertEqual(report["strategies"]["single"]["scored"], 0)
        self.assertIn(
            "before",
            self.cli(
                "resolve",
                "transit-demo",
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
        self.question["id"] = "other"
        path = self.root / "live.json"
        path.write_text(json.dumps(self.question))
        self.assertIn("separate", self.cli("run", path, "--live", status=2)["error"])

    def test_incomplete_paired_run_cannot_be_resolved_mid_forecast(self):
        from forecastium.journal import Journal
        from forecastium.models import Config, Question, Resolution, now

        journal = Journal(self.db)
        self.addCleanup(journal.close)
        q = Question.model_validate(self.question)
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
        trace = self.cli("replay", "transit-demo")
        starts = [e["task"] for e in trace["events"] if e["event"] == "start"]
        self.assertNotIn("research2", starts)
        self.assertEqual(self.cli("report")["questions"][0]["assignments"], 5)

    def test_signed_source_urls_are_rejected_before_storage(self):
        self.responses["research2"]["findings"][0]["url"] = "https://example.org/a?token=private"
        self.responses["research1"]["findings"] = []
        self.simulate(status=1)
        self.assertNotIn("private", json.dumps(self.cli("replay", "transit-demo")))
