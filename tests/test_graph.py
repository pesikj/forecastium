"""Regression checks for graph state isolation and ordered parallel evidence."""

import asyncio
import json
import unittest

from langsmith import tracing_context

from forecastium.journal import Journal
from forecastium.lab import Lab, Simulation
from forecastium.models import Config, Question
from tests.test_lab import EXAMPLES


class GraphTest(unittest.IsolatedAsyncioTestCase):
    async def test_control_is_committed_before_followup_starts(self):
        db = Journal(":memory:")
        self.addCleanup(db.close)
        question = Question.model_validate_json((EXAMPLES / "question.json").read_bytes())
        started = asyncio.Event()

        class Interrupted(Simulation):
            async def invoke(self, task, *args):
                if task == "followup":
                    started.set()
                    await asyncio.Future()
                return await super().invoke(task, *args)

        runner = Interrupted(json.loads((EXAMPLES / "responses.json").read_text()))
        experiment = asyncio.create_task(Lab(db, runner, question, Config(), "paired").run())
        await asyncio.wait_for(started.wait(), timeout=2)
        experiment.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await experiment
        run = db.read(question.id, trace=True)
        self.assertEqual(list(run["results"]), ["single"])
        events = run["events"]
        finish = next(i for i, e in enumerate(events) if e["event"] == "finish")
        followup = next(i for i, e in enumerate(events) if e.get("task") == "followup")
        self.assertLess(finish, followup)

    async def test_empty_plan_stops_both_strategies_before_research(self):
        db = Journal(":memory:")
        self.addCleanup(db.close)
        question = Question.model_validate_json((EXAMPLES / "question.json").read_bytes())
        runner = Simulation({"plan": {"reason": "Ambiguous criteria", "tasks": []}})
        run = await Lab(db, runner, question, Config(), "paired").run()
        self.assertEqual(
            {name: result["status"] for name, result in run["results"].items()},
            {"single": "abstained", "adaptive": "abstained"},
        )
        self.assertEqual(db.report()["questions"][0]["assignments"], 1)

    async def test_one_graph_handles_independent_concurrent_runs(self):
        from forecastium.execution import AgentExecutor
        from forecastium.models import ForecastState
        from forecastium.strategies import build_graph

        graph = build_graph()
        db = Journal(":memory:")
        self.addCleanup(db.close)
        question = Question.model_validate_json((EXAMPLES / "question.json").read_bytes())

        async def run(name, strategy):
            state = ForecastState(
                question=question.model_copy(update={"id": name}),
                config=Config(),
                strategy=strategy,
            )
            data = json.loads((EXAMPLES / "responses.json").read_text())
            data["research1"]["findings"][0]["claim"] = name
            runner = Simulation(data)
            db.start(state.question, state.config, strategy, runner.mode)
            with tracing_context(enabled=False):
                output = await graph.ainvoke(state, context=AgentExecutor(db, runner))
            self.assertEqual(state.results, {})
            self.assertEqual(state.evidence, {})
            return ForecastState.model_validate(output)

        paired, single = await asyncio.gather(run("first", "paired"), run("second", "single"))
        self.assertEqual(paired.evidence["research1.1"].claim, "first")
        self.assertEqual(single.evidence["research1.1"].claim, "second")
        self.assertIn("followup.1", paired.evidence)
        self.assertNotIn("followup.1", single.evidence)
        self.assertEqual(set(single.results), {"single"})
        self.assertEqual(paired.results["adaptive"].forecast.probability, 0.45)
        self.assertEqual(ForecastState.model_validate_json(paired.model_dump_json()), paired)

    async def test_fast_second_worker_cannot_renumber_sources(self):
        second = asyncio.Event()

        class Reversed(Simulation):
            async def invoke(self, task, *args):
                if task == "research1":
                    await second.wait()
                elif task == "research2":
                    second.set()
                return await super().invoke(task, *args)

        db = Journal(":memory:")
        self.addCleanup(db.close)
        q = Question.model_validate_json((EXAMPLES / "question.json").read_bytes())
        runner = Reversed(json.loads((EXAMPLES / "responses.json").read_text()))
        run = await Lab(db, runner, q, Config(timeout_seconds=2), "paired").run()
        sources = run["results"]["adaptive"]["sources"]
        self.assertEqual(sources["research2.1"]["source_id"], "source2")
        self.assertEqual(sources["followup.1"]["source_id"], "source3")
        self.assertEqual(run["results"]["single"]["sources"]["research1.1"]["source_id"], "source1")
