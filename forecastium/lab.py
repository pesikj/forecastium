"""Start one experiment and commit each strategy result as it becomes available."""

from langsmith import tracing_context

from .execution import AgentExecutor, Simulation
from .models import ForecastState, now
from .strategies import build_graph

__all__ = ["Lab", "Simulation"]


class Lab:
    def __init__(self, journal, runner, question, config, strategy):
        self.executor = AgentExecutor(journal, runner)
        self.initial = ForecastState(question=question, config=config, strategy=strategy)

    async def run(self):
        state = self.initial
        if state.question.deadline <= now():
            raise ValueError("Forecast deadline has passed")
        journal = self.executor.journal
        graph = build_graph()
        journal.start(state.question, state.config, state.strategy, self.executor.runner.mode)
        with tracing_context(enabled=False):
            async for update in graph.astream(
                state, context=self.executor, config={"max_concurrency": 2}, stream_mode="updates"
            ):
                for changes in update.values():
                    if not changes:
                        continue
                    for decision in changes.get("decisions", []):
                        journal.event(
                            state.question.id, "decision", **decision.model_dump(mode="json")
                        )
                    if "results" in changes:
                        journal.save(
                            state.question.id,
                            {
                                name: result.model_dump(mode="json")
                                for name, result in changes["results"].items()
                            },
                        )
        return journal.read(state.question.id)
