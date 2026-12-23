"""LangGraph routing for single, adaptive and paired experiments."""

from langgraph.graph import END, START, StateGraph
from langgraph.types import Send

from . import nodes
from .execution import AgentExecutor
from .models import ForecastState, ResearchJob, Task

RESEARCH_NODES = {
    "history": "historical_research",
    "current": "current_research",
    "verify": "verification_research",
}


def assign(state: ForecastState, name: str, task: Task) -> Send:
    job = ResearchJob(question=state.question, config=state.config, name=name, task=task)
    return Send("followup_research" if name == "followup" else RESEARCH_NODES[task.kind], job)


def dispatch(state: ForecastState):
    if state.results:
        return END
    return [
        assign(state, f"research{i}", task)
        for i, task in enumerate(state.decisions[-1].requested_tasks, 1)
    ]


def adaptive_destination(state: ForecastState):
    if state.decisions[-1].action == "request_followup":
        return assign(state, "followup", state.decisions[-1].requested_tasks[0])
    if state.decisions[-1].action == "reuse_forecast":
        return "reuse"
    return "adaptive"


def after_review(state: ForecastState):
    if state.results:
        return END
    return "assess_gap" if state.strategy == "adaptive" else "single"


def build_graph():
    graph = StateGraph(ForecastState, context_schema=AgentExecutor)
    graph.add_node("plan", nodes.plan)
    for name in RESEARCH_NODES.values():
        graph.add_node(name, nodes.research)
        graph.add_edge(name, "aggregate_evidence")
    graph.add_node("aggregate_evidence", nodes.aggregate)
    graph.add_node("followup_research", nodes.research)
    graph.add_node("update_evidence", nodes.aggregate)
    graph.add_node("draft", nodes.draft)
    graph.add_node("critique", nodes.critique)
    graph.add_node("single", nodes.single)
    graph.add_node("assess_gap", nodes.assess_gap)
    graph.add_node("adaptive", nodes.adaptive)
    graph.add_node("reuse", nodes.reuse)

    graph.add_edge(START, "plan")
    graph.add_conditional_edges("plan", dispatch, [*RESEARCH_NODES.values(), END])
    graph.add_edge("aggregate_evidence", "draft")
    graph.add_edge("followup_research", "update_evidence")
    graph.add_conditional_edges("update_evidence", adaptive_destination, ["adaptive", "reuse"])
    graph.add_conditional_edges(
        "draft", lambda state: END if state.results else "critique", ["critique", END]
    )
    graph.add_conditional_edges("critique", after_review, ["single", "assess_gap", END])
    graph.add_conditional_edges(
        "single",
        lambda state: "assess_gap" if state.strategy == "paired" else END,
        ["assess_gap", END],
    )
    graph.add_conditional_edges(
        "assess_gap", adaptive_destination, ["followup_research", "adaptive", "reuse"]
    )
    graph.add_edge("adaptive", END)
    graph.add_edge("reuse", END)
    return graph.compile(name="forecastium")
