"""One chronological display for streaming and stored journal events."""

from datetime import datetime


def clean(value):
    return " ".join("".join(c if c.isprintable() else " " for c in value).split())


def probability(value):
    return f"{value * 100:.2f}".rstrip("0").rstrip(".") + "%"


class Trace:
    def __init__(self, write):
        self.write = write
        self.labels = {}
        self.control = None
        self.started = None

    def begin(self, metadata):
        self.labels.clear()
        self.control = None
        self.started = datetime.fromisoformat(metadata["started"])
        self.write(
            f"{metadata['strategy'].upper()} · {metadata['mode']} · {clean(metadata['question']['question'])}"
        )

    def event(self, event):
        elapsed = (datetime.fromisoformat(event["at"]) - self.started).total_seconds()
        label = f"{elapsed:6.1f}s"
        kind = event["event"]
        task = event.get("task")
        if kind == "start":
            role = event["role"]
            name = {
                "plan": "Planner",
                "draft": "Initial forecast",
                "critique": "Critic",
                "single": "Single-pass forecast",
                "adaptive": "Adaptive forecast",
                "followup": f"Follow-up research ({role})",
            }.get(task, f"{role.capitalize()} research ({task})")
            agent = " ".join(str(event[k]) for k in ("backend", "model", "effort") if event.get(k))
            self.labels[task] = f"{name} · {agent}"
            overlap = (
                " · parallel with " + ", ".join(k for k in self.labels if k != task)
                if len(self.labels) > 1
                else ""
            )
            self.write(f"{label}  → {self.labels[task]}{overlap}")
        elif kind in ("response", "failure"):
            output = event.get("output", {})
            detail = ""
            if output.get("probability") is not None:
                detail = " · " + probability(output["probability"])
            elif "findings" in output:
                count = len(output["findings"])
                detail = f" · {count} finding" + ("" if count == 1 else "s")
            elif "review" in output:
                detail = " · " + clean(output["review"])
            if kind == "failure":
                detail = " · " + clean(event["reason"])
            mark = "✓" if kind == "response" else "×"
            self.write(
                f"{label}  {mark} {self.labels.pop(task, task)} · {event['seconds']:.1f}s{detail}"
            )
        elif kind == "decision":
            action = event.get("action", "decision")
            if action in ("terminate", "abstain"):
                return  # The committed finish event carries the outcome and reason.
            title = action.replace("followup", "follow-up").replace("_", " ").capitalize()
            self.write(f"{label}  ◆ {title} · {clean(event['reason'])}")
            queries = [t["kind"] + " · " + t["query"] for t in event.get("requested_tasks", [])]
            queries.extend(event.get("queries", []))
            if event.get("followup"):
                queries.append(event["followup"])
            for query in queries:
                self.write(f"            • {clean(query)}")
        elif kind == "publish":
            value = event.get("probability")
            shown = "—" if value is None else probability(value)
            outcome = {
                "published": "published to Metaculus",
                "not_requested": "not published (run with --publish)",
                "skipped": f"not published: {event.get('reason')}",
                "failed": f"publish failed: {event.get('reason')}",
            }[event["status"]]
            self.write(f"Forecast {shown} ({event['strategy']}) · {outcome}")
        elif kind == "finish":
            name = event["strategy"]
            value = event.get("probability")
            status = event["status"] if value is None else probability(value)
            if name == "single":
                self.control = value
            elif value is not None and self.control is not None:
                status += f" ({(value - self.control) * 100:+.2f} pp vs single)"
            self.write(f"{label}  {name.upper()}  {status} · {clean(event.get('reason') or '')}")


def render_trace(run):
    lines = []
    trace = Trace(lines.append)
    trace.begin(run)
    for event in run["events"]:
        if event["event"] == "finish":
            result = run["results"][event["strategy"]]
            event = {**event, "probability": (result.get("forecast") or {}).get("probability")}
        trace.event(event)
    expected = 2 if run["strategy"] == "paired" else 1
    if len(run["results"]) < expected:
        lines.append("Incomplete run")
    return "\n".join(lines)
