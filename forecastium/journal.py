"""One prospective run per question. Resolution changes are append-only."""

import json
import sqlite3
from datetime import datetime
from hashlib import sha256
from pathlib import Path
from statistics import mean

from .models import branches, now


def version():
    digest = sha256()
    root = Path(__file__).parent
    for path in sorted([*root.glob("*.py"), *root.glob("prompts/*.md")]):
        digest.update(path.relative_to(root).as_posix().encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


class Journal:
    def __init__(self, path, progress=None):
        self.progress = progress
        self.db = sqlite3.connect(path)
        self.db.executescript("""
        CREATE TABLE IF NOT EXISTS runs (
            id TEXT PRIMARY KEY, metadata TEXT NOT NULL, results TEXT NOT NULL DEFAULT '{}'
        );
        CREATE TABLE IF NOT EXISTS events (
            seq INTEGER PRIMARY KEY, id TEXT NOT NULL, data TEXT NOT NULL
        );
        CREATE INDEX IF NOT EXISTS by_run ON events(id, seq);
        CREATE TABLE IF NOT EXISTS resolutions (
            seq INTEGER PRIMARY KEY, id TEXT NOT NULL, data TEXT NOT NULL
        );
        """)

    def close(self):
        self.db.close()

    def start(self, question, config, strategy, mode):
        metadata = {
            "question": question.model_dump(mode="json"),
            "config": config.model_dump(mode="json"),
            "strategy": strategy,
            "mode": mode,
            "version": version(),
            "started": now().isoformat(),
        }
        with self.db:
            self.db.execute("BEGIN IMMEDIATE")
            row = self.db.execute("SELECT metadata FROM runs LIMIT 1").fetchone()
            if row and json.loads(row[0])["mode"] != mode:
                raise ValueError("Use separate databases for simulations and live runs")
            try:
                self.db.execute(
                    "INSERT INTO runs(id,metadata) VALUES(?,?)", (question.id, json.dumps(metadata))
                )
            except sqlite3.IntegrityError as e:
                raise ValueError(
                    f"{question.id} already attempted. Use replay to inspect it"
                ) from e

        if self.progress:
            self.progress.begin(metadata)

    def event(self, qid, event, **data):
        entry = dict(at=now().isoformat(), event=event, **data)
        with self.db:
            self.db.execute("INSERT INTO events(id,data) VALUES(?,?)", (qid, json.dumps(entry)))

        if self.progress:
            self.progress.event(entry)

    def save(self, qid, results):
        """Publish results and their finish events together, once per strategy."""
        finished = []
        with self.db:
            self.db.execute("BEGIN IMMEDIATE")
            row = self.db.execute("SELECT results FROM runs WHERE id=?", (qid,)).fetchone()
            if not row:
                raise ValueError(f"Unknown question {qid}")
            saved = json.loads(row[0])
            for name, result in results.items():
                if name in saved:
                    continue
                saved[name] = result
                event = {
                    "at": now().isoformat(),
                    "event": "finish",
                    "strategy": name,
                    "status": result["status"],
                    "reason": result.get("reason"),
                    "probability": (result.get("forecast") or {}).get("probability"),
                }
                finished.append(event)
                self.db.execute("INSERT INTO events(id,data) VALUES(?,?)", (qid, json.dumps(event)))
            self.db.execute("UPDATE runs SET results=? WHERE id=?", (json.dumps(saved), qid))

        if self.progress:
            for event in finished:
                self.progress.event(event)

    def resolve(self, qid, resolution):
        run = self.read(qid)
        if set(run["results"]) != set(branches(run["strategy"])):
            raise ValueError("Cannot resolve an unfinished run")
        if resolution.at > now():
            raise ValueError("Resolution time is in the future")
        if resolution.at < max(datetime.fromisoformat(r["at"]) for r in run["results"].values()):
            raise ValueError("Outcome was known before this forecast")
        entry = dict(recorded=now().isoformat(), **resolution.model_dump(mode="json"))
        with self.db:
            self.db.execute(
                "INSERT INTO resolutions(id,data) VALUES(?,?)", (qid, json.dumps(entry))
            )
        return entry

    def read(self, qid, *, trace=False):
        row = self.db.execute("SELECT metadata,results FROM runs WHERE id=?", (qid,)).fetchone()
        if not row:
            raise ValueError(f"Unknown question {qid}")
        run = dict(**json.loads(row[0]), results=json.loads(row[1]))
        run["resolutions"] = [
            json.loads(data)
            for (data,) in self.db.execute(
                "SELECT data FROM resolutions WHERE id=? ORDER BY seq", (qid,)
            )
        ]
        if trace:
            run["events"] = [
                json.loads(data)
                for (data,) in self.db.execute(
                    "SELECT data FROM events WHERE id=? ORDER BY seq", (qid,)
                )
            ]
        return run

    def report(self):
        return compare(
            [
                self.read(qid, trace=True)
                for (qid,) in self.db.execute("SELECT id FROM runs ORDER BY rowid")
            ]
        )


def attributed(usage, name):
    """What would this strategy have used alone, including any reused final answer?"""
    tasks = {e["task"] for e in usage}
    exclude = (
        {"adaptive", "followup"}
        if name == "single"
        else ({"single"} if "adaptive" in tasks else set())
    )
    return [e for e in usage if e["task"] not in exclude]


def compare(runs):
    strategies, unmatched, deltas, questions = {}, [], [], []
    followups = changes = 0
    for run in runs:
        qid = run["question"]["id"]
        outcome = run["resolutions"][-1]["outcome"] if run["resolutions"] else None
        scores, probabilities = {}, {}
        usage = [e for e in run["events"] if e["event"] in ("response", "failure")]
        attempted = any(e["task"] == "followup" for e in usage)
        followups += int(attempted)
        for name in branches(run["strategy"]):
            s = strategies.setdefault(
                name,
                {
                    "attempts": 0,
                    "forecasts": 0,
                    "failures": 0,
                    "abstentions": 0,
                    "losses": [],
                    "assignments": 0,
                    "worker_seconds": 0.0,
                },
            )
            s["attempts"] += 1
            work = attributed(usage, name)
            s["assignments"] += len(work)
            s["worker_seconds"] += sum(e["seconds"] for e in work)
            r = run["results"].get(name, {})
            if r.get("status") == "ok":
                s["forecasts"] += 1
                p = probabilities[name] = r["forecast"]["probability"]
                if outcome in ("yes", "no"):
                    scores[name] = (p - int(outcome == "yes")) ** 2
                    s["losses"].append(scores[name])
            elif r.get("status") == "abstained":
                s["abstentions"] += 1
            else:
                s["failures"] += 1
        if len(scores) == 2:
            deltas.append(scores["adaptive"] - scores["single"])
        elif len(scores) == 1 and run["strategy"] == "paired":
            unmatched.append(qid)
        if (
            attempted
            and len(probabilities) == 2
            and probabilities["adaptive"] != probabilities["single"]
        ):
            changes += 1
        elapsed = (
            (
                datetime.fromisoformat(run["events"][-1]["at"])
                - datetime.fromisoformat(run["started"])
            ).total_seconds()
            if run["events"]
            else None
        )
        questions.append(
            {
                "id": qid,
                "outcome": outcome,
                "probabilities": probabilities,
                "brier": scores,
                "elapsed_seconds": elapsed,
                "assignments": len(usage),
                "cli_invocations": sum(e.get("launched", False) for e in usage),
                "usage": [{"task": e["task"], "usage": e.get("usage")} for e in usage],
            }
        )
    for stats in strategies.values():
        losses = stats.pop("losses")
        stats.update(
            scored=len(losses),
            mean_brier=mean(losses) if losses else None,
            coverage=stats["forecasts"] / stats["attempts"],
        )
    return {
        "mode": runs[0]["mode"] if runs else None,
        "strategies": strategies,
        "questions": questions,
        "paired_count": len(deltas),
        "mean_delta": mean(deltas) if deltas else None,
        "unmatched": unmatched,
        "followups": followups,
        "changes": changes,
    }
