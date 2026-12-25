"""Local command-line entry point. Run and replay commands emit JSON."""

import argparse
import asyncio
import json
import sqlite3
import sys
from contextlib import closing
from pathlib import Path

from . import env, metaculus
from .journal import Journal
from .models import Config, Resolution, now
from .trace import Trace, render_trace

# Replaced in tests. Production always talks to the real Metaculus API and the real agents.
METACULUS_TRANSPORT = None
CLOSED = "question closed during the run"


def publish_time():
    return now()


def make_runner():
    from .agents import LocalAgents

    return LocalAgents()


def parser():
    root = argparse.ArgumentParser(prog="forecastium")
    root.add_argument("--db", type=Path, default=Path("forecastium.sqlite"))
    commands = root.add_subparsers(dest="action", required=True)
    run = commands.add_parser("run", help="Forecast one binary Metaculus question")
    run.add_argument("question", help="Metaculus question URL or post number")
    run.add_argument("--config", type=Path)
    run.add_argument("--strategy", choices=["paired", "single", "adaptive"], default="paired")
    run.add_argument("--quiet", action="store_true", help="Hide progress on stderr")
    commands.add_parser("graph", help="Print the compiled workflow as Mermaid")
    trace = commands.add_parser("trace", help="Show the recorded execution path")
    trace.add_argument("id")
    run.add_argument("--publish", action="store_true", help="Submit the forecast to Metaculus")
    replay = commands.add_parser("replay", help="Read the stored trace offline")
    replay.add_argument("id")
    resolve = commands.add_parser("resolve", help="Record or correct a resolution")
    resolve.add_argument("id")
    resolve.add_argument("outcome", choices=["yes", "no", "ambiguous", "annulled"])
    resolve.add_argument("--source", required=True)
    resolve.add_argument("--at", help="ISO timestamp with time zone, defaults to now")
    commands.add_parser("report", help="Compare scores, coverage and usage")
    return root


def load_config(path):
    import yaml

    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as e:
        raise ValueError(f"Invalid YAML in {path}") from e
    if not isinstance(data, dict):
        raise ValueError("Expected a YAML mapping of roles in the configuration")  # noqa: TRY004
    return Config.model_validate(data)


def execute(args, journal):
    if args.action == "report":
        return journal.report()
    if args.action == "replay":
        return journal.read(args.id, trace=True)
    if args.action == "resolve":
        when = {"at": args.at} if args.at else {}
        return journal.resolve(
            args.id, Resolution(outcome=args.outcome, source=args.source, **when)
        )
    return asyncio.run(run_question(args, journal))


async def run_question(args, journal):
    from .lab import Lab

    number = metaculus.post_id(args.question)
    config = load_config(args.config) if args.config else Config()
    # Check the key before anything costs money.
    key = env.secret(metaculus.KEY) if args.publish else env.lookup(metaculus.KEY)
    post = await metaculus.fetch(number, key, transport=METACULUS_TRANSPORT)
    target = metaculus.to_target(post, now())
    run = await Lab(journal, make_runner(), target.question, config, args.strategy).run()
    publication = await publish(
        target, args.strategy, run["results"], key if args.publish else None
    )
    journal.event(target.question.id, "publish", **publication)
    return {**run, "publication": publication}


async def publish(target, strategy, results, key):
    """Send the adaptive forecast, or the only one a single-strategy run makes. Key None: don't."""
    name = "single" if strategy == "single" else "adaptive"
    result = results.get(name) or {}
    value = (result.get("forecast") or {}).get("probability")
    publication = {
        "status": "skipped",
        "strategy": name,
        "probability": value,
        "sent": None,
        "question_id": target.question_id,
        "reason": None,
    }
    # A mid-run close also fails the branch, so name the cause before the status.
    if key is not None and publish_time() >= target.question.deadline:
        return {**publication, "reason": CLOSED}
    if result.get("status") != "ok" or value is None:
        return {**publication, "reason": f"{name} forecast {result.get('status', 'missing')}"}
    if key is None:
        return {**publication, "status": "not_requested"}
    try:
        sent = await metaculus.submit(target.question_id, value, key, transport=METACULUS_TRANSPORT)
    except ValueError as e:
        return {**publication, "status": "failed", "reason": str(e)}
    return {**publication, "status": "published", "sent": sent}


def main(argv=None):
    args = parser().parse_args(argv)
    try:
        if args.action == "graph":
            from .strategies import build_graph

            print(build_graph().get_graph().draw_mermaid())
            return 0
        progress = None
        if args.action == "run" and not args.quiet:
            progress = Trace(lambda line: print(line, file=sys.stderr, flush=True))
        with closing(Journal(args.db, progress)) as journal:
            if args.action == "trace":
                print(render_trace(journal.read(args.id, trace=True)))
                return 0
            output = execute(args, journal)
    except (OSError, ValueError, sqlite3.Error) as e:
        print(json.dumps({"error": str(e)}), file=sys.stderr)
        return 2
    print(json.dumps(output, indent=2, ensure_ascii=False))
    if args.action == "run" and any(r["status"] == "failed" for r in output["results"].values()):
        return 1
    publication = output.get("publication", {}) if args.action == "run" else {}
    if publication.get("status") == "failed" or publication.get("reason") == CLOSED:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
