"""Test-only helpers. Recorded responses never ship in the package or reach the CLI."""

import json
from pathlib import Path

FIXTURES = Path(__file__).with_name("fixtures")


class Simulation:
    mode = "simulation"

    def __init__(self, responses):
        self.responses = responses

    async def invoke(self, task, agent, message, schema, metadata):
        if task not in self.responses:
            raise ValueError(f"No recorded response for {task}")
        return self.responses[task]


def post():
    return json.loads((FIXTURES / "metaculus_post.json").read_text())


def responses():
    return json.loads((FIXTURES / "responses.json").read_text())


def question():
    from forecastium.metaculus import to_target
    from forecastium.models import now

    return to_target(post(), now()).question
