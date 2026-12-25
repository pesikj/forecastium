"""Shared .env key loading."""

import tempfile
import unittest
from pathlib import Path


class Lookup(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / ".env"
        self.missing = Path(tmp.name) / "missing.env"

    def test_lookup_prefers_environment(self):
        from forecastium.env import lookup

        self.path.write_text("METACALCULUS_API_KEY=file\n")
        env = {"METACALCULUS_API_KEY": "env"}
        self.assertEqual(lookup("METACALCULUS_API_KEY", env, self.path), "env")
        self.assertEqual(lookup("METACALCULUS_API_KEY", {}, self.path), "file")

    def test_lookup_missing_is_none(self):
        from forecastium.env import lookup

        self.assertIsNone(lookup("X", {}, self.missing))
        self.assertIsNone(lookup("X", {"X": ""}, self.missing))

    def test_secret_names_the_variable(self):
        from forecastium.env import secret

        with self.assertRaisesRegex(ValueError, "^METACALCULUS_API_KEY not set$"):
            secret("METACALCULUS_API_KEY", {}, self.missing)
