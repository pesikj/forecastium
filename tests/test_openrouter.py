"""OpenRouter backend: key loading, payloads and HTTP handling without the network."""

import tempfile
import unittest
from pathlib import Path


class KeyLoading(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / ".env"

    def key(self, environ, text=None):
        from forecastium.openrouter import api_key

        if text is not None:
            self.path.write_text(text)
        return api_key(environ, self.path)

    def test_environment_wins_over_file(self):
        self.assertEqual(
            self.key({"OPENROUTER_API_KEY": "env"}, "OPENROUTER_API_KEY=file\n"), "env"
        )

    def test_empty_environment_value_falls_back_to_file(self):
        self.assertEqual(self.key({"OPENROUTER_API_KEY": ""}, "OPENROUTER_API_KEY=file\n"), "file")

    def test_env_file_variants(self):
        for text in (
            "# comment\n\nOPENROUTER_API_KEY=sk-1\n",
            'export OPENROUTER_API_KEY="sk-1"\n',
            "OPENROUTER_API_KEY = 'sk-1'\n",
            "OTHER=x\nOPENROUTER_API_KEY=sk-1",
        ):
            with self.subTest(text=text):
                self.assertEqual(self.key({}, text), "sk-1")

    def test_missing_key_raises(self):
        with self.assertRaisesRegex(ValueError, "^OPENROUTER_API_KEY not set$"):
            self.key({})
        with self.assertRaisesRegex(ValueError, "^OPENROUTER_API_KEY not set$"):
            self.key({}, "OPENROUTER_API_KEY=\n")
