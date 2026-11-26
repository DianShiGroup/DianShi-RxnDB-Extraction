"""Verify user configuration and direct-file parsing without external requests."""

import contextlib
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest import mock

from dianshi_rxndb import cli
from dianshi_rxndb.core.pipeline import ReactionExtractionPipeline
from dianshi_rxndb.paths import REPO_ROOT


class CommandLineTests(unittest.TestCase):
    def test_dotenv_preserves_shell_values_and_literal_keys(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / ".env").write_text(
                "DIANSHI_LLM_MODEL=file-model\n"
                "DIANSHI_LLM_API_KEY='literal-${HOME}-key'\n", encoding="utf-8")
            with mock.patch.object(cli, "REPO_ROOT", root), \
                    mock.patch.dict(os.environ, {"DIANSHI_LLM_MODEL": "shell-model"}, clear=True):
                cli.load_environment()
                self.assertEqual(os.environ["DIANSHI_LLM_MODEL"], "shell-model")
                self.assertEqual(os.environ["DIANSHI_LLM_API_KEY"], "literal-${HOME}-key")

    def test_parser_check_does_not_require_model_credentials(self):
        with mock.patch.dict(os.environ, {}, clear=True), \
                mock.patch.object(cli, "load_environment"), \
                mock.patch("sys.argv", ["dianshi-check", "--parsing-only"]), \
                contextlib.redirect_stdout(io.StringIO()) as output:
            self.assertEqual(cli.check(), 0)
        self.assertIn("Local checks passed", output.getvalue())

    def test_full_check_reports_missing_configuration_without_printing_key(self):
        key = "private-test-key-never-print"
        with mock.patch.dict(os.environ, {"DIANSHI_LLM_API_KEY": key}, clear=True), \
                mock.patch.object(cli, "load_environment"), \
                mock.patch("sys.argv", ["dianshi-check"]), \
                contextlib.redirect_stdout(io.StringIO()) as output:
            self.assertEqual(cli.check(), 1)
        self.assertIn("[FAIL] DIANSHI_LLM_BASE_URL", output.getvalue())
        self.assertNotIn(key, output.getvalue())

    def test_direct_file_parses_outside_a_matching_directory(self):
        source = REPO_ROOT / "examples/patents/DEMO/DEMO.txt"
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            patent = root / "EXPLICIT.txt"
            patent.write_bytes(source.read_bytes())
            pipeline = ReactionExtractionPipeline(patent, root / "results", cache_dir=root / "cache")
            final = pipeline.process(1, 1)
            self.assertEqual(pipeline.source, patent)
            self.assertEqual(pipeline.input_dir, root)
            self.assertEqual(len(json.loads(final.read_text())), 2)


if __name__ == "__main__":
    unittest.main()
