"""Public-release configuration and client checks; no external calls are made."""

import asyncio
import contextlib
import io
import json
import logging
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from dianshi_rxndb.core import config as configuration
from dianshi_rxndb.processors.molecule import structure_resolver
from dianshi_rxndb.processors.text import reaction_extractor


ENVIRONMENT_KEYS = (
    "DIANSHI_LLM_MODEL", "DIANSHI_LLM_BASE_URL", "DIANSHI_LLM_API_KEY",
    "DIANSHI_OPSIN_JAR", "DIANSHI_IDT_DIR",
    "DEEPSEEK_BASE_URL", "DEEPSEEK_API_KEY",
)


class ReleaseConfigTests(unittest.TestCase):
    def setUp(self):
        self.environment = mock.patch.dict(os.environ)
        self.environment.start()
        self.addCleanup(self.environment.stop)
        for key in ENVIRONMENT_KEYS:
            os.environ.pop(key, None)
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)

    def write_config(self, value):
        path = self.root / "config.json"
        path.write_text(json.dumps(value), encoding="utf-8")
        return path

    def connection(self, settings, model=None):
        config = configuration.PipelineConfig(
            self.write_config({"distill": settings}), base_dir=self.root,
        )
        with mock.patch.object(reaction_extractor, "config", config):
            return reaction_extractor.get_deepseek_config(model)

    def test_defaults_have_no_private_connection_or_credentials(self):
        config = configuration.PipelineConfig(base_dir=self.root)
        self.assertEqual(config.get("distill.model"), "deepseek-v3-0324")
        self.assertFalse(config.get("distill.base_url"))
        self.assertFalse(config.get("distill.api_key"))
        self.assertEqual(config.get("distill.model_endpoints"), {})
        self.assertEqual(config.get("paths.idt_dir"), str(self.root / "data/idt_mapping"))

    def test_explicit_file_overrides_defaults(self):
        config = configuration.PipelineConfig(self.write_config({
            "distill": {"model": "configured-model", "max_concurrent": 3},
            "paths": {"opsin_jar": "tools/opsin.jar"},
        }), base_dir=self.root)
        self.assertEqual(config.get("distill.model"), "configured-model")
        self.assertEqual(config.get("distill.max_concurrent"), 3)
        self.assertEqual(config.get("paths.opsin_jar"), str(self.root / "tools/opsin.jar"))

    def test_environment_overrides_file_and_legacy_environment(self):
        os.environ.update({
            "DIANSHI_LLM_MODEL": "environment-model",
            "DIANSHI_LLM_BASE_URL": "https://environment.invalid/v1",
            "DIANSHI_LLM_API_KEY": "environment-test-key",
            "DIANSHI_OPSIN_JAR": "env-tools/opsin.jar",
            "DIANSHI_IDT_DIR": "env-data/idt",
            "DEEPSEEK_BASE_URL": "https://legacy.invalid/v1",
            "DEEPSEEK_API_KEY": "legacy-test-key",
        })
        config = configuration.PipelineConfig(self.write_config({
            "distill": {"model": "file-model", "base_url": "https://file.invalid/v1",
                        "api_key": "file-test-key"},
            "paths": {"opsin_jar": "file-tools/opsin.jar", "idt_dir": "file-data/idt"},
        }), base_dir=self.root)
        self.assertEqual(config.get("distill.model"), "environment-model")
        self.assertEqual(config.get("distill.base_url"), "https://environment.invalid/v1")
        self.assertEqual(config.get("distill.api_key"), "environment-test-key")
        self.assertEqual(config.get("paths.opsin_jar"), str(self.root / "env-tools/opsin.jar"))
        self.assertEqual(config.get("paths.idt_dir"), str(self.root / "env-data/idt"))

    def test_legacy_environment_remains_supported_above_file(self):
        os.environ.update({"DEEPSEEK_BASE_URL": "https://legacy.invalid/v1",
                           "DEEPSEEK_API_KEY": "legacy-test-key"})
        config = configuration.PipelineConfig(self.write_config({
            "distill": {"base_url": "https://file.invalid/v1", "api_key": "file-test-key"},
        }), base_dir=self.root)
        self.assertEqual(config.get("distill.base_url"), "https://legacy.invalid/v1")
        self.assertEqual(config.get("distill.api_key"), "legacy-test-key")

    def test_local_credentials_are_not_loaded_implicitly(self):
        (self.root / ".local_config.json").write_text(json.dumps({
            "distill": {"api_key": "must-not-be-loaded", "base_url": "https://local.invalid/v1"},
        }), encoding="utf-8")
        with mock.patch.object(configuration, "__file__", str(self.root / "src/dianshi_rxndb/core/config.py")):
            config = configuration.PipelineConfig(base_dir=self.root)
        self.assertFalse(config.get("distill.api_key"))
        self.assertFalse(config.get("distill.base_url"))

    def test_missing_explicit_configuration_is_reported(self):
        with self.assertRaisesRegex(FileNotFoundError, "Configuration file does not exist"):
            configuration.PipelineConfig(self.root / "missing.json")

    def test_non_object_configuration_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "JSON object"):
            configuration.PipelineConfig(self.write_config([]))

    def test_arbitrary_model_identifier_is_preserved(self):
        connection = self.connection({
            "model": "provider/custom-model.v2", "base_url": "https://provider.invalid/v1",
            "api_key": "test-key",
        })
        self.assertEqual(connection["model"], "provider/custom-model.v2")
        self.assertEqual(connection["base_url"], "https://provider.invalid/v1")
        self.assertFalse(connection["disable_proxy"])

    def test_per_model_maps_accept_literal_dots_and_explicit_model_override(self):
        connection = self.connection({
            "model_endpoints": {"provider/custom.v2": ["https://model.invalid/v1"]},
            "api_keys": {"provider/custom.v2": "test-key"},
        }, model="provider/custom.v2")
        self.assertEqual(connection["model"], "provider/custom.v2")
        self.assertEqual(connection["base_url"], "https://model.invalid/v1")
        self.assertEqual(connection["api_key"], "test-key")

    def test_missing_api_url_and_key_report_environment_settings(self):
        with self.assertRaisesRegex(ValueError, "DIANSHI_LLM_BASE_URL"):
            self.connection({})
        with self.assertRaisesRegex(ValueError, "DIANSHI_LLM_API_KEY"):
            self.connection({"base_url": "https://provider.invalid/v1"})

    def test_empty_model_identifier_is_rejected_by_shared_client_configuration(self):
        settings = {"base_url": "https://provider.invalid/v1", "api_key": "test-key"}
        for model in ("", "   "):
            with self.subTest(model=model), self.assertRaisesRegex(ValueError, "non-empty model"):
                self.connection(settings, model=model)

    def test_default_and_custom_models_reach_the_same_extraction_path(self):
        stage1 = self.root / "PATENT.json"
        stage1.write_text(json.dumps([
            {"title": "Example 1", "content": [{"content": ["Mix the materials and heat."]}]},
        ]), encoding="utf-8")
        for index, model in enumerate(("deepseek-v3-0324", "provider/custom-model.v2")):
            provider = SimpleNamespace(close=mock.AsyncMock())
            extract = mock.AsyncMock(return_value=[])
            with self.subTest(model=model), \
                    mock.patch.object(reaction_extractor, "create_deepseek_client", return_value=provider), \
                    mock.patch.object(reaction_extractor, "process_section_paragraph", extract), \
                    mock.patch.object(reaction_extractor, "print_token_summary"), \
                    mock.patch.object(reaction_extractor, "save_token_stats"), \
                    contextlib.redirect_stdout(io.StringIO()), \
                    mock.patch.object(reaction_extractor, "setup_logger", return_value=logging.getLogger("release-test")):
                output = asyncio.run(reaction_extractor.process_json(
                    stage1, self.root / f"run-{index}" / "stage2", model=model,
                    input_dir=self.root,
                ))
            extract.assert_awaited_once()
            self.assertEqual(extract.await_args.args[1], model)
            self.assertEqual(json.loads(output.read_text(encoding="utf-8")), [])
            provider.close.assert_awaited_once()

    def test_clients_verify_tls_without_opening_connections(self):
        connection = {"model": "custom-model", "base_url": "https://provider.invalid/v1",
                      "api_key": "test-key", "disable_proxy": False}
        for module, config_name, client_name in (
            (reaction_extractor, "get_deepseek_config", "create_deepseek_client"),
            (structure_resolver, "get_deepseek_config_for_iupac", "create_deepseek_client_for_iupac"),
        ):
            with self.subTest(module=module.__name__), \
                    mock.patch.object(module, config_name, return_value=connection), \
                    mock.patch.object(module.httpx, "AsyncClient") as transport, \
                    mock.patch.object(module.openai, "AsyncOpenAI") as provider:
                client = getattr(module, client_name)("custom-model")
                self.assertIs(client, provider.return_value)
                self.assertTrue(transport.call_args.kwargs["verify"])
                self.assertEqual(provider.call_args.kwargs["base_url"], connection["base_url"])
                self.assertEqual(provider.call_args.kwargs["api_key"], connection["api_key"])


if __name__ == "__main__":
    unittest.main()
