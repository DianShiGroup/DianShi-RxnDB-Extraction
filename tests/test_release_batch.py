"""Check portable batch inputs and CPU/GPU submission without a scheduler."""

import csv
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from src.core import ablation_batch


class ReleaseBatchTests(unittest.TestCase):
    def test_manifest_accepts_an_arbitrary_nonempty_collection(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            patent = root / "PATENT"
            patent.mkdir()
            (patent / "PATENT.txt").write_text("PATN\n", encoding="utf-8")
            manifest = root / "patents.csv"
            with manifest.open("w", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(stream, fieldnames=["patent_id", "source_file"])
                writer.writeheader()
                writer.writerow({"patent_id": "PATENT", "source_file": "PATENT.txt"})
            rows = ablation_batch.load_patents(manifest, root)
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["patent_id"], "PATENT")

    def _submission_commands(self, root, gpus, partition):
        patent = root / "PATENT"
        patent.mkdir()
        (patent / "PATENT.txt").write_text("PATN\n", encoding="utf-8")
        rows = [{"patent_id": "PATENT", "source_file": "PATENT.txt"}]
        options = {"input_root": str(root), "output_root": str(root / "output"),
                   "experiment": "B0", "python": "python"}
        with patch.object(ablation_batch, "launch_fingerprint", return_value="test"), \
             patch.object(ablation_batch, "missing_indices", return_value=[0]), \
             patch.object(ablation_batch.subprocess, "run",
                          return_value=SimpleNamespace(stdout="12345\n")) as submit:
            self.assertEqual(ablation_batch.submit_slurm(
                rows, ["B0"], options, 2, partition, gpus), 0)
        return [call.args[0] for call in submit.call_args_list]

    def test_cpu_submission_uses_the_clusters_default_partition_without_gpus(self):
        with tempfile.TemporaryDirectory() as directory:
            commands = self._submission_commands(Path(directory), 0, None)
        self.assertEqual(len(commands), 2)
        for command in commands:
            self.assertNotIn("--gres", command)
            self.assertNotIn("--partition", command)

    def test_gpu_submission_requests_only_explicit_resources(self):
        with tempfile.TemporaryDirectory() as directory:
            commands = self._submission_commands(Path(directory), 2, "example-gpu")
        self.assertEqual(commands[0][commands[0].index("--gres") + 1], "gpu:2")
        self.assertNotIn("--gres", commands[1])
        for command in commands:
            self.assertEqual(command[command.index("--partition") + 1], "example-gpu")


if __name__ == "__main__":
    unittest.main()
