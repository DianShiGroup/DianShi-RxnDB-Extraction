"""Check device-initialization order without invoking CUDA or chemical models."""

import os
import unittest
from types import SimpleNamespace
from unittest import mock

from dianshi_rxndb.processors.molecule import atom_mapping_processor as mapping


class ReleaseDeviceTests(unittest.TestCase):
    def test_cpu_hides_devices_before_mapper_without_gpu_cleanup(self):
        mapper = SimpleNamespace()

        def initialize(**kwargs):
            self.assertEqual(os.environ["CUDA_VISIBLE_DEVICES"], "")
            return mapper

        with mock.patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "0"}), \
                mock.patch.object(mapping, "clear_gpu_memory") as clear_gpu, \
                mock.patch.object(mapping, "BatchedMapper", side_effect=initialize) as constructor:
            processor = mapping.AtomMappingProcessor(batch_size=7, use_cpu=True)
            processor._initialize_mapper()
            clear_gpu.assert_not_called()
            constructor.assert_called_once_with(batch_size=7)
            self.assertIs(processor.rxn_mapper, mapper)

    def test_gpu_cleans_memory_and_preserves_device_visibility(self):
        mapper = SimpleNamespace()
        calls = []

        def cleanup():
            calls.append("cleanup")

        def initialize(**kwargs):
            self.assertEqual(calls, ["cleanup"])
            self.assertEqual(os.environ["CUDA_VISIBLE_DEVICES"], "0")
            return mapper

        with mock.patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "0"}), \
                mock.patch.object(mapping, "clear_gpu_memory", side_effect=cleanup) as clear_gpu, \
                mock.patch.object(mapping, "BatchedMapper", side_effect=initialize) as constructor:
            processor = mapping.AtomMappingProcessor(batch_size=7, use_cpu=False)
            processor._initialize_mapper()
            clear_gpu.assert_called_once_with()
            constructor.assert_called_once_with(batch_size=7)
            self.assertIs(processor.rxn_mapper, mapper)


if __name__ == "__main__":
    unittest.main()
