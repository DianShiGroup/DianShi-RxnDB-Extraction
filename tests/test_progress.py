import tempfile
import unittest
import importlib.util
import os
from pathlib import Path
from unittest.mock import patch

from src.utils.artifact_cache import DiskCache, digest, write_json

spec = importlib.util.spec_from_file_location('patent_progress', Path(__file__).resolve().parents[1] / 'scripts/show_progress.py')
progress = importlib.util.module_from_spec(spec)
spec.loader.exec_module(progress)
format_progress, stage2_progress = progress.format_progress, progress.stage2_progress


class ProgressTests(unittest.TestCase):
    def test_worker_arguments_preserve_spaces_and_literal_quotes(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            proc = root / 'proc'
            proc.mkdir()
            output = root / 'output'
            processed = output / "patent's unfinished quote/processed"
            config = str(root / 'config with spaces.json')
            commands = {
                '100': ['bash', '-c', "echo 'unterminated"],
                '101': ['python', '-u', '-m', 'src.core.molecule_extraction_pipeline',
                        'input', '--output_dir', str(processed), '--config', config,
                        '--no-legacy-reuse'],
            }
            for pid, args in commands.items():
                (proc / pid).mkdir()
                (proc / pid / 'cmdline').write_bytes(b'\0'.join(os.fsencode(arg) for arg in args) + b'\0')
            workers = progress.active_workers(output, proc)
            self.assertEqual(workers, [{'pid': 101, 'processed': processed.resolve(),
                                       'config': config, 'allow_legacy': False}])

    def test_worker_scan_skips_exited_incomplete_and_other_output_processes(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            proc = root / 'proc'
            proc.mkdir()
            output = root / 'output'
            prefix = ['python', '-m', 'src.core.molecule_extraction_pipeline']
            commands = {
                '100': ['python', '-m'],
                '101': prefix + ['input', '--output_dir'],
                '102': prefix + ['input', '--output_dir', str(output / 'PATENT/processed'), '--config'],
                '103': prefix + ['input', '--output_dir', str(root / 'output-other/PATENT/processed')],
                '104': prefix + ['input', '--output_dir', str(output / 'PATENT/processed')],
            }
            (proc / '99').mkdir()  # Process exited before cmdline could be read.
            (proc / 'self').mkdir()
            for pid, args in commands.items():
                (proc / pid).mkdir()
                (proc / pid / 'cmdline').write_bytes(b'\0'.join(os.fsencode(arg) for arg in args) + b'\0')
            workers = progress.active_workers(output, proc)
            self.assertEqual([worker['pid'] for worker in workers], [104])
            self.assertIsNone(workers[0]['config'])
            self.assertTrue(workers[0]['allow_legacy'])

    def test_worker_scan_skips_unreadable_process(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            proc = root / 'proc'
            (proc / '100').mkdir(parents=True)
            with patch.object(Path, 'read_bytes', side_effect=PermissionError('not readable')):
                self.assertEqual(progress.active_workers(root / 'output', proc), [])

    def test_partial_cache_counts_and_completed_snapshot(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            processed = root / 'PATENT/processed'
            cache = root / 'cache'
            env = {'model': 'test-model'}
            units = [{'text': 'first'}, {'text': 'second'}]
            manifest = {'patent_id': 'PATENT', 'run_status': 'running', 'stages': {'1': {}},
                        'cache_dir': str(cache)}
            write_json(processed / 'run_manifest.json', manifest)
            write_json(processed / 'stage1/PATENT.json', units)
            DiskCache(cache, 'paragraph_units').put({'identity': env, 'unit': digest(units[0])}, [])
            status = stage2_progress(processed, cache, env)
            self.assertEqual((status['initial_done'], status['initial_total']), (1, 2))
            self.assertEqual(status['fusion'], '等待初始提取')

            sections = [{'id': 'one'}, {'id': 'two'}]
            trace = {'identity': env, 'stage1_hash': digest(units), 'units': [],
                     'initial': sections, 'enriched': sections}
            write_json(processed / 'stage2/PATENT_trace.json', trace)
            DiskCache(cache, 'reaction_sections').put({'identity': env, 'section': sections[0]}, {'result': 1})
            status = stage2_progress(processed, cache, env)
            self.assertEqual((status['initial_done'], status['initial_total']), (2, 2))
            self.assertEqual((status['reaction_done'], status['reaction_total']), (1, 2))
            self.assertEqual(status['fusion'], '完成')
            self.assertIn('反应字段提取 1/2', format_progress(status))
            changed = stage2_progress(processed, cache, {'model': 'different'})
            self.assertEqual(changed['initial_done'], 0)
            self.assertEqual(changed['reaction_total'], 0)

            trace['final'] = sections
            write_json(processed / 'stage2/PATENT_trace.json', trace)
            manifest['run_status'] = 'complete'
            manifest['stages'] = {str(s): {} for s in range(1, 6)}
            write_json(processed / 'run_manifest.json', manifest)
            status = stage2_progress(processed, cache, {'model': 'different'})
            self.assertEqual((status['reaction_done'], status['reaction_total']), (2, 2))
            self.assertEqual(status['current'], '已完成')

    def test_native_trace_does_not_report_initial_empty_placeholders_as_complete(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            processed = root / 'PATENT/processed'
            env = {'schema': 'dev-check-v1', 'model': 'test'}
            units = [{'content': 'first'}, {'content': 'second'}]
            write_json(processed / 'stage1/PATENT.json', units)
            write_json(processed / 'run_manifest.json', {'patent_id': 'PATENT', 'run_status': 'running', 'stages': {'1': {}}})
            trace = {'identity': env, 'stage1_hash': digest(units), 'initial': None,
                     'enriched': None, 'final': None, 'units': [],
                     'substeps': {'paragraph_units': {'0': 'computed'}}}
            write_json(processed / 'stage2/PATENT_trace.json', trace)
            value = stage2_progress(processed, root / 'cache', env)
            self.assertEqual((value['initial_done'], value['initial_total']), (1, 2))
            self.assertEqual(value['reaction_done'], 0)
            self.assertEqual(value['fusion'], '等待初始提取')
            trace.update(initial=[{'id': 'x'}], enriched=[{'id': 'x'}])
            trace['substeps']['reaction_sections'] = {'0': 'computed'}
            write_json(processed / 'stage2/PATENT_trace.json', trace)
            value = stage2_progress(processed, root / 'cache', env)
            self.assertEqual((value['reaction_done'], value['reaction_total']), (1, 1))



if __name__ == '__main__':
    unittest.main()
