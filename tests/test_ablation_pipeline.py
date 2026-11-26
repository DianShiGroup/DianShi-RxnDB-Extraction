"""Regression tests for token reuse, experiment isolation and paired counting.

All external providers are simulated. No API, PubChem, JVM or GPU calls occur.
"""

import asyncio
import collections
import contextlib
import copy
import csv
import io
import json
import logging
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from rdkit import Chem
from dianshi_rxndb.core import batch as batch
from dianshi_rxndb.core.pipeline import ReactionExtractionPipeline, REPO
from dianshi_rxndb.processors.molecule import atom_mapping_processor as mapping
from dianshi_rxndb.processors.molecule import structure_resolver as converter
from dianshi_rxndb.processors.text import record_filter, reaction_extractor
from dianshi_rxndb.utils.artifact_cache import DiskCache, RunContext, cached_chat, read_json, runtime, write_json


class FakeAPI:
    calls = collections.Counter()
    models = set()
    fail_initial_once = False
    fail_initial_remaining = 0

    def __init__(self, base_url, api_key, http_client=None, **kwargs):
        self.base_url = base_url
        self.http_client = http_client
        self.chat = SimpleNamespace(completions=self)

    async def close(self):
        if self.http_client:
            await self.http_client.aclose()

    async def create(self, **request):
        self.models.add(request.get('model'))
        prompt = request['messages'][-1]['content']
        if 'You are given a block of scientific text' in prompt:
            self.calls['initial'] += 1
            if self.fail_initial_once:
                type(self).fail_initial_once = False
                return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=None))], usage=None)
            text = prompt.split('\nText:\n', 1)[-1]
            title = text.split('<heading>', 1)[-1].split('</heading>', 1)[0]
            if title == 'General Method' and self.fail_initial_remaining:
                type(self).fail_initial_remaining -= 1
                return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=None))], usage=None)
            example = title.startswith('Example')
            procedure = ('Combine compound 1 with oxygen following the procedure of General Method '
                         'and isolate ethanol after heating the mixture.' if example else
                         'Combine methane with carbon monoxide and heat the mixture before isolating the methanol product carefully.')
            answer = [{'title': title, 'id': '2' if example else '1',
                       'iupac_name': 'ethanol' if example else 'methanol', 'procedure': procedure,
                       'last': [], 'next': []}]
            if example:
                answer[0]['keyword'] = [['General Method', 'title']]
        elif '=== TARGET MOLECULE' in prompt:
            self.calls['fusion'] += 1
            procedure = prompt.rsplit('reaction: ', 1)[1].split('\n\n', 1)[0]
            answer = {'completed_reaction': procedure + ' FUSED', 'merge_summary': 'reference supplemented'}
        elif 'You will be given a piece of text.' in prompt or '# Original Procedure Text:' in prompt:
            self.calls['reaction'] += 1
            text = prompt.split('\nText:\n', 1)[-1]
            example = 'compound 1' in text
            answer = {'substances': [
                {'content': '1' if example else 'methane', 'chemical_name': '1' if example else 'methane',
                 'is_identifier': example, 'equivalence': 0, 'mmol': 0, 'amount': '', 'idx': 0, 'role': 'reactant'},
                {'content': 'carbon monoxide', 'chemical_name': 'carbon monoxide', 'is_identifier': False,
                 'equivalence': 0, 'mmol': 0, 'amount': '', 'idx': 1, 'role': 'reactant'}],
                'reactants': [0, 1], 'reagents': [], 'catalyst': [], 'solvent': [],
                'products': [{'content': 'target compound', 'chemical_name': '', 'is_identifier': True}],
                'stages': [{'stage_id': 1, 'reactants': [0, 1]}]}
        else:
            self.calls['name'] += 1
            name = json.loads(prompt.split('\n', 1)[0])
            answer = {'iupac': name}
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=json.dumps(answer)))],
                               usage=SimpleNamespace(prompt_tokens=10, completion_tokens=5))


class FakeMapper:
    created = 0
    calls = 0

    def __init__(self, **kwargs):
        type(self).created += 1

    def map_reactions_with_info(self, reactions):
        for reaction in reactions:
            type(self).calls += 1
            left, right = reaction.split('>>')
            pool = collections.defaultdict(list)
            inputs = []
            index = 1
            for smiles in left.split('.'):
                mol = Chem.MolFromSmiles(smiles)
                for atom in mol.GetAtoms():
                    atom.SetAtomMapNum(index)
                    pool[atom.GetSymbol()].append(index)
                    index += 1
                inputs.append(Chem.MolToSmiles(mol))
            products = []
            for smiles in right.split('.'):
                mol = Chem.MolFromSmiles(smiles)
                for atom in mol.GetAtoms():
                    atom.SetAtomMapNum(pool[atom.GetSymbol()].pop(0))
                products.append(Chem.MolToSmiles(mol))
            yield {'mapped_rxn': '.'.join(inputs) + '>>' + '.'.join(products), 'confidence': 0.8}


def fake_opsin(command, input, **kwargs):
    smiles = {'ethane': 'CC', 'ethanol': 'CCO', 'oxygen': 'O', 'methane': 'C', 'methanol': 'CO', 'carbon monoxide': '[C-]#[O+]'}.get(input.decode(), 'C')
    return SimpleNamespace(stdout=smiles.encode(), returncode=0)


class PipelineTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.input = self.root / 'input' / 'PATENT'
        self.input.mkdir(parents=True)
        self.source = self.input / 'PATENT.XML'
        self.source.write_text('<patent><heading>General Method</heading><p>Use ethane and oxygen for synthesis and heat the mixture carefully to isolate product.</p>'
                               '<heading>Example 1</heading><p>Following General Method isolate ethanol after combining the starting materials and heating carefully.</p></patent>')
        self.jar = self.root / 'opsin.jar'
        self.jar.write_text('test jar')
        self.config = self.root / 'config.json'
        write_json(self.config, {'paths': {'opsin_jar': str(self.jar)},
                                'distill': {'api_key': 'test-credential-do-not-persist',
                                            'base_url': 'http://test.invalid/v1',
                                            'model': 'deepseek-chat', 'max_concurrent': 2},
                                'filter': {'max_concurrent': 2}})
        self.output = self.root / 'outputs'
        self.cache = self.root / 'cache'
        FakeAPI.calls.clear()
        FakeAPI.models.clear()
        FakeAPI.fail_initial_once = False
        FakeAPI.fail_initial_remaining = 0
        FakeMapper.created = FakeMapper.calls = 0
        logging.disable(logging.CRITICAL)
        self.addCleanup(logging.disable, logging.NOTSET)
        self.stack = contextlib.ExitStack()
        self.addCleanup(self.stack.close)
        self.stack.enter_context(mock.patch('openai.AsyncOpenAI', FakeAPI))
        self.stack.enter_context(mock.patch.object(converter.subprocess, 'run', fake_opsin))
        self.stack.enter_context(mock.patch.object(reaction_extractor, 'ENABLE_TOKEN_STATS', False))
        self.stack.enter_context(mock.patch.object(mapping, 'BatchedMapper', FakeMapper))

    def pipeline(self, variant='B0', **kwargs):
        return ReactionExtractionPipeline(
            self.input, self.output / variant / 'PATENT' / 'processed', self.config, variant,
            self.output / 'B0' / 'PATENT' / 'processed', self.cache, **kwargs)

    def run_pipeline(self, variant='B0', **kwargs):
        pipeline = self.pipeline(variant, **kwargs)
        with contextlib.redirect_stdout(io.StringIO()):
            pipeline.process()
        self.assertTrue(pipeline.is_complete())
        return pipeline, read_json(pipeline.output_dir / 'run_manifest.json')

    def test_valid_empty_extraction_completes_without_downstream_calls(self):
        async def empty(client, **request):
            FakeAPI.calls['initial'] += 1
            return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content='[]'))], usage=None)
        with mock.patch.object(FakeAPI, 'create', empty):
            _, result = self.run_pipeline()
        self.assertEqual((result['T'], result['S']), (0, 0))
        self.assertEqual(sum(FakeAPI.calls.values()), 2)
        self.assertEqual(FakeMapper.created, 0)

    def test_all_variants_reuse_tokens_and_preserve_baseline(self):
        baseline, b0 = self.run_pipeline()
        self.assertEqual((b0['T'], b0['S']), (2, 1))
        baseline_files = {str(p.relative_to(baseline.output_dir)): p.read_bytes()
                          for p in baseline.output_dir.glob('stage*/*.json')}
        initial_calls = FakeAPI.calls['initial']
        names = FakeAPI.calls['name']
        api_before_resume = FakeAPI.calls.copy()
        self.run_pipeline()
        self.assertEqual(FakeAPI.calls, api_before_resume)
        _, a1 = self.run_pipeline('A1')
        self.assertEqual(a1['T'], 1)
        self.assertEqual(FakeAPI.calls['initial'], initial_calls)
        self.assertEqual(FakeAPI.calls['name'], names)
        _, a2 = self.run_pipeline('A2')
        self.assertEqual(a2['T'], 2)
        before = FakeAPI.calls.copy()
        for variant in ('A5', 'A7'):
            _, result = self.run_pipeline(variant)
            self.assertEqual(result['T'], b0['T'])
            self.assertEqual(FakeAPI.calls, before)
        self.assertEqual(FakeMapper.created, 1, 'A7 must reuse baseline mapping without loading another model')
        for relative, content in baseline_files.items():
            self.assertEqual((baseline.output_dir / relative).read_bytes(), content)
        serialized = ''.join(p.read_text() for p in self.cache.rglob('*.json'))
        self.assertNotIn('test-credential-do-not-persist', serialized)
        self.assertNotIn('test-credential-do-not-persist', (baseline.output_dir / 'run_manifest.json').read_text())

    def test_variant_runs_baseline_first_and_resume_repairs_corruption(self):
        variant, _ = self.run_pipeline('A5')
        self.assertTrue(self.pipeline().is_complete())
        calls = FakeAPI.calls.copy()
        result = variant.output_dir / 'stage5' / 'PATENT_full.json'
        result.write_text('corrupted')
        self.assertFalse(variant.is_complete())
        self.run_pipeline('A5')
        self.assertEqual(FakeAPI.calls, calls)

    def test_a57_reuses_frozen_a5_stage4_without_name_conversion(self):
        self.run_pipeline()
        a5, _ = self.run_pipeline('A5')
        rows = [{'patent_id': 'PATENT', 'source_file': self.source.name}]
        options = {'output_root': str(self.output), 'input_root': str(self.root/'input')}
        saved = batch.preserve_completed(rows, ['B0','A5'], options)
        calls = FakeAPI.calls.copy()
        with mock.patch.object(converter, 'convert_names', side_effect=AssertionError('A57 must reuse A5')):
            variant, result = self.run_pipeline('A57', preserved_baseline=saved['B0']['PATENT'],
                                                 preserved_a5=saved['A5']['PATENT'])
        self.assertEqual(read_json(variant.output_dir/'stage4/PATENT.json'), read_json(a5.output_dir/'stage4/PATENT.json'))
        self.assertEqual(FakeAPI.calls, calls)
        self.assertEqual(result['T'], 2)

    def test_reference_model_has_separate_text_results_and_shared_structure_cache(self):
        self.run_pipeline()
        initial = FakeAPI.calls['initial'];mapper_calls = FakeMapper.calls
        cfg=read_json(self.config);cfg['distill'].update(model='deepseek-v4-pro',thinking='disabled');write_json(self.config,cfg)
        self.output=self.root/'reference'
        _, result=self.run_pipeline()
        self.assertEqual(FakeAPI.calls['initial'],initial+2)
        self.assertEqual(FakeMapper.calls,mapper_calls)
        self.assertEqual(result['llm']['model'],'deepseek-v4-pro')
        self.assertEqual(result['llm']['thinking'],'disabled')
        self.assertEqual(read_json(self.output/'B0/PATENT/processed/stage2/PATENT_trace.json')['identity']['thinking'],'disabled')
        self.assertEqual(FakeAPI.models,{'deepseek-chat','deepseek-v4-pro'})

    def test_a8_identical_stage4_reuses_frozen_baseline_mapping(self):
        baseline, _=self.run_pipeline()
        rows=[{'patent_id':'PATENT','source_file':self.source.name}]
        saved=batch.preserve_completed(rows,['B0'],{'output_root':str(self.output),'input_root':str(self.root/'input')})
        with mock.patch.object(mapping,'process_atom_mapping',side_effect=AssertionError('Equivalent Stage4 must reuse Stage5')):
            variant,result=self.run_pipeline('A8',preserved_baseline=saved['B0']['PATENT'])
        self.assertEqual(read_json(variant.output_dir/'stage5/PATENT_full.json'),read_json(baseline.output_dir/'stage5/PATENT_full.json'))
        self.assertIn('preserved_equivalent_baseline_stage5',result)

    def test_a8_keeps_text_completion_while_disabling_all_external_idt_injection(self):
        baseline, _ = self.run_pipeline()
        idt = self.root/'idt';idt.mkdir();write_json(idt/'PATENT.json', {})
        with mock.patch.object(converter, 'fill_with_single_molecule_match', side_effect=AssertionError('IDT disabled')) as single, \
             mock.patch.object(converter, 'fill_with_cumulative_scan', side_effect=AssertionError('IDT disabled')) as cumulative, \
             mock.patch.object(converter, 'fill_with_global_mapping', side_effect=AssertionError('IDT disabled')) as global_fill, \
             mock.patch.object(converter, 'collect_missing_identifiers', return_value={'1'}), \
             mock.patch.object(converter, '_force_mark_intermediate_identifiers') as mark, \
             mock.patch.object(converter, 'fill_with_identifier_accumulation', return_value=(0,0)) as identifiers, \
             mock.patch.object(converter, 'fill_with_chemical_name_mapping', return_value=0) as names:
            with contextlib.redirect_stdout(io.StringIO()):
                converter.convert_names(baseline.output_dir/'stage3/PATENT.json', self.root/'no_idt/stage4',
                                        str(self.jar), idt_dir=str(idt), patent_input_dir=str(self.input),
                                        use_idt_structures=False)
        single.assert_not_called();cumulative.assert_not_called();global_fill.assert_not_called()
        mark.assert_called_once();identifiers.assert_called_once();names.assert_called_once()
        audit = read_json(self.root/'no_idt/stage4/PATENT_idt_audit.json')
        self.assertFalse(audit['external_idt_enabled'])
        self.assertTrue(audit['text_chemical_name_mapping_preserved'])

    def test_signed_baseline_units_replay_before_changed_extractor_or_cache_identity(self):
        baseline, _ = self.run_pipeline()
        trace_path = baseline.output_dir / 'stage2/PATENT_trace.json'
        original = read_json(trace_path)
        from dianshi_rxndb.processors.text import extraction_runner as runner
        original_identity = runner.identity
        def changed_identity(model=None):
            value = original_identity(model)
            value['implementation'] = 'new-extractor-implementation'
            return value
        with mock.patch.object(runner, 'identity', changed_identity), \
             mock.patch.object(reaction_extractor, 'has_section_body', side_effect=AssertionError('Frozen units must not be re-extracted')):
            variant, result = self.run_pipeline('A2')
        replay = read_json(variant.output_dir / 'stage2/PATENT_trace.json')
        self.assertEqual(replay['units'], original['units'])
        self.assertEqual(result['stats']['paragraph_baseline_hits'], 2)
        self.assertTrue(all(v == 'baseline' for v in replay['substeps']['paragraph_units'].values()))
        self.assertNotIn('_baseline_units', replay)
        self.assertEqual(read_json(trace_path), original)
        trace_path.write_text('corrupted')
        with self.assertRaises(ValueError):
            runner.verified_baseline_units(trace_path.parent, 'PATENT', original_identity())

    def test_deepseek_chat_is_used_by_all_text_requests(self):
        config = read_json(self.config)
        config['distill']['model'] = 'deepseek-chat'
        write_json(self.config, config)
        _, manifest = self.run_pipeline()
        self.assertEqual(FakeAPI.models, {'deepseek-chat'})
        self.assertEqual(manifest['llm']['model'], 'deepseek-chat')
        self.assertEqual(manifest['served_models'], ['deepseek-chat'])

    def test_preserved_completion_survives_model_change_without_requests(self):
        baseline, original = self.run_pipeline()
        files = {str(p.relative_to(baseline.output_dir)): p.read_bytes()
                 for p in baseline.output_dir.rglob('*.json')}
        calls = FakeAPI.calls.copy()
        config = read_json(self.config)
        config['distill']['model'] = 'deepseek-v3.2'
        write_json(self.config, config)
        self.assertFalse(self.pipeline().is_complete())
        rows = [{'patent_id': 'PATENT', 'source_file': self.source.name}]
        options = {'experiment': 'B0', 'output_root': str(self.output),
                   'input_root': str(self.root / 'input'), 'cache_dir': str(self.cache),
                   'config': str(self.config), 'python': '/fake/python'}
        batch.preserve_completed(rows, ['B0'], options)
        self.assertEqual(batch.missing_indices(rows, 'B0', options), [])
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(batch.run_local(rows, ['B0'], options, 5), 0)
        self.assertEqual(FakeAPI.calls, calls)
        summary = read_json(self.output / 'reports/B0_summary.json')
        self.assertEqual(summary['completed_totals'], {'T': original['T'], 'S': original['S']})
        self.assertEqual(summary['completed_model_counts'], {'deepseek-chat': 1})
        for path, content in files.items():
            self.assertEqual((baseline.output_dir / path).read_bytes(), content)

        final = baseline.output_dir / 'stage5/PATENT_full.json'
        final.write_text('corrupted')
        self.assertEqual(batch.missing_indices(rows, 'B0', options), [])
        self.assertEqual(batch.result_for(rows[0], 'B0', options), ('preserved_changed', None, None))
        with mock.patch.object(batch.subprocess, 'run') as run, contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(batch.run_one(rows[0], 'B0', options), 1)
        run.assert_not_called()
        with self.assertRaises(ValueError):
            batch.preserve_completed(rows, ['B0'], options)

    def test_empty_restricted_output_is_a_completed_zero(self):
        self.source.write_text('<patent><heading>General Method</heading><p>Use ethane for synthesis and heat the mixture carefully to isolate the final product.</p></patent>')
        self.run_pipeline()
        calls = FakeAPI.calls.copy()
        _, a1 = self.run_pipeline('A1')
        self.assertEqual((a1['T'], a1['S']), (0, 0))
        self.assertEqual(FakeAPI.calls, calls)

    def test_failed_initial_request_is_not_zero_and_can_resume(self):
        pipeline = self.pipeline()
        FakeAPI.fail_initial_remaining = 3
        with contextlib.redirect_stdout(io.StringIO()), self.assertRaises(RuntimeError):
            pipeline.process()
        failed = read_json(pipeline.output_dir / 'run_manifest.json')
        self.assertEqual(failed['run_status'], 'failed')
        self.assertNotIn('T', failed)
        self.assertEqual(FakeAPI.calls['reaction'], 0, 'Failed input must stop before later paid stages')
        with contextlib.redirect_stdout(io.StringIO()):
            pipeline.process()
        self.assertTrue(pipeline.is_complete())
        self.assertEqual(FakeAPI.calls['initial'], 5, 'Three failed attempts, one successful peer, then only the failed unit resumes')

    def test_frozen_baseline_prefix_is_reused_for_ablation_after_model_change(self):
        baseline, original = self.run_pipeline()
        before = {str(p.relative_to(baseline.output_dir)): p.read_bytes()
                  for p in baseline.output_dir.rglob('*.json')}
        calls = FakeAPI.calls.copy()
        rows = [{'patent_id': 'PATENT', 'source_file': self.source.name}]
        options = {'input_root': str(self.root / 'input'), 'output_root': str(self.output)}
        snapshot = batch.preserve_completed(rows, ['B0'], options)
        config = read_json(self.config)
        config['distill']['model'] = 'deepseek-v3.2'
        write_json(self.config, config)
        self.assertFalse(self.pipeline().is_complete())
        variant, _ = self.run_pipeline('A7', preserved_baseline=snapshot['B0']['PATENT'])
        self.assertEqual(FakeAPI.calls, calls, 'A7 must not rerun its preserved B0 or upstream requests')
        for stage in range(1, 5):
            for name in original['stages'][str(stage)]['outputs']:
                self.assertEqual((variant.output_dir / name).read_bytes(), before[name])
        for name, content in before.items():
            self.assertEqual((baseline.output_dir / name).read_bytes(), content)
        final = baseline.output_dir / 'stage5/PATENT_full.json'
        final.write_text('[]')
        with self.assertRaises(ValueError):
            self.pipeline('A5', preserved_baseline=snapshot['B0']['PATENT']).process()
        self.assertEqual(FakeAPI.calls, calls)

    def test_changed_input_only_reextracts_changed_unit(self):
        self.run_pipeline()
        initial = FakeAPI.calls['initial']
        self.source.write_text(self.source.read_text().replace('Use ethane and oxygen', 'Use extra ethane and oxygen'))
        self.assertFalse(self.pipeline().is_complete())
        self.run_pipeline()
        self.assertEqual(FakeAPI.calls['initial'], initial + 1)

    def test_a7_can_read_baseline_cache_after_cache_directory_changes(self):
        baseline, _ = self.run_pipeline()
        calls = FakeAPI.calls.copy()
        variant = ReactionExtractionPipeline(
            self.input, self.output / 'A7/PATENT/processed', self.config, 'A7',
            baseline.output_dir, self.root / 'new-cache')
        with contextlib.redirect_stdout(io.StringIO()):
            variant.process()
        self.assertTrue(variant.is_complete())
        self.assertEqual(FakeAPI.calls, calls)
        self.assertEqual(FakeMapper.created, 1)

    def test_unsigned_main_results_are_not_adopted_on_dev_check(self):
        pipeline = self.pipeline()
        self.assertFalse(pipeline.legacy_reuse)
        self.assertFalse(pipeline._adopt_legacy(2, "any-signature"))
        _, result = self.run_pipeline()
        self.assertGreater(FakeAPI.calls['initial'], 0)
        self.assertFalse(result.get('legacy_sources'))



class CacheTests(unittest.IsolatedAsyncioTestCase):
    async def test_thinking_modes_have_separate_request_caches_without_mutating_input(self):
        from dianshi_rxndb.core.config import config
        mode = None
        calls = []
        async def create(**request):
            calls.append(request)
            return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content='[]'))],usage=None)
        client=SimpleNamespace(base_url='http://test.invalid',chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
        def setting(key, default=None):
            return {'distill.model':'deepseek-v4-pro','distill.thinking':mode}.get(key,default)
        request={'model':'deepseek-v4-pro','messages':[{'role':'user','content':'same'}]}
        with tempfile.TemporaryDirectory() as directory, mock.patch.object(config,'get',side_effect=setting), runtime(RunContext(Path(directory))):
            await cached_chat(client,request)
            mode='disabled'
            await cached_chat(client,request);await cached_chat(client,request)
            self.assertEqual(len(calls),2)
            self.assertNotIn('extra_body',request)
            self.assertEqual(calls[1]['extra_body'],{'thinking':{'type':'disabled'}})
            mode=None
            await cached_chat(client,request)
            self.assertEqual(len(calls),2)

    async def test_empty_reasoning_truncation_is_diagnosed_and_not_cached_as_success(self):
        calls=[]
        async def create(**request):
            calls.append(request)
            return SimpleNamespace(model='deepseek-v4-pro',choices=[SimpleNamespace(finish_reason='length',
                message=SimpleNamespace(content=None,reasoning_content='reasoning'))],
                usage=SimpleNamespace(prompt_tokens=10,completion_tokens=8192,
                    completion_tokens_details=SimpleNamespace(reasoning_tokens=8192)))
        client=SimpleNamespace(base_url='http://test.invalid',chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
        request={'model':'test-diagnostic'}
        with tempfile.TemporaryDirectory() as directory, runtime(RunContext(Path(directory))) as context:
            self.assertIsNone(await cached_chat(client,request))
            self.assertIsNone(await cached_chat(client,request))
            key={'schema':1,'endpoint':str(client.base_url),'request':request}
            self.assertIsNone(DiskCache(directory,'llm').get(key))
            diag=DiskCache(directory,'llm_response_diagnostics').get(key)
            self.assertEqual(diag['finish_reason'],'length')
            self.assertEqual(diag['reasoning_tokens'],8192)
            self.assertEqual(diag['content_chars'],0)
            self.assertEqual(context.stats['reasoning_tokens'],16384)
            self.assertEqual(len(calls),2)

    async def test_concurrent_identical_requests_share_one_call_and_invalid_response_is_not_cached(self):
        with tempfile.TemporaryDirectory() as directory:
            calls = []
            async def create(**kwargs):
                calls.append(kwargs)
                await asyncio.sleep(0.02)
                return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content='{"ok":true}'))], usage=None)
            client = SimpleNamespace(base_url='http://test.invalid',
                                     chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
            request = {'model': 'fixed', 'messages': [{'role': 'user', 'content': 'same'}], 'temperature': 0}
            with runtime(RunContext(Path(directory))):
                values = await asyncio.gather(*(cached_chat(client, request) for _ in range(4)))
                self.assertEqual(len(calls), 1)
                self.assertEqual(len(set(values)), 1)
                await cached_chat(client, dict(request, model='different'))
                self.assertEqual(len(calls), 2)
                await cached_chat(client, dict(request, model='invalid'), validator=lambda _: False)
                await cached_chat(client, dict(request, model='invalid'), validator=lambda _: False)
                self.assertEqual(len(calls), 4)

    async def test_per_patent_api_cap_includes_nested_requests(self):
        running = peak = 0
        async def create(**request):
            nonlocal running, peak
            running += 1
            peak = max(peak, running)
            await asyncio.sleep(0.01)
            running -= 1
            return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content='[]'))], usage=None)
        client = SimpleNamespace(base_url='http://test.invalid',
                                 chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
        with tempfile.TemporaryDirectory() as directory:
            with runtime(RunContext(Path(directory), max_concurrent=16)):
                await asyncio.gather(*(cached_chat(client, {'model': 'test', 'seed': i}) for i in range(48)))
        self.assertEqual(peak, 16)



class SchedulerTests(unittest.TestCase):
    def test_local_runs_five_patents_concurrently(self):
        rows = [{'patent_id': str(i)} for i in range(5)]
        barrier = threading.Barrier(5)
        lock = threading.Lock()
        running = peak = 0

        def run_one(row, phase, options):
            nonlocal running, peak
            with lock:
                running += 1
                peak = max(peak, running)
            barrier.wait(timeout=5)
            with lock:
                running -= 1
            return 0

        with mock.patch.object(batch, 'missing_indices', return_value=list(range(5))), \
             mock.patch.object(batch, 'run_one', side_effect=run_one), \
             mock.patch.object(batch, 'collect', return_value={'completed_patents': 5}), \
             contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(batch.run_local(rows, ['B0'], {}, 5), 0)
        self.assertEqual(peak, 5)

    def test_local_finishes_all_baselines_before_any_variant(self):
        rows = [{'patent_id': 'a'}, {'patent_id': 'b'}]
        order = []
        with mock.patch.object(batch, 'missing_indices', return_value=[0, 1]), \
             mock.patch.object(batch, 'run_one', side_effect=lambda r, p, _: order.append((p, r['patent_id'])) or 0), \
             mock.patch.object(batch, 'collect', return_value={'completed_patents': 2}), \
             contextlib.redirect_stdout(io.StringIO()):
            result = batch.run_local(rows, ['B0', 'A2'], {}, 1)
        self.assertEqual(result, 0)
        self.assertEqual(order, [('B0', 'a'), ('B0', 'b'), ('A2', 'a'), ('A2', 'b')])

    def test_incomplete_baseline_does_not_start_variant(self):
        rows = [{'patent_id': 'a'}, {'patent_id': 'b'}]
        with mock.patch.object(batch, 'missing_indices', return_value=[0, 1]), \
             mock.patch.object(batch, 'run_one', return_value=0) as run, \
             mock.patch.object(batch, 'collect', return_value={'completed_patents': 1}), \
             contextlib.redirect_stdout(io.StringIO()):
            result = batch.run_local(rows, ['B0', 'A2'], {}, 1)
        self.assertEqual(result, 1)
        self.assertEqual([call.args[1] for call in run.call_args_list], ['B0', 'B0'])

    def test_slurm_variant_array_depends_on_full_baseline_array(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            rows = [{'patent_id': 'a', 'source_file': 'a.XML'},
                    {'patent_id': 'b', 'source_file': 'b.SGM'}]
            for row in rows:
                source = root / 'input' / row['patent_id'] / row['source_file']
                source.parent.mkdir(parents=True)
                source.write_text('input')
            options = {'experiment': 'A5', 'python': '/fake/python', 'input_root': str(root / 'input'),
                       'output_root': str(root / 'outputs'), 'cache_dir': str(root / 'cache')}
            responses = [SimpleNamespace(stdout=str(n) + '\n') for n in (101, 102, 201, 202)]
            with mock.patch.object(batch, 'missing_indices', return_value=[0, 1]), \
                 mock.patch.object(batch, 'launch_fingerprint', return_value='frozen'), \
                 mock.patch.object(batch.subprocess, 'run', side_effect=responses) as submit, \
                 contextlib.redirect_stdout(io.StringIO()):
                result = batch.submit_slurm(rows, ['B0', 'A5'], options, 2, 'test_partition', 1)
            self.assertEqual(result, 0)
            baseline = submit.call_args_list[0].args[0]
            variant = submit.call_args_list[2].args[0]
            self.assertEqual(baseline[baseline.index('--array') + 1], '0,1%2')
            self.assertEqual(variant[variant.index('--dependency') + 1], 'afterok:101')
            self.assertIn('--kill-on-invalid-dep=yes', variant)


class MechanismTests(unittest.TestCase):
    def test_a5_preserves_self_and_explicit_names_but_removes_cross_record_lookup(self):
        entry = {'id': 'target', 'iupac_name': 'ethanol'}
        other = {'id': '1', 'iupac_name': 'ethane'}
        enabled = converter.create_enhanced_compound_mapping([entry, other], entry)
        token = converter._cross_record.set(False)
        try:
            disabled = converter.create_enhanced_compound_mapping([entry, other], entry)
        finally:
            converter._cross_record.reset(token)
        self.assertEqual(enabled['1'], 'ethane')
        self.assertNotIn('1', disabled)
        self.assertEqual(disabled['current_iupac'], 'ethanol')
        item = {'content': '1', 'chemical_name': 'ethane', 'is_identifier': True}
        token = converter._cross_record.set(False)
        try:
            converter.process_identifier(item, '1', disabled, lambda name: 'CC' if name == 'ethane' else None)
        finally:
            converter._cross_record.reset(token)
        self.assertEqual(item['chemical_name'], 'ethane')
        self.assertEqual(item['smiles'], 'CC')

    def test_a6_rejects_a_duplicate_paid_experiment(self):
        from dianshi_rxndb.core.experiments import experiment_id
        for value in ('A6', '6'):
            with self.assertRaisesRegex(ValueError, 'PubChem'):
                experiment_id(value)


    def test_missing_structure_does_not_shift_stoichiometric_ratio(self):
        processor = mapping.AtomMappingProcessor(extra_search=False)
        inputs = [{'smiles_std': '', 'idx': 0}, {'smiles_std': 'CC', 'idx': 1},
                  {'smiles_std': 'O', 'idx': 2}]
        with mock.patch.object(processor, '_cached_mapping', return_value={
                'mapped_rxn': '[CH3:1][CH2:2][OH:3]>>[CH3:1][CH2:2][OH:3]', 'confidence': 0.8}) as mapper:
            processor._try_mapping_internal([9, 1, 2], 'test', inputs, 'CCO')
        self.assertEqual(mapper.call_args.args[0].split('>>')[0], 'CC.O.O')
        self.assertIsNone(processor.rxn_mapper)


    def test_collect_pairs_only_completed_patents_and_preserves_missing_values(self):
        with tempfile.TemporaryDirectory() as directory:
            rows = [{'patent_id': 'a', 'source_format': 'xml'}, {'patent_id': 'b', 'source_format': 'sgm'}]
            values = {('a', 'B0'): ('complete', 10, 8), ('a', 'A2'): ('complete', 9, 6),
                      ('b', 'B0'): ('complete', 5, 4), ('b', 'A2'): ('failed', None, None)}
            with mock.patch.object(batch, 'result_for', side_effect=lambda r, p, _: values[(r['patent_id'], p)]), \
                 contextlib.redirect_stdout(io.StringIO()):
                result = batch.collect(rows, 'A2', {'output_root': directory})
            self.assertEqual(result['paired_patents'], 1)
            self.assertEqual(result['paired_baseline'], {'T': 10, 'S': 8})
            self.assertEqual(result['paired_delta'], {'T': -1, 'S': -2})
            with (Path(directory) / 'reports/A2_per_patent.csv').open() as stream:
                records = list(csv.DictReader(stream))
            self.assertEqual(records[1]['T'], '')
            self.assertEqual(records[1]['delta_T'], '')


class RateLimitTests(unittest.TestCase):
    def rate_limit(self, headers=None):
        import httpx
        import openai
        response = httpx.Response(429, headers=headers or {},
                                 request=httpx.Request('POST', 'http://test.invalid/v1'))
        return openai.RateLimitError('TPM limit reached', response=response, body=None)

    def test_rate_limit_waits_then_caches_success(self):
        answer = SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content='[]'))],
                                 usage=None, model='test-model')
        create = mock.AsyncMock(side_effect=[self.rate_limit({'retry-after': '65'}), answer])
        client = SimpleNamespace(base_url='http://test.invalid/v1',
                                 chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
        with tempfile.TemporaryDirectory() as directory:
            context = RunContext(Path(directory))
            with runtime(context), mock.patch('dianshi_rxndb.utils.artifact_cache.asyncio.sleep',
                                              new_callable=mock.AsyncMock) as sleep:
                self.assertEqual(asyncio.run(cached_chat(client, {'model': 'test-model'})), '[]')
                self.assertEqual(asyncio.run(cached_chat(client, {'model': 'test-model'})), '[]')
            sleep.assert_awaited_once_with(65.0)
            self.assertEqual(create.await_count, 2)
            self.assertEqual(context.stats['llm_cache_hits'], 1)
            self.assertEqual(context.stats['llm_rate_limit_retries'], 1)
            self.assertEqual(context.failures, [])

    def test_persistent_rate_limit_is_bounded_and_not_cached(self):
        import openai
        create = mock.AsyncMock(side_effect=self.rate_limit())
        client = SimpleNamespace(base_url='http://test.invalid/v1',
                                 chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
        with tempfile.TemporaryDirectory() as directory:
            with runtime(RunContext(Path(directory))), \
                 mock.patch('dianshi_rxndb.utils.artifact_cache.asyncio.sleep', new_callable=mock.AsyncMock) as sleep:
                with self.assertRaises(openai.RateLimitError):
                    asyncio.run(cached_chat(client, {'model': 'test-model'}))
            self.assertEqual(create.await_count, 5)
            self.assertEqual([call.args[0] for call in sleep.await_args_list], [60, 120, 240, 300])
            self.assertFalse(list(Path(directory).rglob('*.json')))


if __name__ == '__main__':
    unittest.main()
