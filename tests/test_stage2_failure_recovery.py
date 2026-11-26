"""Root-cause regressions, with simulated providers and no network calls."""
import asyncio
import collections
import json
import logging
import multiprocessing
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import httpx
import openai

from dianshi_rxndb.processors.text import reaction_extractor as d
from dianshi_rxndb.processors.text.extraction_runner import cached_substep, gather_substeps, trace_scope
from dianshi_rxndb.utils.artifact_cache import RunContext, cached_chat, failure, parse_response, runtime


def response(text='[]'):
    return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=text))], usage=None)


def client(create):
    return SimpleNamespace(base_url='http://offline.invalid/v1/',
                           chat=SimpleNamespace(completions=SimpleNamespace(create=create)))


def status_error(code, headers=None):
    reply = httpx.Response(code, headers=headers or {}, request=httpx.Request('POST', 'http://offline.invalid'))
    return openai.APIStatusError('system_cpu_overloaded' if code == 503 else 'failure', response=reply, body=None)


def capacity_worker(root, number, active, peak):
    async def run():
        async def create(**kwargs):
            with active.get_lock():
                active.value += 1
                peak.value = max(peak.value, active.value)
            try:
                await asyncio.sleep(0.025)
                return response()
            finally:
                with active.get_lock():
                    active.value -= 1
        with runtime(RunContext(Path(root), max_concurrent=4, global_max_concurrent=2)):
            await asyncio.gather(*(cached_chat(client(create), {'model': 'offline', 'worker': number, 'i': i})
                                   for i in range(4)))
    asyncio.run(run())


class RootCauseTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        logging.disable(logging.CRITICAL)
        self.addCleanup(logging.disable, logging.NOTSET)

    async def test_method_nonempty_input_reaches_extraction(self):
        api = mock.AsyncMock(return_value=(json.dumps([{'title': 'Method A', 'content': 'Add ethanol and heat.'}]), 200))
        ctx = RunContext(self.root)
        with runtime(ctx), trace_scope(), mock.patch.object(d, 'distill_others', api):
            result = await d.process_section_method({'title': 'Method A', 'content': [{'content': 'Add ethanol and heat.'}]},
                                                    'deepseek-chat', 'prompt', object())
        self.assertEqual(result[0]['content'], 'Add ethanol and heat.')
        self.assertEqual(result[0]['source_line'], 0)
        api.assert_awaited_once()
        self.assertEqual(ctx.failures, [])

    async def test_empty_methods_and_keywords_are_successful(self):
        for raw in ('[]', '{}'):
            ctx = RunContext(self.root / raw.replace('/', '_'))
            with runtime(ctx), trace_scope(), mock.patch.object(d, 'distill_others', mock.AsyncMock(return_value=(raw, 200))):
                method = await d.process_section_method({'title': 'Method', 'content': ['No method here.']}, 'deepseek-chat', 'prompt')
                keyword = await d.process_keyword_extraction({'title': 'Example', 'procedure': 'Heat the mixture.',
                                                              'needs_keyword_extraction': True}, 'deepseek-chat', 'prompt')
            self.assertEqual(method, [])
            self.assertNotIn('needs_keyword_extraction', keyword)
            self.assertEqual(ctx.failures, [])

    async def test_heading_and_number_only_blocks_make_no_request(self):
        api = mock.AsyncMock(side_effect=AssertionError('Heading-only input must not call API'))
        with runtime(RunContext(self.root)), trace_scope(), mock.patch.object(d, 'distill_others', api):
            for content in ([], [{'title': ['Compound A']}], [{'title': ['Compound A']}, {'num': '001'}]):
                self.assertEqual(await d.process_section_paragraph({'title': 'Example 21', 'content': content},
                                                                  'deepseek-chat', 'prompt'), [])
                self.assertEqual(await d.process_section_method({'title': 'Method A', 'content': content},
                                                               'deepseek-chat', 'prompt'), [])
        api.assert_not_awaited()

    async def test_trailing_heading_keeps_successful_body(self):
        api = mock.AsyncMock(return_value=('[{"id":"1","procedure":"Add ethanol and heat."}]', 200))
        section = {'title': 'Example 1', 'content': [{'content': ['Add ethanol and heat.'], 'source_lines': [10]},
                                                    {'title': ['Next compound'], 'source_lines': [11]}]}
        ctx = RunContext(self.root)
        with runtime(ctx), trace_scope(), mock.patch.object(d, 'distill_others', api):
            result = await d.process_section_paragraph(section, 'deepseek-chat', 'prompt')
        self.assertEqual(result['id'], '1')
        self.assertEqual(result['_source_lines'], [10])
        self.assertEqual(ctx.failures, [])
        api.assert_awaited_once()

    async def test_failed_peer_does_not_prevent_success_cache_or_trigger_full_retry(self):
        calls = collections.Counter()
        fail = True

        @cached_substep('offline_test_units')
        async def unit(section, index):
            calls[index] += 1
            if section['bad'] and fail:
                failure('stage2', 'simulated extraction failure', index)
                return {}
            await asyncio.sleep(0.01)
            return {'id': str(index)}

        with runtime(RunContext(self.root)), trace_scope():
            with self.assertRaises(RuntimeError):
                await gather_substeps([unit({'bad': True}, 0), unit({'bad': False}, 1)], 'offline')
        self.assertEqual(calls, {0: 1, 1: 1})
        fail = False
        ctx = RunContext(self.root)
        with runtime(ctx), trace_scope():
            result = await gather_substeps([unit({'bad': True}, 0), unit({'bad': False}, 1)], 'offline')
        self.assertEqual(result, [{'id': '0'}, {'id': '1'}])
        self.assertEqual(calls, {0: 2, 1: 1})
        self.assertEqual(ctx.failures, [])

    async def test_successful_prefix_chunk_survives_failed_suffix_and_resumes(self):
        counter = SimpleNamespace(count_tokens=len)
        section = {'title': 'Example', 'content': [{'content': 'a' * 11000}, {'content': 'b' * 11000}]}
        first = mock.AsyncMock(side_effect=[('[{"id":"first"}]', 200)] + [('{truncated', 200)] * 3)
        with runtime(RunContext(self.root)), trace_scope(), mock.patch.object(d, 'get_token_counter_instance', return_value=counter), \
             mock.patch.object(d, 'distill_others', first), mock.patch.object(d.asyncio, 'sleep', new_callable=mock.AsyncMock):
            with self.assertRaises(RuntimeError):
                await d.process_section_paragraph(section, 'deepseek-chat', '')
        second = mock.AsyncMock(return_value=('[{"id":"second"}]', 200))
        ctx = RunContext(self.root)
        with runtime(ctx), trace_scope(), mock.patch.object(d, 'get_token_counter_instance', return_value=counter), \
             mock.patch.object(d, 'distill_others', second):
            result = await d.process_section_paragraph(section, 'deepseek-chat', '')
        self.assertEqual([x['id'] for x in result], ['first', 'second'])
        second.assert_awaited_once()
        self.assertEqual(ctx.failures, [])

    async def test_empty_oversized_chunk_does_not_skip_other_chunks_or_normal_body(self):
        section = {'title': 'Example', 'content': [{'content': 'a' * 17000}, {'content': 'normal body'}]}
        api = mock.AsyncMock(side_effect=[('[]', 200), ('[{"id":"second"}]', 200), ('[{"id":"normal"}]', 200)])
        with runtime(RunContext(self.root)), trace_scope(), mock.patch.object(d, 'get_token_counter_instance', return_value=SimpleNamespace(count_tokens=len)), \
             mock.patch.object(d, 'split_text_by_tokens', return_value=['first part', 'second part']), \
             mock.patch.object(d, 'distill_others', api):
            result = await d.process_section_paragraph(section, 'deepseek-chat', '')
        self.assertEqual([x['id'] for x in result], ['second', 'normal'])
        self.assertEqual(api.await_count, 3)

    async def test_503_waits_and_caches_recovered_response(self):
        create = mock.AsyncMock(side_effect=[status_error(503, {'retry-after': '70'}), response()])
        ctx = RunContext(self.root)
        with runtime(ctx), mock.patch('dianshi_rxndb.utils.artifact_cache.asyncio.sleep', new_callable=mock.AsyncMock) as sleep:
            self.assertEqual(await cached_chat(client(create), {'model': 'offline'}), '[]')
            self.assertEqual(await cached_chat(client(create), {'model': 'offline'}), '[]')
        sleep.assert_awaited_once_with(70.0)
        self.assertEqual(create.await_count, 2)
        self.assertEqual(ctx.stats['llm_transient_error_retries'], 1)
        self.assertEqual(ctx.failures, [])

    async def test_persistent_503_is_bounded_and_uncached(self):
        create = mock.AsyncMock(side_effect=status_error(503))
        with runtime(RunContext(self.root)), mock.patch('dianshi_rxndb.utils.artifact_cache.asyncio.sleep', new_callable=mock.AsyncMock) as sleep:
            with self.assertRaises(openai.APIStatusError):
                await cached_chat(client(create), {'model': 'offline'})
        self.assertEqual(create.await_count, 5)
        self.assertEqual([x.args[0] for x in sleep.await_args_list], [60, 120, 240, 300])
        self.assertFalse(list(self.root.rglob('*.json')))

    async def test_bad_request_is_not_retried(self):
        create = mock.AsyncMock(side_effect=status_error(400))
        with runtime(RunContext(self.root)), mock.patch('dianshi_rxndb.utils.artifact_cache.asyncio.sleep', new_callable=mock.AsyncMock) as sleep:
            with self.assertRaises(openai.APIStatusError):
                await cached_chat(client(create), {'model': 'offline'})
        create.assert_awaited_once()
        sleep.assert_not_awaited()

    async def test_keyword_does_not_repeat_exhausted_transport_backoff(self):
        api = mock.AsyncMock(side_effect=status_error(503))
        with runtime(RunContext(self.root)), trace_scope(), mock.patch.object(d, 'distill_others', api):
            with self.assertRaises(RuntimeError):
                await d.process_keyword_extraction({'title': 'Example', 'procedure': 'Heat the mixture.',
                                                     'needs_keyword_extraction': True}, 'deepseek-chat', 'prompt')
        api.assert_awaited_once()

    async def test_stage2_client_is_closed_after_failure(self):
        provider = SimpleNamespace(close=mock.AsyncMock())
        with mock.patch.object(d, 'create_deepseek_client', return_value=provider), \
             mock.patch.object(d, '_process_json_with_client', mock.AsyncMock(side_effect=RuntimeError('failure'))):
            with self.assertRaises(RuntimeError):
                await d.process_json(Path('input.json'), self.root)
        provider.close.assert_awaited_once()

    async def test_cancelled_request_releases_global_slot(self):
        entered = asyncio.Event()
        async def blocked(**kwargs):
            entered.set()
            await asyncio.Event().wait()
        with runtime(RunContext(self.root, global_max_concurrent=1)):
            task = asyncio.create_task(cached_chat(client(blocked), {'model': 'offline', 'i': 0}))
            await entered.wait()
            task.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await task
            value = await asyncio.wait_for(cached_chat(client(mock.AsyncMock(return_value=response())),
                                                       {'model': 'offline', 'i': 1}), timeout=2)
        self.assertEqual(value, '[]')


class ParserAndCapacityTests(unittest.TestCase):
    def test_json_escapes_are_preserved(self):
        value = {'iupac_name': '2,2"-Di-O-benzyl', 'procedure': 'Heat.\nCool.\tIsolate.', 'path': 'C:\\sample'}
        for raw in (json.dumps(value), '```json\n' + json.dumps(value) + '\n```', 'Answer: ' + json.dumps(value) + '\nDone.'):
            self.assertEqual(d.parse_response_to_dict(raw), (0, value))

    def test_truncated_outer_json_is_not_salvaged_as_partial_success(self):
        for raw in ('[{"id":"1"},', '{"id":"1"', '{"id":"1"},{"id":"2"}', ''):
            self.assertIsNone(parse_response(raw))
            self.assertNotEqual(d.parse_response_to_dict(raw)[0], 0)

    def test_request_cap_is_shared_between_worker_processes(self):
        ctx = multiprocessing.get_context('fork')
        active = ctx.Value('i', 0)
        peak = ctx.Value('i', 0)
        with tempfile.TemporaryDirectory() as root:
            jobs = [ctx.Process(target=capacity_worker, args=(root, i, active, peak)) for i in range(4)]
            try:
                for job in jobs:
                    job.start()
                for job in jobs:
                    job.join(15)
                self.assertTrue(all(job.exitcode == 0 for job in jobs))
                self.assertEqual(peak.value, 2)
                self.assertEqual(active.value, 0)
            finally:
                for job in jobs:
                    if job.is_alive():
                        job.terminate()
                    job.join()


if __name__ == '__main__':
    unittest.main()
