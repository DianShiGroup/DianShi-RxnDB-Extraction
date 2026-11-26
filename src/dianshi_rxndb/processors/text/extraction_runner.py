"""Cache hooks for dev/check's native Stage2 workflow and its two-step checks."""

import asyncio
import copy
import contextvars
import contextlib
import functools
import inspect
from pathlib import Path
from dianshi_rxndb.paths import REPO_ROOT

from tqdm import tqdm

from ...utils.artifact_cache import (cache, capture_failures, current_runtime, digest,
                                     failure, file_digest, publish_failures, read_json, write_json)

_trace = contextvars.ContextVar("stage2_trace", default=None)
PROMPTS = ("extract_experimental_records.txt", "extract_reaction_fields.txt", "review_reaction_fields.txt", "extract_procedure_references.txt",
           "extract_general_procedures.txt", "fuse_referenced_procedures.txt", "match_general_procedures.txt")


@contextlib.contextmanager
def trace_scope():
    token = _trace.set(None)
    try:
        yield
    finally:
        _trace.reset(token)


def identity(model=None):
    from . import reaction_extractor as d
    repo = REPO_ROOT
    result = {
        "schema": "dev-check-v1",
        "model": model or d.config.get("distill.model", "deepseek-v3-0324"),
        "endpoint": d.config.get("distill.base_url"),
        "implementation": file_digest(Path(d.__file__)),
        "runner": file_digest(Path(__file__)),
        "common": file_digest(repo / "src/dianshi_rxndb/utils/common.py"),
        "prompts": {name: file_digest(repo / "prompts" / name) for name in PROMPTS},
    }
    if d.config.get('distill.thinking') is not None:
        result['thinking'] = d.config.get('distill.thinking')
    return result


def paragraph_input(section):
    """Reproduce the native pre-extraction source-line annotation for hashing."""
    section = copy.deepcopy(section)
    content = section.get('content', [])
    lines = [line for item in content if isinstance(item, dict)
             and isinstance(item.get('source_lines'), list) for line in item['source_lines']] if isinstance(content, list) else []
    section['_source_lines'] = sorted(set(lines))
    return section


def verified_baseline_units(baseline_dir, stem, current_identity):
    if baseline_dir is None:
        return {}, None
    directory = Path(baseline_dir)
    root = directory.parent
    manifest = read_json(root / 'run_manifest.json', {})
    trace_path = directory / (stem + '_trace.json')
    trace = read_json(trace_path, {})
    if (manifest.get('run_status') != 'complete' or manifest.get('experiment') != 'B0'
            or manifest.get('patent_id') != stem or manifest.get('failures')):
        raise ValueError('Cannot replay an incomplete or failed baseline')
    for stage, path in ((1, root / 'stage1' / (stem + '.json')), (2, trace_path),
                        (2, directory / (stem + '.json'))):
        relative = str(path.relative_to(root))
        if manifest.get('stages', {}).get(str(stage), {}).get('outputs', {}).get(relative) != file_digest(path):
            raise ValueError('Baseline replay artifact checksum mismatch: ' + relative)
    original = read_json(root / 'stage1' / (stem + '.json'))
    if trace.get('stage1_hash') != digest(original) or digest(trace.get('final')) != digest(read_json(directory / (stem + '.json'))):
        raise ValueError('Baseline trace is disconnected from its stage artifacts')
    for field in ('schema', 'model', 'endpoint', 'prompts'):
        if trace.get('identity', {}).get(field) != current_identity.get(field):
            raise ValueError('Baseline replay has incompatible ' + field)
    units = {}
    if sorted(unit['index'] for unit in trace.get('units', [])) != list(range(len(original))):
        raise ValueError('Baseline lacks complete indexed paragraph results')
    if any(status == 'failed' for values in trace.get('substeps', {}).values() for status in values.values()):
        raise ValueError('Baseline has failed extraction substeps')
    for unit in trace.get('units', []):
        index, key = unit['index'], unit['input_hash']
        if not 0 <= index < len(original) or key != digest(paragraph_input(original[index])):
            raise ValueError('Baseline unit input hash does not match original text')
        if key in units and digest(units[key]) != digest(unit['records']):
            raise ValueError('Ambiguous repeated baseline text unit')
        units[key] = copy.deepcopy(unit['records'])
    return units, file_digest(trace_path)


def start_trace(input_file, output_dir, model, baseline_dir=None):
    value = {"identity": identity(model), "stage1_hash": digest(read_json(input_file)),
             "units": [], "initial": None, "enriched": None, "final": None,
             "substeps": {}, "_path": Path(output_dir) / (Path(input_file).stem + "_trace.json")}
    units, checksum = verified_baseline_units(baseline_dir, Path(input_file).stem, value['identity'])
    value['_baseline_units'] = units
    if checksum:
        value['baseline_unit_replay'] = {'trace_sha256': checksum, 'matching': 'complete paragraph input hash'}
    _trace.set(value)
    record_stage2_trace()


def record_stage2_trace(**fields):
    trace = _trace.get()
    if trace is not None:
        trace.update(copy.deepcopy(fields))
        trace["units"].sort(key=lambda unit: unit.get("index", 0))
        write_json(trace["_path"], {k: v for k, v in trace.items() if not k.startswith('_')})


def _cache_argument(value):
    if isinstance(value, Path):
        return {"sha256": file_digest(value)} if value.is_file() else str(value)
    if isinstance(value, dict):
        return {k: _cache_argument(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [_cache_argument(v) for v in value]
    if isinstance(value, (set, frozenset)):
        return {"set_values": sorted((_cache_argument(v) for v in value), key=digest)}
    return value


def cached_substep(namespace):
    """Preserve each native function's schema and cache only completed substeps."""
    def decorate(function):
        signature = inspect.signature(function)

        @functools.wraps(function)
        async def wrapped(*args, **kwargs):
            bound = signature.bind(*args, **kwargs)
            bound.apply_defaults()
            index = bound.arguments.get("index", 0)
            section = copy.deepcopy(bound.arguments.get("section", bound.arguments.get("entry")))
            payload = {k: _cache_argument(v) for k, v in bound.arguments.items()
                       if k not in ("client", "api_client", "async_logger", "index")}
            key = {"identity": identity(bound.arguments.get("model")), "input": payload}
            store = cache(namespace)
            trace = _trace.get()
            baseline_units = trace.get('_baseline_units', {}) if trace is not None else {}
            baseline_hit = namespace == 'paragraph_units' and digest(section) in baseline_units
            result = copy.deepcopy(baseline_units[digest(section)]) if baseline_hit else (store.get(key) if store else None)
            hit = baseline_hit or result is not None
            if hit:
                result = copy.deepcopy(result)
                if namespace == "reaction_sections":
                    result = tuple(result)
                context = current_runtime()
                if context:
                    counter = 'paragraph_baseline_hits' if baseline_hit else {"paragraph_units": "paragraph_cache_hits",
                               "reaction_sections": "reaction_cache_hits"}.get(namespace, namespace + "_cache_hits")
                    context.stats[counter] += 1
            else:
                error = None
                result = None
                with capture_failures() as failures:
                    try:
                        result = await function(*args, **kwargs)
                    except Exception as caught:
                        error = caught
                        if not failures:
                            failure("stage2", str(caught), index)
                    if result is None and not failures:
                        failure("stage2", namespace + " exhausted retries", index)
                if failures:
                    for item in failures:
                        item.setdefault("namespace", namespace)
                        item.setdefault("unit_index", index)
                        item.setdefault("input_hash", digest(payload))
                    publish_failures(failures)
                    trace = _trace.get()
                    if trace is not None:
                        trace["substeps"].setdefault(namespace, {})[str(index)] = "failed"
                        record_stage2_trace()
                    raise RuntimeError(f"{namespace} failed for unit {index}") from error
                if store:
                    store.put(key, result)
            trace = _trace.get()
            if trace is not None:
                if namespace == "paragraph_units":
                    trace["units"] = [u for u in trace["units"] if u.get("index") != index]
                    trace["units"].append({"index": index, "input_hash": digest(section),
                                           "records": copy.deepcopy(result)})
                trace["substeps"].setdefault(namespace, {})[str(index)] = "baseline" if baseline_hit else ("cached" if hit else "computed")
                record_stage2_trace()
            return result
        return wrapped
    return decorate


async def gather_substeps(tasks, phase, unit="段"):
    """Settle every unit once, retain successful caches, then stop on failure."""
    jobs = [asyncio.create_task(task) for task in tasks]
    with tqdm(total=len(jobs), desc=phase, ncols=100, unit=unit) as progress:
        for job in jobs:
            job.add_done_callback(lambda _: progress.update(1))
        try:
            results = await asyncio.gather(*jobs, return_exceptions=True)
        finally:
            # Also settle cancellation before closing clients or the event loop.
            for job in jobs:
                if not job.done():
                    job.cancel()
            await asyncio.gather(*jobs, return_exceptions=True)
    errors = [value for value in results if isinstance(value, BaseException)]
    if errors:
        raise RuntimeError(f"{phase}: {len(errors)}/{len(jobs)} 个单元失败；成功单元已缓存，停止后续阶段") from errors[0]
    return results
