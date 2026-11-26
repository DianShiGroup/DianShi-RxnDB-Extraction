"""Content-addressed artifacts shared by baseline and ablation runs.

Only request content and results are persisted; credentials are never stored.
Atomic writes and per-request locks allow Slurm jobs to share one cache.
"""

import asyncio
import contextlib
import contextvars
import fcntl
import hashlib
import json
import logging
import os
import re
import tempfile
from functools import lru_cache
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path


def digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
                                    separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def file_digest(path):
    path = Path(path).resolve()
    stat = path.stat()
    return _file_digest(str(path), stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)


@lru_cache(maxsize=512)
def _file_digest(path, size, mtime_ns, ctime_ns):
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(chunk)
    return result.hexdigest()


def read_json(path, default=None):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return default


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write("\n")
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


class DiskCache:
    def __init__(self, root, namespace, read_roots=()):
        self.root = Path(root) / namespace
        self.read_roots = [Path(p) / namespace for p in read_roots]

    def path(self, key):
        hashed = digest(key)
        return self.root / hashed[:2] / (hashed + ".json")

    def get(self, key):
        hashed = digest(key)
        for root in [self.root] + self.read_roots:
            data = read_json(root / hashed[:2] / (hashed + ".json"))
            try:
                valid = (isinstance(data, dict) and data.get("key_hash") == hashed
                         and data.get("value_hash") == digest(data.get("value")))
            except (TypeError, ValueError):
                valid = False
            if valid:
                return data.get("value")
        return None

    def put(self, key, value):
        write_json(self.path(key), {"key_hash": digest(key), "value_hash": digest(value), "value": value})

    @contextlib.asynccontextmanager
    async def lock(self, key):
        path = self.path(key).with_suffix(".lock")
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a") as stream:
            while True:
                try:
                    fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    break
                except BlockingIOError:
                    await asyncio.sleep(0.1)
            try:
                yield
            finally:
                fcntl.flock(stream, fcntl.LOCK_UN)


@dataclass
class RunContext:
    cache_root: Path
    read_cache_roots: tuple = ()
    stats: Counter = field(default_factory=Counter)
    failures: list = field(default_factory=list)
    conversions: list = field(default_factory=list)
    served_models: set = field(default_factory=set)
    allow_legacy: bool = True
    max_concurrent: int = 16
    global_max_concurrent: int | None = None
    request_semaphores: dict = field(default_factory=dict)


_runtime = contextvars.ContextVar("pipeline_runtime", default=None)
_substep_failures = contextvars.ContextVar("substep_failures", default=None)


@contextlib.contextmanager
def runtime(context):
    token = _runtime.set(context)
    try:
        yield context
    finally:
        _runtime.reset(token)


def current_runtime():
    return _runtime.get()


def cache(namespace):
    context = current_runtime()
    return DiskCache(context.cache_root, namespace, context.read_cache_roots) if context else None


def failure(stage, reason, record=None):
    publish_failures([{"stage": stage, "reason": reason, "record": record}])


@contextlib.contextmanager
def capture_failures():
    """Keep failures local to an async substep, including its nested calls."""
    failures = []
    token = _substep_failures.set(failures)
    try:
        yield failures
    finally:
        _substep_failures.reset(token)


def publish_failures(failures):
    context = current_runtime()
    target = _substep_failures.get()
    if target is None:
        target = context.failures if context else None
    if target is not None:
        target.extend(failures)


def parse_response(text):
    """Decode JSON without changing escapes inside string values."""
    if not isinstance(text, str) or not text.strip():
        return None
    cleaned = re.sub(r"^\s*```(?:json)?\s*|\s*```\s*$", "", text, flags=re.I).strip()
    try:
        return json.loads(cleaned)
    except (TypeError, ValueError):
        # Preserve the native ability to accept explanatory text around JSON.
        # Start at the first container; never salvage an inner object from a
        # truncated outer array, which would silently discard other records.
        start = re.search(r"[\[{]", cleaned)
        if start:
            try:
                value, end = json.JSONDecoder().raw_decode(cleaned[start.start():])
                suffix = cleaned[start.start() + end:].strip()
                if not suffix.startswith(("{", "[", ",", "]", "}")):
                    return value
            except ValueError:
                pass
        return None


def valid_json_response(text):
    return isinstance(parse_response(text), (dict, list))


@contextlib.asynccontextmanager
async def global_request_slot(client, context):
    """Cap provider requests across worker processes and asyncio loops."""
    if not context or not context.global_max_concurrent:
        yield
        return
    root = context.cache_root / "request_slots" / digest(str(client.base_url))
    root.mkdir(parents=True, exist_ok=True)
    while True:
        for i in range(context.global_max_concurrent):
            stream = (root / f"{i:03d}.lock").open("a")
            try:
                fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                stream.close()
                continue
            try:
                yield
            finally:
                fcntl.flock(stream, fcntl.LOCK_UN)
                stream.close()
            return
        await asyncio.sleep(0.05)


async def create_chat_with_backoff(client, request, context):
    """Retry rate limits, overloaded gateways and transient network failures."""
    import openai

    for attempt in range(5):
        try:
            if context:
                loop = asyncio.get_running_loop()
                semaphore = context.request_semaphores.setdefault(loop, asyncio.Semaphore(context.max_concurrent))
                async with semaphore:
                    async with global_request_slot(client, context):
                        return await client.chat.completions.create(**request)
            return await client.chat.completions.create(**request)
        except (openai.APIStatusError, openai.APIConnectionError) as error:
            status = getattr(error, "status_code", None)
            if status is not None and status not in (408, 409, 425, 429) and status < 500:
                raise
            if attempt == 4:
                raise
            headers = getattr(getattr(error, "response", None), "headers", {})
            delay = min(60 * 2 ** attempt, 300)
            try:
                if headers.get("retry-after-ms") is not None:
                    delay = max(1.0, float(headers["retry-after-ms"]) / 1000)
                elif headers.get("retry-after") is not None:
                    delay = max(1.0, float(headers["retry-after"]))
            except (ValueError, TypeError):
                pass
            if context:
                counter = "llm_rate_limit_retries" if status == 429 else "llm_transient_error_retries"
                context.stats[counter] += 1
            logging.getLogger("LLMRequests").warning(
                "API error %s; waiting %.1fs before retry %s/4", status or type(error).__name__, delay, attempt + 1)
            await asyncio.sleep(delay)


def configured_chat_request(request):
    """Apply explicit generation mode before hashing every text/name request."""
    from ..core.pipeline_config import config
    mode = config.get('distill.thinking')
    if mode is None or request.get('model') != config.get('distill.model'):
        return request
    if mode not in ('enabled', 'disabled'):
        raise ValueError('distill.thinking must be enabled or disabled')
    return dict(request, extra_body={**request.get('extra_body', {}), 'thinking': {'type': mode}})


async def cached_chat(client, request, validator=valid_json_response):
    """Reuse only schema-accepted responses; transient/invalid responses retry normally."""
    request = configured_chat_request(request)
    context = current_runtime()
    store = cache("llm")
    key = {"schema": 1, "endpoint": str(client.base_url), "request": request}

    async def invoke():
        if context:
            context.stats["llm_requests"] += 1
        response = await create_chat_with_backoff(client, request, context)
        usage = getattr(response, "usage", None)
        if context and usage:
            context.stats["input_tokens"] += getattr(usage, "prompt_tokens", 0) or 0
            context.stats["output_tokens"] += getattr(usage, "completion_tokens", 0) or 0
        choice = response.choices[0]
        text = choice.message.content
        reasoning = getattr(choice.message, 'reasoning_content', None)
        details = getattr(usage, 'completion_tokens_details', None)
        reasoning_tokens = getattr(details, 'reasoning_tokens', 0) or 0
        finish_reason = getattr(choice, 'finish_reason', None)
        if context:
            context.stats['reasoning_tokens'] += reasoning_tokens
            context.stats['reasoning_responses'] += bool(reasoning)
        accepted = validator(text)
        if store and not accepted:
            cache('llm_response_diagnostics').put(key, {
                'request_model': request.get('model'), 'response_model': getattr(response, 'model', None),
                'finish_reason': finish_reason, 'content_chars': len(text or ''),
                'reasoning_chars': len(reasoning or ''), 'reasoning_tokens': reasoning_tokens,
                'completion_tokens': getattr(usage, 'completion_tokens', 0) or 0,
                'thinking': request.get('extra_body', {}).get('thinking')})
        served_model = getattr(response, "model", None) or request.get("model")
        if context and served_model:
            context.served_models.add(served_model)
        if store and accepted:
            store.put(key, {"text": text, "served_model": served_model,
                            "system_fingerprint": getattr(response, "system_fingerprint", None),
                            'reasoning_tokens': reasoning_tokens, 'reasoning_present': bool(reasoning)})
        return text

    if not store:
        return await invoke()
    async with store.lock(key):
        hit = store.get(key)
        if hit and validator(hit.get("text")):
            context.stats["llm_cache_hits"] += 1
            context.stats['reasoning_tokens'] += hit.get('reasoning_tokens', 0)
            context.stats['reasoning_responses'] += bool(hit.get('reasoning_present'))
            if hit.get("served_model"):
                context.served_models.add(hit["served_model"])
            return hit["text"]
        return await invoke()
