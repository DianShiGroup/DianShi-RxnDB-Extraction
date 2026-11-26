"""Observe Stage 2 artifacts and caches without making API requests or changing outputs."""

import argparse
import os
import sys
import time
from datetime import datetime
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from dianshi_rxndb.utils.artifact_cache import DiskCache, RunContext, digest, read_json, runtime
from dianshi_rxndb.cli import load_environment


def current_identity(config_file, cache_root, allow_legacy):
    from dianshi_rxndb.core.config import PipelineConfig, config
    config.config = PipelineConfig(Path(config_file)).config
    from dianshi_rxndb.processors.text.extraction_runner import identity
    with runtime(RunContext(Path(cache_root), allow_legacy=allow_legacy)):
        return identity()


def stage2_progress(processed, cache_root, identity=None):
    processed = Path(processed)
    manifest = read_json(processed / "run_manifest.json", {})
    name = manifest.get("patent_id", processed.parent.name)
    units = read_json(processed / "stage1" / (name + ".json"), [])
    trace = read_json(processed / "stage2" / (name + "_trace.json"), {})
    units = units if isinstance(units, list) else []
    trace = trace if isinstance(trace, dict) else {}
    recorded = manifest.get("stages", {})
    stage2_done = "2" in recorded
    matching_trace = (trace.get("stage1_hash") == digest(units)
                      and (stage2_done or identity is None or trace.get("identity") == identity))
    if not matching_trace:
        trace = {}
    env = trace.get("identity") if matching_trace else identity
    initial_ready = matching_trace and isinstance(trace.get("initial"), list)
    cache_root = Path(manifest.get("cache_dir") or cache_root)
    initial_done = len(units) if initial_ready or stage2_done else 0
    if not initial_ready and not stage2_done and env:
        store = DiskCache(cache_root, "paragraph_units")
        initial_done = sum(store.get({"identity": env, "unit": digest(unit)}) is not None
                           for unit in units)
    native_trace = trace.get("identity", {}).get("schema") == "dev-check-v1" if isinstance(trace.get("identity"), dict) else False
    if native_trace and not initial_ready and not stage2_done:
        initial_done = min(len(units), len(trace.get("substeps", {}).get("paragraph_units", {})))
    enriched = trace.get("enriched")
    fusion = "完成" if isinstance(enriched, list) or stage2_done else (
        "进行中" if initial_ready else "等待初始提取")
    sections = enriched if isinstance(enriched, list) else trace.get("initial", [])
    sections = sections if isinstance(sections, list) else []
    reactions_done = 0
    if isinstance(trace.get("final"), list):
        reactions_done = len(trace["final"])
    elif stage2_done:
        final = read_json(processed / "stage2" / (name + ".json"), [])
        reactions_done = len(final) if isinstance(final, list) else 0
    elif isinstance(enriched, list) and env:
        store = DiskCache(cache_root, "reaction_sections")
        reactions_done = sum(store.get({"identity": env, "section": section}) is not None
                             for section in sections)
    if native_trace and not isinstance(trace.get("final"), list) and not stage2_done:
        reactions_done = len(trace.get("substeps", {}).get("reaction_sections", {}))
    if native_trace and initial_done == len(units) and not initial_ready and units:
        fusion = "等待关键词/通用方法"
    extras = {}
    if native_trace:
        extras = {"keyword_done": len(trace.get("substeps", {}).get("keyword_units", {})),
                  "keyword_total": trace.get("keyword_total", 0),
                  "method_done": len(trace.get("substeps", {}).get("method_units", {})),
                  "method_total": trace.get("method_total", 0)}
    next_stage = min(5, max((int(s) for s in recorded), default=0) + 1)
    current = "已完成" if manifest.get("run_status") == "complete" else (
        "失败" if manifest.get("run_status") == "failed" else f"Stage {next_stage}")
    return {"patent": name, "initial_done": initial_done, "initial_total": len(units),
            "fusion": fusion, "reaction_done": reactions_done, "reaction_total": len(sections),
            "current": current, "stage2_done": stage2_done, **extras}


def active_workers(output_root, proc_root="/proc"):
    output_root = Path(output_root).resolve()
    workers = []
    for process in Path(proc_root).iterdir():
        if not process.name.isdecimal():
            continue
        try:
            # /proc preserves argument boundaries. ps output is not shell-quoted,
            # so shlex cannot safely parse spaces or literal/unmatched quotes.
            raw_args = (process / "cmdline").read_bytes().split(b"\0")
            if raw_args[-1] == b"":
                raw_args.pop()
            args = [os.fsdecode(value) for value in raw_args]
            if "-m" not in args or args[args.index("-m") + 1] != "dianshi_rxndb.core.pipeline":
                continue
            if "--output_dir" not in args:
                continue
            processed = Path(args[args.index("--output_dir") + 1]).resolve()
            config = args[args.index("--config") + 1] if "--config" in args else None
        except (OSError, ValueError, IndexError):
            # Processes can exit or become unreadable between listing and read.
            continue
        if not processed.is_relative_to(output_root):
            continue
        workers.append({"pid": int(process.name), "processed": processed, "config": config,
                        "allow_legacy": "--no-legacy-reuse" not in args})
    return workers


def format_progress(value):
    extra = (f" | 关键词 {value['keyword_done']}/{value['keyword_total']}"
             f" | 通用方法 {value['method_done']}/{value['method_total']}") if 'keyword_done' in value else ""
    return (f"[Stage2进度] {value['patent']} | 初始提取 {value['initial_done']}/{value['initial_total']}"
            f"{extra} | procedure融合 {value['fusion']}"
            f" | 反应字段提取 {value['reaction_done']}/{value['reaction_total']}"
            f" | 当前 {value['current']}")


def main():
    load_environment()
    parser = argparse.ArgumentParser(description="只读 Stage 2 进度：不调用 API，不重启管线")
    parser.add_argument("--output-root", default=str(REPO / "outputs/batch"))
    parser.add_argument("--patent", help="查看指定专利，包括已完成的专利")
    parser.add_argument("--watch", action="store_true")
    parser.add_argument("--write-logs", action="store_true", help="将变化的计数追加至单篇日志")
    parser.add_argument("--interval", type=float, default=5)
    parser.add_argument("--follow-pid", type=int, help="指定批量进程结束后自动退出")
    args = parser.parse_args()
    if args.interval < 1:
        parser.error("--interval must be at least 1 second")
    root = Path(args.output_root).resolve()
    previous = {}
    while True:
        if args.follow_pid:
            command = Path(f"/proc/{args.follow_pid}/cmdline")
            try:
                alive = b"dianshi_rxndb.core.batch" in command.read_bytes()
            except OSError:
                alive = False
            if not alive:
                print("批量进程已结束，进度监视退出。", flush=True)
                return 0
        workers = active_workers(root)
        selected = workers
        if args.patent:
            processed = root / "B0" / args.patent / "processed"
            selected = [w for w in workers if w["processed"] == processed]
            if not selected:
                selected = [{"processed": processed, "pid": None, "config": None, "allow_legacy": False}]
        print(datetime.now().strftime("%Y-%m-%d %H:%M:%S"), f"活跃专利 {len(workers)}", flush=True)
        for worker in selected:
            manifest = read_json(worker["processed"] / "run_manifest.json", {})
            cache_root = manifest.get("cache_dir") or root / ".cache"
            env = None
            if worker["config"]:
                env = current_identity(worker["config"], cache_root, worker["allow_legacy"])
            value = stage2_progress(worker["processed"], cache_root, env)
            message = format_progress(value)
            print(message, flush=True)
            phase = worker["processed"].parent.parent.name
            key = (phase, value["patent"])
            if args.write_logs and previous.get(key) != value:
                log = root / "logs" / phase / (value["patent"] + ".log")
                log.parent.mkdir(parents=True, exist_ok=True)
                with log.open("a", encoding="utf-8") as stream:
                    stream.write(datetime.now().strftime("%Y-%m-%d %H:%M:%S") + " - " + message + "\n")
            previous[key] = value
        if not args.watch:
            return 0
        time.sleep(args.interval)


if __name__ == "__main__":
    raise SystemExit(main())
