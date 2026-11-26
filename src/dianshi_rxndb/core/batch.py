"""Run the selected patent manifest, baseline first, locally or as Slurm arrays."""

import argparse
import csv
import os
import shlex
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from collections import Counter
from pathlib import Path

from dianshi_rxndb.core.experiments import EXPERIMENTS, experiment_id
from dianshi_rxndb.core.pipeline import (DEFAULT_OUTPUT, REPO,
                                                   ReactionExtractionPipeline)
from dianshi_rxndb.utils.artifact_cache import digest, file_digest, read_json, write_json

DEFAULT_MANIFEST = REPO / "examples" / "patents.csv"
DEFAULT_INPUT = REPO / "examples" / "patents"


def load_patents(path, input_root):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    seen = set()
    if not rows:
        raise ValueError("Patent selection is empty")
    for row in rows:
        patent_id = row["patent_id"]
        if patent_id in seen or Path(patent_id).name != patent_id:
            raise ValueError(f"Invalid or duplicated patent ID: {patent_id}")
        seen.add(patent_id)
        source = Path(input_root) / patent_id / row["source_file"]
        if not source.is_file():
            raise FileNotFoundError(source)
    return rows


def pipeline_for(row, phase, options):
    root = Path(options["output_root"])
    return ReactionExtractionPipeline(
        Path(options["input_root"]) / row["patent_id"],
        root / phase / row["patent_id"] / "processed", options.get("config"), phase,
        root / "B0" / row["patent_id"] / "processed", options["cache_dir"],
        options.get("reuse_dirs", []), options.get("force", False) and phase == options["experiment"],
        options.get("legacy_reuse", True),
        preserved_baseline=(options.get("preserved_completed", {}).get("B0", {}).get(row["patent_id"])
                            if phase != "B0" else None),
        preserved_a5=options.get('preserved_completed', {}).get('A5', {}).get(row['patent_id']) if phase == 'A57' else None)


def pipeline_command(row, phase, options):
    root = Path(options["output_root"])
    command = [options["python"], "-m", "dianshi_rxndb.core.pipeline",
               str(Path(options["input_root"]) / row["patent_id"]),
               "--output_dir", str(root / phase / row["patent_id"] / "processed"),
               "--experiment", phase, "--baseline-dir",
               str(root / "B0" / row["patent_id"] / "processed"),
               "--cache-dir", options["cache_dir"]]
    if options.get("config"):
        command.extend(["--config", options["config"]])
    if phase != "B0" and row["patent_id"] in options.get("preserved_completed", {}).get("B0", {}):
        command.extend(["--preserved-baseline-snapshot",
                        str(root / "launches" / "preserved_completed.json")])
    for directory in options.get("reuse_dirs", []):
        command.extend(["--reuse-dir", directory])
    if options.get("force") and phase == options["experiment"]:
        command.append("--force")
    if not options.get("legacy_reuse", True):
        command.append("--no-legacy-reuse")
    return command


def completed_artifact(row, phase, options):
    """Validate completed bytes and counts without assuming the current model/code."""
    root = Path(options["output_root"]) / phase / row["patent_id"] / "processed"
    path = root / "run_manifest.json"
    manifest = read_json(path, {})
    if not isinstance(manifest, dict) or manifest.get("run_status") != "complete":
        return None
    source = Path(options["input_root"]) / row["patent_id"] / row["source_file"]
    if (manifest.get("experiment") != phase or manifest.get("patent_id") != row["patent_id"]
            or manifest.get("source_sha256") != file_digest(source)):
        raise ValueError(f"Completed result has incompatible provenance: {phase}/{row['patent_id']}")
    for stage in range(1, 6):
        outputs = manifest.get("stages", {}).get(str(stage), {}).get("outputs", {})
        if not outputs:
            raise ValueError(f"Completed result lacks stage {stage}: {row['patent_id']}")
        for relative, checksum in outputs.items():
            artifact = (root / relative).resolve()
            if (not artifact.is_relative_to(root.resolve()) or not artifact.is_file()
                    or file_digest(artifact) != checksum):
                raise ValueError(f"Completed artifact changed: {artifact}")
    final = read_json(root / "stage5" / (row["patent_id"] + "_full.json"))
    if not isinstance(final, list) or any(not isinstance(r, dict) for r in final):
        raise ValueError(f"Completed final result is invalid: {row['patent_id']}")
    t, s = len(final), sum(r.get("atom_mapping_status") == "success" for r in final)
    if (manifest.get("T"), manifest.get("S")) != (t, s):
        raise ValueError(f"Completed T/S mismatch: {row['patent_id']}")
    return {"manifest_hash": file_digest(path), "source_hash": file_digest(source),
            "T": t, "S": s, "model": manifest.get("llm", {}).get("model")}


def preserve_completed(rows, phases, options, persist=True):
    """An explicit user policy freezes complete results across model changes."""
    path = Path(options["output_root"]) / "launches" / "preserved_completed.json"
    saved = read_json(path, {})
    if not isinstance(saved, dict):
        raise ValueError("Invalid preserved completion snapshot")
    snapshot = {phase: dict(saved.get(phase, {})) for phase in phases}
    for phase in phases:
        for row in rows:
            record = completed_artifact(row, phase, options)
            previous = snapshot[phase].get(row["patent_id"])
            if previous and record != previous:
                raise ValueError(f"Preserved completed result changed; refusing rerun: {phase}/{row['patent_id']}")
            if record:
                snapshot[phase][row["patent_id"]] = record
    options["preserved_completed"] = snapshot
    if persist:
        write_json(path, dict(saved, **snapshot))
    return snapshot


def preserved_result(row, phase, options):
    record = options.get("preserved_completed", {}).get(phase, {}).get(row["patent_id"])
    if not record:
        return None
    try:
        if completed_artifact(row, phase, options) == record:
            return "complete", record["T"], record["S"]
    except (OSError, ValueError, TypeError, KeyError):
        pass
    return "preserved_changed", None, None


def result_for(row, phase, options):
    preserved = preserved_result(row, phase, options)
    if preserved is not None:
        return preserved
    try:
        pipeline = pipeline_for(row, phase, options)
    except (OSError, ValueError):
        return "incompatible_input", None, None
    manifest = read_json(pipeline.output_dir / "run_manifest.json", {})
    if not isinstance(manifest, dict):
        return "stale", None, None
    if pipeline.is_complete():
        return "complete", manifest["T"], manifest["S"]
    status = "failed" if manifest.get("run_status") == "failed" else (
        "stale" if manifest else "missing")
    return status, None, None


def collect(rows, phase, options):
    root = Path(options["output_root"]) / "reports"
    root.mkdir(parents=True, exist_ok=True)
    details, paired = [], []
    for row in rows:
        status, t, s = result_for(row, phase, options)
        baseline_status, bt, bs = result_for(row, "B0", options)
        pair_ok = status == baseline_status == "complete"
        item = {"patent_id": row["patent_id"], "input_format": row.get("source_format", ""),
                "variant": phase, "run_status": status, "T": t, "S": s,
                "baseline_status": baseline_status, "B0_T": bt, "B0_S": bs,
                "delta_T": t - bt if pair_ok else None,
                "delta_S": s - bs if pair_ok else None}
        manifest = read_json(Path(options["output_root"]) / phase / row["patent_id"] / "processed" / "run_manifest.json", {})
        item["model"] = manifest.get("llm", {}).get("model") if isinstance(manifest, dict) else None
        item["preserved_completed"] = row["patent_id"] in options.get("preserved_completed", {}).get(phase, {})
        details.append(item)
        if pair_ok:
            paired.append(item)
    with (root / (phase + "_per_patent.csv")).open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(details[0]))
        writer.writeheader()
        writer.writerows(details)
    completed = [item for item in details if item["run_status"] == "complete"]
    summary = {
        "experiment": phase, "requested_patents": len(rows), "completed_patents": len(completed),
        "paired_patents": len(paired),
        "completed_totals": {"T": sum(r["T"] for r in completed), "S": sum(r["S"] for r in completed)},
        "paired_totals": {"T": sum(r["T"] for r in paired), "S": sum(r["S"] for r in paired)},
        "paired_baseline": {"T": sum(r["B0_T"] for r in paired), "S": sum(r["B0_S"] for r in paired)},
        "paired_delta": {"T": sum(r["delta_T"] for r in paired), "S": sum(r["delta_S"] for r in paired)},
        "completed_model_counts": dict(Counter(r["model"] or "unknown" for r in completed)),
        "unfinished": [{"patent_id": r["patent_id"], "status": r["run_status"]}
                       for r in details if r["run_status"] != "complete"],
    }
    write_json(root / (phase + "_summary.json"), summary)
    print(f"{phase}: 完成 {len(completed)}/{len(rows)}，配对 {len(paired)}，"
          f"T={summary['completed_totals']['T']}，S={summary['completed_totals']['S']}")
    return summary


def missing_indices(rows, phase, options):
    force = options.get("force") and phase == options["experiment"]
    preserved = options.get("preserved_completed", {}).get(phase, {})
    return [i for i, row in enumerate(rows) if row["patent_id"] not in preserved
            and (force or not pipeline_for(row, phase, options).is_complete())]


def run_one(row, phase, options):
    preserved = preserved_result(row, phase, options)
    if preserved is not None:
        print(f"{phase} {row['patent_id']}: 保留已完成结果，{preserved[0]}")
        return 0 if preserved[0] == "complete" else 1
    log = Path(options["output_root"]) / "logs" / phase / (row["patent_id"] + ".log")
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("a", encoding="utf-8") as stream:
        result = subprocess.run(pipeline_command(row, phase, options), cwd=REPO,
                                stdout=stream, stderr=subprocess.STDOUT)
    print(f"{phase} {row['patent_id']}: {'完成' if result.returncode == 0 else '失败'}，日志 {log}")
    return result.returncode


def run_local(rows, phases, options, workers):
    for phase in phases:
        indices = missing_indices(rows, phase, options)
        print(f"{phase}: 复用 {len(rows) - len(indices)} 篇，执行 {len(indices)} 篇")
        failures = []
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = {pool.submit(run_one, rows[i], phase, options): i for i in indices}
            for future in as_completed(futures):
                if future.result() != 0:
                    failures.append(futures[future])
        summary = collect(rows, phase, options)
        if failures or summary["completed_patents"] != len(rows):
            print(f"{phase} 尚未完整完成；修复后重跑同一命令即可续跑。")
            return 1
    return 0


def launch_fingerprint(options):
    # No credentials are serialized. Worker code/input changes invalidate queued work.
    files = [REPO / p for p in (
        "src/dianshi_rxndb/core/batch.py", "src/dianshi_rxndb/core/pipeline.py", "src/dianshi_rxndb/core/experiments.py",
        "src/dianshi_rxndb/utils/artifact_cache.py", "src/dianshi_rxndb/utils/common.py", "src/dianshi_rxndb/processors/text/patent_parser.py",
        "src/dianshi_rxndb/processors/text/reaction_extractor.py", "src/dianshi_rxndb/processors/text/extraction_runner.py",
        "src/dianshi_rxndb/processors/text/record_filter.py", "src/dianshi_rxndb/processors/molecule/structure_resolver.py",
        "src/dianshi_rxndb/processors/molecule/atom_mapping_processor.py")]
    files.extend(sorted((REPO / "prompts").glob("*.txt")))
    from dianshi_rxndb.core.config import PipelineConfig
    config = PipelineConfig(Path(options["config"]) if options.get("config") else None)
    semantic = {key: config.get(key) for key in (
        "distill.model", "distill.base_url", "distill.enable_token_stats", "distill.max_concurrent",
        "distill.global_max_concurrent",
        "filter.max_concurrent", "iupac_conversion.batch_size", "atom_mapping.batch_size")}
    opsin = Path(config["paths.opsin_jar"])
    return digest({"files": {str(p.relative_to(REPO)): file_digest(p) for p in files},
                   "config": semantic, "opsin": file_digest(opsin) if opsin.exists() else "missing"})


def submit_slurm(rows, phases, options, workers, partition, gpus):
    spec = {"rows": rows, "options": options, "fingerprint": launch_fingerprint(options),
            "sources": {r["patent_id"]: file_digest(Path(options["input_root"]) / r["patent_id"] / r["source_file"])
                        for r in rows}}
    launch_dir = Path(options["output_root"]) / "launches" / options["experiment"] / digest(spec)[:16]
    launch_dir.mkdir(parents=True, exist_ok=True)
    spec_path = launch_dir / "spec.json"
    write_json(spec_path, spec)
    log_dir = Path(options["output_root"]) / "logs" / "slurm"
    log_dir.mkdir(parents=True, exist_ok=True)
    previous = None
    for phase in phases:
        indices = missing_indices(rows, phase, options)
        if not indices and previous is None:
            print(f"{phase}: {len(rows)} 篇检查点一致，全部复用")
            collect(rows, phase, options)
            continue
        # If B0 needs completion, every stale variant is scheduled behind it.
        if not indices:
            indices = list(range(len(rows)))
        worker = [options["python"], "-m", "dianshi_rxndb.core.batch", "--worker-spec", str(spec_path),
                  "--phase", phase]
        command = ["sbatch", "--parsable", "--chdir", str(REPO),
                   "--array", ",".join(map(str, indices)) + f"%{workers}",
                   "--output", str(log_dir / (phase + "_%A_%a.out")),
                   "--error", str(log_dir / (phase + "_%A_%a.err")),
                   "--kill-on-invalid-dep=yes", "--wrap", shlex.join(worker)]
        if partition:
            command.extend(["--partition", partition])
        if gpus:
            command.extend(["--gres", f"gpu:{gpus}"])
        if previous:
            command.extend(["--dependency", "afterok:" + previous])
        submitted = subprocess.run(command, cwd=REPO, check=True, capture_output=True, text=True)
        job = submitted.stdout.strip().split(";")[0]
        if not job.isdigit():
            raise RuntimeError(f"Unexpected sbatch job ID: {job}")
        collector = [options["python"], "-m", "dianshi_rxndb.core.batch", "--worker-spec", str(spec_path),
                     "--phase", phase, "--collect"]
        subprocess.run(["sbatch", "--parsable"] + (["--partition", partition] if partition else []) + ["--chdir", str(REPO),
                        "--dependency", "afterany:" + job, "--output", str(log_dir / (phase + "_collect_%j.out")),
                        "--wrap", shlex.join(collector)], cwd=REPO, check=True, capture_output=True, text=True)
        print(f"{phase}: 已提交 {len(indices)} 篇，Slurm array {job}，并行上限 {workers}")
        previous = job
    print(f"运行说明保存在 {spec_path}；结果自动写入 {Path(options['output_root']) / 'reports'}")
    return 0


def worker(spec_path, phase, index, collect_only):
    spec = read_json(spec_path)
    if not spec or spec.get("fingerprint") != launch_fingerprint(spec["options"]):
        raise RuntimeError("Queued job code/config changed; submit a new run instead")
    rows, options = spec["rows"], spec["options"]
    if collect_only:
        summary = collect(rows, phase, options)
        return 0 if summary["completed_patents"] == len(rows) else 1
    if index is None:
        value = os.environ.get("SLURM_ARRAY_TASK_ID")
        if value is None:
            raise ValueError("Worker requires --task-index or SLURM_ARRAY_TASK_ID")
        index = int(value)
    if not 0 <= index < len(rows):
        raise ValueError("Invalid task index")
    row = rows[index]
    source = Path(options["input_root"]) / row["patent_id"] / row["source_file"]
    if file_digest(source) != spec["sources"][row["patent_id"]]:
        raise RuntimeError(f"Queued patent input changed: {row['patent_id']}")
    return run_one(row, phase, options)


def main():
    from dianshi_rxndb.cli import load_environment
    load_environment()
    parser = argparse.ArgumentParser(description="Batch extraction from a CSV patent manifest; baseline B0 runs first.")
    parser.add_argument("experiment_id", nargs="?", type=experiment_id)
    parser.add_argument("--experiment", type=experiment_id)
    parser.add_argument("--manifest", default=str(DEFAULT_MANIFEST))
    parser.add_argument("--input-root", default=str(DEFAULT_INPUT))
    parser.add_argument("--output-root", default=str(DEFAULT_OUTPUT))
    parser.add_argument("--cache-dir")
    parser.add_argument("--config", default=str(REPO / "configs/default.json"))
    parser.add_argument("--reuse-dir", action="append", default=[])
    parser.add_argument("--executor", choices=("auto", "local", "slurm"), default="local")
    parser.add_argument("--workers", "--max-parallel", type=int)
    parser.add_argument("--partition", default=None, help="Slurm partition; omit to use the cluster default.")
    parser.add_argument("--gpus", type=int, default=0,
                        help="GPUs per Slurm worker (default: 0 for CPU mapping).")
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--keep-completed", action="store_true",
                        help="Preserve hash-verified completed results across model/code changes.")
    parser.add_argument("--no-legacy-reuse", action="store_true")
    parser.add_argument("--dry-run", action="store_true", help="Preview commands without submitting jobs or calling APIs.")
    parser.add_argument("--collect", action="store_true", help="Verify and summarize existing results only.")
    parser.add_argument("--worker-spec", help=argparse.SUPPRESS)
    parser.add_argument("--phase", type=experiment_id, help=argparse.SUPPRESS)
    parser.add_argument("--task-index", type=int, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.workers is not None and args.workers < 1:
        parser.error("--workers must be positive")
    if args.gpus < 0:
        parser.error("--gpus must be non-negative")
    if args.force and args.keep_completed:
        parser.error("--force cannot be combined with --keep-completed")
    if args.experiment and args.experiment_id and args.experiment != args.experiment_id:
        parser.error("Conflicting experiment IDs")
    try:
        if args.worker_spec:
            if not args.phase:
                parser.error("--worker-spec requires --phase")
            return worker(args.worker_spec, args.phase, args.task_index, args.collect)
        phase = args.experiment or args.experiment_id or "B0"
        output_root = Path(args.output_root).resolve()
        python_bin = shutil.which(args.python) or str(Path(args.python).resolve())
        options = {"experiment": phase, "python": python_bin,
                   "manifest": str(Path(args.manifest).resolve()),
                   "input_root": str(Path(args.input_root).resolve()), "output_root": str(output_root),
                   "cache_dir": str(Path(args.cache_dir).resolve() if args.cache_dir else output_root / ".cache"),
                   "config": str(Path(args.config).resolve()) if args.config else None,
                   "reuse_dirs": [str(Path(p).resolve()) for p in args.reuse_dir],
                   "force": args.force, "legacy_reuse": not args.no_legacy_reuse}
        rows = load_patents(options["manifest"], options["input_root"])
        phases = ["B0"] if phase == "B0" else (["B0", "A5", phase] if phase == 'A57' else ["B0", phase])
        if args.keep_completed:
            preserve_completed(rows, phases, options, persist=not args.dry_run)
        executor = args.executor
        if executor == "auto":
            executor = "slurm" if shutil.which("sbatch") else "local"
        workers = args.workers or (10 if executor == "slurm" else 1)
        if args.collect:
            collect(rows, "B0", options)
            summary = collect(rows, phase, options) if phase != "B0" else result_summary(options, "B0")
            return 0 if summary["completed_patents"] == len(rows) else 1
        print(f"实验 {phase}（{EXPERIMENTS[phase].label}），{len(rows)} 篇；顺序 {' → '.join(phases)}")
        if args.dry_run:
            for current in phases:
                indices = missing_indices(rows, current, options)
                print(f"{current}: 已完成且可复用 {len(rows) - len(indices)}，待执行 {len(indices)}")
                if indices:
                    print("示例命令：" + shlex.join(pipeline_command(rows[indices[0]], current, options)))
            print(f"执行方式 {executor}，并行上限 {workers}；预览未提交任务或调用 API。")
            return 0
        if executor == "local":
            return run_local(rows, phases, options, workers)
        return submit_slurm(rows, phases, options, workers, args.partition, args.gpus)
    except Exception as error:
        print(f"批量任务未完成：{error}", file=sys.stderr)
        return 1


def result_summary(options, phase):
    return read_json(Path(options["output_root"]) / "reports" / (phase + "_summary.json"))


if __name__ == "__main__":
    raise SystemExit(main())
