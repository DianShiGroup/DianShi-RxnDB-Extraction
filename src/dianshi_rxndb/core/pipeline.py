"""Resumable full pipeline and reviewed ablation branches (B0 by default)."""

import argparse
import contextlib
import copy
import fcntl
import logging
import re
import shutil
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from dianshi_rxndb.paths import REPO_ROOT

from dianshi_rxndb.core.experiments import EXPERIMENTS, experiment_id
from dianshi_rxndb.core.config import PipelineConfig, config as shared_config
from dianshi_rxndb.processors.text.patent_parser import find_patent_source, process_patent_file
from dianshi_rxndb.utils.artifact_cache import (RunContext, digest, file_digest, read_json,
                                      runtime, write_json)
from dianshi_rxndb.utils.common import setup_logger

REPO = REPO_ROOT
DEFAULT_OUTPUT = REPO / "outputs" / "batch"


def package_version(name):
    try:
        return version(name)
    except PackageNotFoundError:
        return "not-installed"


def list_json(path):
    value = read_json(path)
    if not isinstance(value, list):
        raise ValueError(f"Expected a JSON list: {path}")
    return value


def stage_file(root, stem, stage):
    return Path(root) / f"stage{stage}" / (stem + ("_full" if stage == 5 else "") + ".json")


def complete_manifest(root):
    manifest = read_json(Path(root) / "run_manifest.json", {})
    return isinstance(manifest, dict) and manifest.get("run_status") == "complete"


class ReactionExtractionPipeline:
    def __init__(self, input_dir, output_dir=None, config_file=None, experiment="B0",
                 baseline_dir=None, cache_dir=None, reuse_dirs=None, force=False,
                 legacy_reuse=True, *, model=None, idt_dir=None, preserved_baseline=None, preserved_a5=None):
        input_path = Path(input_dir).expanduser().resolve()
        self.source = find_patent_source(input_path)
        self.input_dir = input_path.parent if input_path.is_file() else input_path
        if self.source is None:
            raise FileNotFoundError(f"No XML/TXT/SGM source in {self.input_dir}")
        self.stem = self.source.stem
        self.experiment = EXPERIMENTS[experiment_id(experiment)]
        self.config_file = config_file
        if config_file and not Path(config_file).is_file():
            raise FileNotFoundError(f"Configuration file does not exist: {config_file}")
        self.config = PipelineConfig(Path(config_file) if config_file else None, base_dir=REPO)
        if model:
            self.config.set("distill.model", model)
        if idt_dir:
            self.config.set("paths.idt_dir", str(Path(idt_dir).resolve()))
        shared_config.config = self.config.config
        self.output_dir = Path(output_dir).resolve() if output_dir else (
            REPO / "outputs" / self.stem if self.experiment.id == "B0" else
            DEFAULT_OUTPUT / self.experiment.id / self.stem / "processed")
        self.baseline_dir = Path(baseline_dir).resolve() if baseline_dir else (
            self.output_dir if self.experiment.id == "B0" else
            DEFAULT_OUTPUT / "B0" / self.stem / "processed")
        if self.experiment.id != "B0" and self.output_dir == self.baseline_dir:
            raise ValueError("Ablation output must not overwrite the baseline directory")
        self.cache_dir = Path(cache_dir).resolve() if cache_dir else REPO / "outputs" / ".cache"
        self.reuse_dirs = [Path(p).resolve() for p in (reuse_dirs or [])]
        self.force = force
        # Unsigned main checkpoints have incompatible prompts/schema on dev/check.
        self.legacy_reuse = False
        self.stage_dirs = {f"stage{i}": self.output_dir / f"stage{i}" for i in range(1, 6)}
        self.context = RunContext(self.cache_dir)
        self.logger = logging.getLogger("MoleculePipeline")
        self.manifest = {}
        self.preserved_baseline = preserved_baseline
        self.preserved_a5 = preserved_a5

    def _validate_preserved_baseline(self):
        """Verify the explicitly frozen baseline before using its unchanged prefix."""
        return self._validate_preserved_result(self.baseline_dir, self.preserved_baseline, 'B0')

    def _validate_preserved_result(self, root, record, phase):
        if record is None:
            return False
        root = Path(root).resolve()
        path = root / "run_manifest.json"
        manifest = read_json(path, {})
        if (file_digest(path) != record.get("manifest_hash") or
                file_digest(self.source) != record.get("source_hash") or
                manifest.get("run_status") != "complete" or manifest.get("experiment") != phase or
                manifest.get("patent_id") != self.stem or manifest.get("failures") or
                manifest.get("source_sha256") != record.get("source_hash")):
            raise ValueError(f"Preserved baseline changed: {self.stem}")
        for stage in range(1, 6):
            outputs = manifest.get("stages", {}).get(str(stage), {}).get("outputs", {})
            if not outputs:
                raise ValueError(f"Preserved baseline lacks stage {stage}: {self.stem}")
            for relative, checksum in outputs.items():
                artifact = (root / relative).resolve()
                if not artifact.is_relative_to(root) or file_digest(artifact) != checksum:
                    raise ValueError(f"Preserved baseline artifact changed: {artifact}")
        final = list_json(stage_file(root, self.stem, 5))
        t, s = len(final), sum(r.get("atom_mapping_status") == "success" for r in final)
        if (t, s) != (record.get("T"), record.get("S")):
            raise ValueError(f"Preserved baseline T/S changed: {self.stem}")
        return True

    def _idt_digest(self):
        root = self.config.get("paths.idt_dir")
        path = Path(root) / (self.stem + ".json") if root else None
        return file_digest(path) if path and path.is_file() else None

    def _model_identity(self):
        identity = {"model": self.config.get("distill.model"),
                "endpoint": self.config.get("distill.base_url"),
                "temperature": 0, "max_tokens": 8192,
                "token_stats": self.config.get("distill.enable_token_stats", False)}
        if self.config.get('distill.thinking') is not None:
            identity['thinking'] = self.config.get('distill.thinking')
        return identity

    def _signature(self, stage, input_path):
        files = {
            1: ["src/dianshi_rxndb/processors/text/patent_parser.py",
                "src/dianshi_rxndb/processors/text/xml_parser.py", "src/dianshi_rxndb/processors/text/sgml_parser.py",
                "src/dianshi_rxndb/processors/text/patn_parser.py", "prompts/extract_experimental_records.txt"],
            2: ["src/dianshi_rxndb/processors/text/reaction_extractor.py", "src/dianshi_rxndb/processors/text/extraction_runner.py",
                "prompts/extract_experimental_records.txt", "prompts/extract_reaction_fields.txt", "prompts/review_reaction_fields.txt",
                "prompts/extract_procedure_references.txt", "prompts/extract_general_procedures.txt", "prompts/fuse_referenced_procedures.txt", "prompts/match_general_procedures.txt"],
            3: ["src/dianshi_rxndb/processors/text/record_filter.py", "src/dianshi_rxndb/processors/procedure_utils.py"],
            4: ["src/dianshi_rxndb/processors/molecule/structure_resolver.py",
                "src/dianshi_rxndb/processors/molecule/merged_name_smiles_mapping.json",
                "prompts/generate_chemical_synonyms.txt"],
            5: ["src/dianshi_rxndb/processors/molecule/atom_mapping_processor.py", "src/dianshi_rxndb/processors/molecule/post_processor.py",
                "src/dianshi_rxndb/utils/structure_helpers.py", "src/dianshi_rxndb/processors/procedure_utils.py", "src/dianshi_rxndb/utils/reaction_grade.py"],
        }[stage]
        if stage == 1:
            files += [str(path.relative_to(REPO)) for directory in ("dtds", "entities")
                      for path in sorted((REPO / directory).rglob("*")) if path.is_file()]
        files += ["src/dianshi_rxndb/utils/artifact_cache.py", "src/dianshi_rxndb/core/config.py"]
        if stage >= 2:
            files = files + ["src/dianshi_rxndb/utils/common.py"]
        identity = {"schema": "dev-check-v1", "stage": stage,
                    "input": file_digest(input_path) if stage == 1 else digest(list_json(input_path)),
                    "implementation": {f: file_digest(REPO / f) for f in files}}
        if stage == 1:
            identity["other_headings"] = self.experiment.other_headings
        elif stage in (2, 3):
            identity["llm"] = self._model_identity()
            identity["legacy_policy"] = self.legacy_reuse
            if stage == 2:
                identity["fusion"] = self.experiment.fusion
        elif stage == 4:
            opsin = Path(self.config["paths.opsin_jar"])
            identity.update({"opsin": file_digest(opsin) if opsin.exists() else "missing",
                             "rdkit": package_version("rdkit"),
                             "pubchempy": package_version("pubchempy"),
                             "cross_record_mapping": self.experiment.cross_record_mapping,
                             "idt_structures": self.experiment.idt_structures,
                             "pubchem": self.experiment.pubchem,
                             "batch_size": self.config["iupac_conversion.batch_size"],
                             "stage2": digest(list_json(stage_file(self.output_dir, self.stem, 2))),
                             "llm": self._model_identity(),
                             "idt": self._idt_digest()})
        elif stage == 5:
            identity.update({"extra_search": self.experiment.extra_search,
                             "use_cpu": self.config.get("atom_mapping.use_cpu", True),
                             "confidence_threshold": self.config.get("atom_mapping.confidence_threshold", 0.01),
                             "batch_size": self.config.get("atom_mapping.batch_size", 32),
                             "packages": {p: package_version(p) for p in
                                          ("rxnmapper", "rdkit", "torch", "transformers")}})
        return digest(identity)

    def _valid_stage(self, root, stage, signature):
        root = Path(root)
        manifest = read_json(root / "run_manifest.json", {})
        if not isinstance(manifest, dict) or not isinstance(manifest.get("stages"), dict):
            return False
        entry = manifest["stages"].get(str(stage), {})
        if (not isinstance(entry, dict) or entry.get("signature") != signature
                or not isinstance(entry.get("outputs"), dict) or not entry["outputs"]):
            return False
        for relative, checksum in entry["outputs"].items():
            path = root / relative
            if not path.is_file() or file_digest(path) != checksum:
                return False
        try:
            list_json(stage_file(root, self.stem, stage))
        except ValueError:
            return False
        return True

    def _record_stage(self, stage, signature, origin="computed"):
        directory = self.stage_dirs[f"stage{stage}"]
        # Only this patent's checkpoint files, never a glob-selected latest JSON.
        outputs = [p for p in directory.glob(self.stem + "*.json") if p.is_file()]
        self.manifest["stages"][str(stage)] = {
            "signature": signature, "origin": origin,
            "outputs": {str(p.relative_to(self.output_dir)): file_digest(p) for p in outputs},
        }
        if origin == "computed":
            self.manifest.get("legacy_sources", {}).pop(str(stage), None)
        write_json(self.output_dir / "run_manifest.json", self.manifest)

    def _copy_stage(self, root, stage, signature):
        source_manifest = read_json(Path(root) / "run_manifest.json")
        entry = source_manifest["stages"][str(stage)]
        for relative in entry["outputs"]:
            destination = self.output_dir / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(Path(root) / relative, destination)
        legacy = source_manifest.get("legacy_sources", {}).get(str(stage))
        if legacy:
            self.manifest.setdefault("legacy_sources", {})[str(stage)] = legacy
        else:
            self.manifest.get("legacy_sources", {}).pop(str(stage), None)
        self._record_stage(stage, signature, "reused:" + str(root))
        self.context.stats["stages_reused"] += 1

    def _legacy_candidates(self):
        roots = [self.output_dir, self.input_dir / "processed",
                 REPO / "outputs_test" / self.stem / "processed",
                 REPO / "outputs_test" / self.stem]
        for root in self.reuse_dirs:
            roots.extend([root, root / self.stem / "processed", root / self.stem])
        seen = set()
        for root in roots:
            root = root.resolve()
            if root not in seen:
                seen.add(root)
                yield root

    def _compatible_stage_root(self, stage, signature):
        if self.force and (self.experiment.id == "B0" or stage >= self.experiment.first_changed_stage):
            return None
        roots = [self.baseline_dir] if self.experiment.id != "B0" else []
        if self.experiment.id == 'A57' and stage == 4:
            roots.insert(0, self.baseline_dir.parents[2] / 'A5' / self.stem / 'processed')
        roots.extend(self._legacy_candidates())
        for root in roots:
            if root != self.output_dir and self._valid_stage(root, stage, signature):
                return root
        return None

    def _adopt_legacy(self, stage, signature):
        # Reuse only signed, schema-compatible checkpoints on this branch.
        return False

    def _compute_stage(self, stage, input_path):
        output = stage_file(self.output_dir, self.stem, stage)
        if stage != 1 and not list_json(input_path):
            write_json(output, [])
            if stage == 2:
                write_json(output.parent / (self.stem + "_original.json"), [])
                write_json(output.parent / (self.stem + "_trace.json"), {
                    "stage1_hash": digest([]), "units": [], "initial": [], "enriched": [], "final": []})
            elif stage == 3:
                write_json(output.parent / (self.stem + "_audit.json"), {"records": [], "before_deduplication": []})
            elif stage == 4:
                write_json(output.parent / (self.stem + "_conversion_trace.json"), [])
            elif stage == 5:
                write_json(output.parent / (self.stem + "_mapping_trace.json"), [])
            return output
        if stage == 1:
            return process_patent_file(input_path, output.parent, self.experiment.other_headings)
        if stage == 2:
            from dianshi_rxndb.processors.text.reaction_extractor import process_json_sync
            return process_json_sync(input_path, output.parent, self.config["distill.model"],
                                     self.config.get("distill.max_concurrent", 30),
                                     input_dir=self.input_dir,
                                     enable_fusion=self.experiment.fusion,
                                     baseline_dir=self.baseline_dir / "stage2" if self.experiment.id != "B0" else None)
        if stage == 3:
            from dianshi_rxndb.processors.text.record_filter import filter_json
            return filter_json(input_path, output.parent, self.config["filter.max_concurrent"],
                               self.config["filter.min_text_length"], self.config["filter.max_id_length"])
        if stage == 4:
            from dianshi_rxndb.processors.molecule.structure_resolver import convert_names
            return convert_names(input_path, output.parent, self.config["paths.opsin_jar"],
                                 self.config["iupac_conversion.batch_size"],
                                 use_cross_record_mapping=self.experiment.cross_record_mapping,
                                 use_pubchem=self.experiment.pubchem,
                                 use_idt_structures=self.experiment.idt_structures,
                                 model=self.config["distill.model"],
                                 idt_dir=self.config.get("paths.idt_dir"),
                                 patent_input_dir=str(self.input_dir))
        from dianshi_rxndb.processors.molecule.atom_mapping_processor import process_atom_mapping
        return process_atom_mapping(input_path, output.parent,
                                    self.config.get("atom_mapping.batch_size", 32),
                                    extra_search=self.experiment.extra_search,
                                    use_cpu=self.config.get("atom_mapping.use_cpu", True),
                                    confidence_threshold=self.config.get("atom_mapping.confidence_threshold", 0.01))

    def _ensure_baseline(self):
        if self.experiment.id == "B0":
            return
        if self._validate_preserved_baseline():
            return
        baseline = ReactionExtractionPipeline(
            self.input_dir, self.baseline_dir, self.config_file, "B0",
            cache_dir=self.cache_dir, reuse_dirs=self.reuse_dirs, legacy_reuse=self.legacy_reuse,
            model=self.config.get("distill.model"), idt_dir=self.config.get("paths.idt_dir"))
        if not baseline.is_complete():
            baseline.process(1, 5)
        shared_config.config = self.config.config

    def _baseline_fingerprint(self):
        manifest = read_json(self.baseline_dir / "run_manifest.json", {})
        return digest({"source": manifest.get("source_sha256"),
                       "stages": {stage: {"signature": value.get("signature"),
                                         "outputs": value.get("outputs")}
                                  for stage, value in manifest.get("stages", {}).items()}})

    def process(self, start_stage=1, end_stage=5):
        if not 1 <= start_stage <= end_stage <= 5:
            raise ValueError("Stages must satisfy 1 <= start_stage <= end_stage <= 5")
        self._ensure_baseline()
        fallback_caches = []
        for root in (self.output_dir, self.baseline_dir):
            previous_manifest = read_json(root / "run_manifest.json", {})
            previous_cache = previous_manifest.get("cache_dir") if isinstance(previous_manifest, dict) else None
            if previous_cache and Path(previous_cache).resolve() != self.cache_dir:
                fallback_caches.append(previous_cache)
        self.context = RunContext(self.cache_dir, tuple(fallback_caches))
        self.context.allow_legacy = self.legacy_reuse
        self.context.max_concurrent = self.config.get("distill.max_concurrent", 16)
        self.context.global_max_concurrent = self.config.get("distill.global_max_concurrent", 16)
        if not isinstance(self.context.global_max_concurrent, int) or self.context.global_max_concurrent < 1:
            raise ValueError("distill.global_max_concurrent must be a positive integer")
        self.output_dir.mkdir(parents=True, exist_ok=True)
        for directory in self.stage_dirs.values():
            directory.mkdir(parents=True, exist_ok=True)
        self.logger = setup_logger("MoleculePipeline", self.output_dir / "pipeline.log")
        with (self.output_dir / ".run.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if not self.force and start_stage == 1 and end_stage == 5 and self.is_complete():
                self.logger.info("%s 已完整完成且检查点一致，全部复用", self.experiment.id)
                return stage_file(self.output_dir, self.stem, 5)
            from dianshi_rxndb.utils.common import reset_llm_log_counter
            reset_llm_log_counter()
            with runtime(self.context):
                return self._process_locked(start_stage, end_stage)

    def _process_locked(self, start_stage, end_stage):
        self._legacy_roots = [root for root in self._legacy_candidates()
                              if not (root / "run_manifest.json").exists()]
        self._legacy_stage1 = {root: read_json(stage_file(root, self.stem, 1))
                               for root in self._legacy_roots}
        self.manifest = read_json(self.output_dir / "run_manifest.json", {})
        if not isinstance(self.manifest, dict):
            self.manifest = {}
        previous_stats = self.manifest.get("cumulative_stats", self.manifest.get("stats", {}))
        baseline_changed = (self.experiment.id != "B0" and
                            self.manifest.get("baseline_fingerprint") != self._baseline_fingerprint())
        self.manifest.update({"schema": "dev-check-v1", "experiment": self.experiment.id,
                              "patent_id": self.stem, "source": str(self.source),
                              "source_sha256": file_digest(self.source),
                              "input_format": self.source.suffix.lower().lstrip("."),
                              "llm": self._model_identity(), "run_status": "running"})
        self.manifest['experiment_options'] = {key: getattr(self.experiment, key) for key in
            ('other_headings', 'fusion', 'cross_record_mapping', 'extra_search', 'idt_structures')}
        self.manifest["cache_dir"] = str(self.cache_dir)
        if not isinstance(self.manifest.get("stages"), dict):
            self.manifest["stages"] = {}
        write_json(self.output_dir / "run_manifest.json", self.manifest)
        try:
            input_path = self.source
            for stage in range(1, end_stage + 1):
                signature = self._signature(stage, input_path)
                output = stage_file(self.output_dir, self.stem, stage)
                if not self.force and not baseline_changed and self._valid_stage(self.output_dir, stage, signature):
                    self.logger.info("Stage %s 检查点一致，跳过计算", stage)
                    self.context.stats["stages_reused"] += 1
                elif (self.experiment.id != "B0" and self.preserved_baseline is not None and
                      stage < self.experiment.first_changed_stage):
                    self._copy_stage(self.baseline_dir, stage, signature)
                    self.manifest.setdefault("preserved_baseline_prefix", {})[str(stage)] = {
                        "manifest_hash": self.preserved_baseline["manifest_hash"],
                        "original_signature": read_json(self.baseline_dir / "run_manifest.json")["stages"][str(stage)]["signature"],
                    }
                    write_json(self.output_dir / "run_manifest.json", self.manifest)
                elif self.experiment.id == 'A57' and stage == 4 and self.preserved_a5:
                    a5 = self.baseline_dir.parents[2] / 'A5' / self.stem / 'processed'
                    self._validate_preserved_result(a5, self.preserved_a5, 'A5')
                    if (read_json(a5 / 'run_manifest.json').get('baseline_fingerprint') != self._baseline_fingerprint()
                            or digest(list_json(stage_file(a5, self.stem, 3))) != digest(list_json(input_path))):
                        raise ValueError('A57 A5 upstream input differs from frozen B0')
                    self._copy_stage(a5, stage, signature)
                    self.manifest['preserved_a5_stage4'] = self.preserved_a5
                    write_json(self.output_dir / 'run_manifest.json', self.manifest)
                elif (self.experiment.id == 'A8' and stage == 5 and self.preserved_baseline
                      and digest(list_json(input_path)) == digest(list_json(stage_file(self.baseline_dir,self.stem,4)))):
                    self._copy_stage(self.baseline_dir, stage, signature)
                    self.manifest['preserved_equivalent_baseline_stage5'] = {'matching':'complete Stage4 records',
                        'manifest_hash':self.preserved_baseline['manifest_hash']}
                    write_json(self.output_dir / 'run_manifest.json', self.manifest)
                elif (compatible_root := self._compatible_stage_root(stage, signature)):
                    self._copy_stage(compatible_root, stage, signature)
                    self.logger.info("Stage %s 复用检查点 %s", stage, compatible_root)
                elif self._adopt_legacy(stage, signature):
                    pass
                elif stage < start_stage:
                    raise RuntimeError(f"Stage {stage} has no compatible checkpoint; use --start_stage 1")
                else:
                    self.logger.info("运行 %s Stage %s", self.experiment.id, stage)
                    result = self._compute_stage(stage, input_path)
                    if result is None or Path(result) != output:
                        raise RuntimeError(f"Stage {stage} did not produce the expected output {output}")
                    list_json(output)
                    if self.context.failures:
                        raise RuntimeError(f"Stage {stage} has runtime failures")
                    self._record_stage(stage, signature)
                input_path = output
            self.manifest["run_status"] = "complete" if end_stage == 5 else "partial"
            self.manifest["stats"] = dict(self.context.stats)
            self.manifest["cumulative_stats"] = {
                key: previous_stats.get(key, 0) + self.context.stats.get(key, 0)
                for key in set(previous_stats) | set(self.context.stats)}
            self.manifest["served_models"] = sorted(set(self.manifest.get("served_models", [])) |
                                                      self.context.served_models)
            if self.experiment.id != "B0":
                self.manifest["baseline_fingerprint"] = self._baseline_fingerprint()
            self.manifest["failures"] = self.context.failures
            if end_stage == 5:
                data = list_json(input_path)
                self.manifest["T"] = len(data)
                self.manifest["S"] = sum(r.get("atom_mapping_status") == "success" for r in data)
                if self.experiment.id in ("A5", "A6", "A7", "A8", "A57"):
                    baseline_t = read_json(self.baseline_dir / "run_manifest.json")["T"]
                    if len(data) != baseline_t:
                        raise RuntimeError("Stage 4/5 ablation unexpectedly changed T")
            write_json(self.output_dir / "run_manifest.json", self.manifest)
            return input_path
        except Exception as error:
            self.manifest.update({"run_status": "failed", "error": str(error),
                                  "failures": self.context.failures, "stats": dict(self.context.stats)})
            self.manifest["cumulative_stats"] = {
                key: previous_stats.get(key, 0) + self.context.stats.get(key, 0)
                for key in set(previous_stats) | set(self.context.stats)}
            self.manifest.pop("T", None)
            self.manifest.pop("S", None)
            write_json(self.output_dir / "run_manifest.json", self.manifest)
            raise

    def is_complete(self):
        """Read-only validation used by schedulers and collectors; no API/model calls."""
        if not complete_manifest(self.output_dir):
            return False
        manifest = read_json(self.output_dir / "run_manifest.json")
        if (self.experiment.id != "B0" and
                (not complete_manifest(self.baseline_dir) or
                 manifest.get("baseline_fingerprint") != self._baseline_fingerprint())):
            return False
        try:
            input_path = self.source
            for stage in range(1, 6):
                signature = self._signature(stage, input_path)
                if not self._valid_stage(self.output_dir, stage, signature):
                    return False
                input_path = stage_file(self.output_dir, self.stem, stage)
            manifest = read_json(self.output_dir / "run_manifest.json")
            data = list_json(input_path)
            return (manifest.get("experiment") == self.experiment.id and
                    manifest.get("T") == len(data) and
                    manifest.get("S") == sum(r.get("atom_mapping_status") == "success" for r in data))
        except (OSError, ValueError, KeyError, TypeError):
            return False


def main():
    from dianshi_rxndb.cli import load_environment
    load_environment()
    parser = argparse.ArgumentParser(
        description="Extract reaction records from one patent. Reads model settings from .env.",
        epilog="Try offline parsing: dianshi-extract examples/patents/DEMO --end-stage 1")
    parser.add_argument("input_dir", help="Patent XML, PATN/TXT or ST.32 SGM file, or a directory containing it.")
    parser.add_argument("--output-dir", "--output_dir", help="Result directory (default: outputs/<patent-id>).")
    parser.add_argument("--config", default=str(REPO / "configs/default.json"), help="Optional JSON configuration.")
    parser.add_argument("--model", help="Override the model name for this run.")
    parser.add_argument("--idt-dir", "--idt_dir", help="Directory containing patent-specific image structure tables.")
    advanced = parser.add_argument_group("Advanced and evaluation options")
    advanced.add_argument("--experiment", "--variant", default="B0", type=experiment_id, help="Component variant (default: B0, complete pipeline).")
    advanced.add_argument("--baseline-dir", "--baseline_dir")
    advanced.add_argument("--preserved-baseline-snapshot", help=argparse.SUPPRESS)
    advanced.add_argument("--cache-dir")
    advanced.add_argument("--reuse-dir", action="append", default=[])
    parser.add_argument("--force", action="store_true", help="Recompute stages, reusing exactly compatible LLM request caches.")
    advanced.add_argument("--no-legacy-reuse", action="store_true", help=argparse.SUPPRESS)
    advanced.add_argument("--start-stage", "--start_stage", dest="start_stage", type=int, choices=range(1, 6), default=1)
    parser.add_argument("--end-stage", "--end_stage", dest="end_stage", type=int, choices=range(1, 6), default=5, help="Stop after this stage; use 1 for offline parsing.")
    args = parser.parse_args()
    if args.start_stage > args.end_stage:
        parser.error("--start-stage must not exceed --end-stage")
    try:
        preserved_baseline = None
        if args.preserved_baseline_snapshot:
            source = find_patent_source(Path(args.input_dir))
            snapshot = read_json(args.preserved_baseline_snapshot, {})
            preserved_baseline = snapshot.get("B0", {}).get(source.stem if source else "")
            if preserved_baseline is None:
                raise ValueError("Patent is absent from the preserved baseline snapshot")
        pipeline = ReactionExtractionPipeline(
            args.input_dir, args.output_dir, args.config, args.experiment,
            args.baseline_dir, args.cache_dir, args.reuse_dir, args.force,
            not args.no_legacy_reuse, model=args.model, idt_dir=args.idt_dir,
            preserved_baseline=preserved_baseline,
            preserved_a5=(snapshot.get('A5', {}).get(source.stem) if args.preserved_baseline_snapshot and args.experiment == 'A57' else None))
        result = pipeline.process(args.start_stage, args.end_stage)
        print(f"Output: {result}")
    except Exception as error:
        logging.getLogger("MoleculePipeline").error("管线未完成：%s", error)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
