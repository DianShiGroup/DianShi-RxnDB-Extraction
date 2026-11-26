#!/usr/bin/env python3
"""Read-only result checks and T/S reports; never invoke extraction providers."""
import argparse
import csv
import json
import math
import re
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from rdkit import Chem, RDLogger
from dianshi_rxndb.core import batch as batch
from dianshi_rxndb.core.experiments import EXPERIMENTS
from dianshi_rxndb.core.config import PipelineConfig
from dianshi_rxndb.utils.artifact_cache import digest, read_json, write_json


def mechanism_errors(phase, stages, trace, baseline_stage1=None, baseline_trace=None):
    problems = []
    if trace.get('stage1_hash') != digest(stages[1]):
        problems.append('Stage2 trace was produced from a different Stage1 input')
    if phase == 'A1':
        remaining = Counter(digest(unit) for unit in baseline_stage1)
        for unit in stages[1]:
            key = digest(unit)
            if not remaining[key]:
                problems.append('A1 changed a retained baseline text unit')
                break
            remaining[key] -= 1
        if baseline_trace is not None:
            original_units = {unit['input_hash']: digest(unit['records']) for unit in baseline_trace.get('units', [])}
            units = trace.get('units', [])
            if len(units) != len(stages[1]) or any(original_units.get(unit['input_hash']) != digest(unit['records']) for unit in units):
                problems.append('A1 did not preserve baseline initial extraction for every retained unit')
    if phase == 'A2':
        initial, enriched = trace.get('initial'), trace.get('enriched')
        if not isinstance(initial, list) or not isinstance(enriched, list) or len(initial) != len(enriched):
            problems.append('A2 lacks a complete pre/post fusion trace')
        elif any(digest(a.get('procedure')) != digest(b.get('procedure')) for a, b in zip(initial, enriched)):
            problems.append('A2 changed procedure despite disabled fusion')
        if trace.get('substeps', {}).get('fusion_units'):
            problems.append('A2 executed disabled fusion units')
        if baseline_trace is not None and isinstance(initial, list):
            # A2 skips keyword collection because only fusion consumes it.
            # All extraction fields feeding reaction parsing must stay frozen.
            def extraction_fields(records):
                return [{k: v for k, v in record.items() if k not in ('keyword', 'needs_keyword_extraction')}
                        for record in records]
            if digest(extraction_fields(initial)) != digest(extraction_fields(baseline_trace.get('initial', []))):
                problems.append('A2 changed initial extraction fields beyond fusion metadata')
    return problems


def terminal_conversion_errors(log_text, started_at=''):
    """Distinguish exhausted service/parse failures from ordinary OPSIN misses."""
    problems = []
    markers = ('API请求失败:', 'generate_synonyms_with_llm 出错:',
               '同义词投票处理失败:', '同义词生成失败，达到最大重试次数',
               'IDT匹配执行失败:', 'IDT-SMILES 匹配补全流程出错:')
    for line in log_text.splitlines():
        if 'IUPACConverter - ' not in line:
            continue
        timestamp = re.search(r'\d{4}-\d\d-\d\d \d\d:\d\d:\d\d,\d{3}', line)
        if timestamp and timestamp.group() < started_at:
            continue
        if any(marker in line for marker in markers) or re.search(r"处理 '.+' 的同义词失败:", line):
            problems.append(line[-600:])
    return problems


def reaction_error(record, threshold):
    status = record.get('atom_mapping_status')
    if status not in ('success', 'failed'):
        return 'Missing or unknown atom_mapping_status'
    if status == 'failed':
        reason = record.get('atom_mapping_failure_reason', '')
        if not isinstance(reason, str) or not reason:
            return 'Failed mapping lacks a reason'
        if 'exception' in reason.lower():
            return 'Runtime exception was encoded as ordinary mapping failure: ' + reason
        return None
    confidence = record.get('rxn_smiles_conf')
    if not isinstance(confidence, (int, float)) or not math.isfinite(confidence) or confidence < threshold:
        return 'Success mapping has invalid confidence'
    if record.get('rxn_missing_atoms') != 0:
        return 'Success mapping reports missing atoms'
    rxn = record.get('rxn_smiles')
    # Coordination bonds contain -> and <-. Do not split every > character.
    if not isinstance(rxn, str) or rxn.count('>>') != 1:
        return 'Success mapping lacks a complete reaction SMILES'
    left, right = rxn.split('>>')
    inputs, products = Chem.MolFromSmiles(left), Chem.MolFromSmiles(right)
    if inputs is None or products is None or not left or not right:
        return 'Success mapping contains invalid SMILES'
    left_maps = {a.GetAtomMapNum() for a in inputs.GetAtoms() if a.GetAtomMapNum()}
    right_maps = {a.GetAtomMapNum() for a in products.GetAtoms() if a.GetAtomMapNum()}
    if not right_maps or not right_maps.issubset(left_maps):
        return 'Success mapping product atom IDs do not occur in inputs'
    return None


def verify_phase(phase, options):
    rows = batch.load_patents(options['manifest'], options['input_root'])
    output = Path(options['output_root'])
    configuration = PipelineConfig(Path(options['config']))
    threshold = configuration.get('atom_mapping.confidence_threshold', 0.01)
    expected_model = configuration.get('distill.model')
    expected_labels = configuration.get('distill.expected_response_models', [])
    expected_thinking = configuration.get('distill.thinking')
    issues, per_patent = [], []
    for row in rows:
        pid = row['patent_id']
        root = output / phase / pid / 'processed'
        manifest = read_json(root / 'run_manifest.json', {})
        item = {'patent_id': pid, 'status': manifest.get('run_status', 'missing'), 'T': None, 'S': None}
        per_patent.append(item)
        try:
            completed = batch.completed_artifact(row, phase, options)
            if completed is None:
                raise ValueError('Patent did not complete all stages')
            if manifest.get('failures'):
                raise ValueError('Completed patent retains runtime failures')
            if manifest.get('llm', {}).get('model') != expected_model:
                raise ValueError('Unexpected extraction model')
            if expected_thinking is not None:
                if manifest.get('llm', {}).get('thinking') != expected_thinking:
                    raise ValueError('Unexpected thinking mode in extraction manifest')
                if read_json(root / 'stage2' / (pid+'_trace.json'), {}).get('identity', {}).get('thinking') != expected_thinking:
                    raise ValueError('Stage2 trace uses a different thinking mode')
                if expected_thinking == 'disabled' and any(manifest.get('cumulative_stats', {}).get(k,0) for k in ('reasoning_tokens','reasoning_responses')):
                    raise ValueError('Disabled thinking mode returned reasoning output')
            if expected_labels and any(label not in expected_labels for label in manifest.get('served_models', [])):
                raise ValueError('Response model differs from the configured reference model')
            if trace_model := read_json(root / 'stage2' / (pid + '_trace.json'), {}).get('identity', {}).get('model'):
                if trace_model != expected_model:
                    raise ValueError('Stage2 trace belongs to a different request model')
            data = {}
            for stage in range(1, 6):
                name = pid + ('_full' if stage == 5 else '') + '.json'
                data[stage] = read_json(root / f'stage{stage}' / name)
                if not isinstance(data[stage], list) or any(not isinstance(x, dict) for x in data[stage]):
                    raise ValueError(f'Stage {stage} must contain a list of records')
                for relative in manifest['stages'][str(stage)]['outputs']:
                    with (root / relative).open(encoding='utf-8') as stream:
                        json.load(stream, parse_constant=lambda x: (_ for _ in ()).throw(ValueError('Nonfinite JSON number: ' + x)))
            trace = read_json(root / 'stage2' / (pid + '_trace.json'), {})
            if digest(trace.get('final')) != digest(data[2]):
                raise ValueError('Stage2 trace final differs from its completed artifact')
            if any(status == 'failed' for units in trace.get('substeps', {}).values() for status in units.values()):
                raise ValueError('Stage2 trace contains failed substeps')
            baseline_stage1 = read_json(output / 'B0' / pid / 'processed/stage1' / (pid + '.json')) if phase == 'A1' else None
            baseline_trace = read_json(output / 'B0' / pid / 'processed/stage2' / (pid + '_trace.json')) if phase in ('A1', 'A2') else None
            problems = mechanism_errors(phase, data, trace, baseline_stage1, baseline_trace)
            if problems:
                raise ValueError('; '.join(problems))
            log_path = output / 'logs' / phase / (pid + '.log')
            if log_path.exists():
                run_log = root / 'pipeline.log'
                first = run_log.read_text(errors='replace').splitlines()[0] if run_log.exists() and run_log.stat().st_size else ''
                match = re.search(r'\d{4}-\d\d-\d\d \d\d:\d\d:\d\d,\d{3}', first)
                problems = terminal_conversion_errors(log_path.read_text(errors='replace'), match.group() if match else '')
                if problems:
                    raise ValueError('Stage4 terminal failure must not count as missing structure: ' + problems[0])
            if len(data[3]) != len(data[4]) or len(data[4]) != len(data[5]):
                raise ValueError('Stage3/4/5 unexpectedly changed record cardinality')
            failures = Counter()
            for index, record in enumerate(data[5]):
                problem = reaction_error(record, threshold)
                if problem:
                    issues.append({'patent_id': pid, 'record_index': index, 'error': problem})
                if record.get('atom_mapping_status') == 'failed':
                    reason = record.get('atom_mapping_failure_reason', '')
                    failures['missing_structure' if 'no SMILES' in reason else 'mapping_unsuccessful'] += 1
            item.update(T=completed['T'], S=completed['S'], expected_mapping_failures=dict(failures))
            if phase != 'B0':
                baseline = output / 'B0' / pid / 'processed'
                bm = read_json(baseline / 'run_manifest.json', {})
                if batch.completed_artifact(row, 'B0', options) is None:
                    raise ValueError('Baseline is incomplete')
                fingerprint = digest({'source': bm.get('source_sha256'),
                                      'stages': {stage: {'signature': value.get('signature'), 'outputs': value.get('outputs')}
                                                 for stage, value in bm.get('stages', {}).items()}})
                if manifest.get('baseline_fingerprint') != fingerprint:
                    raise ValueError('Variant uses a different baseline fingerprint')
                if bm.get('llm', {}).get('model') != expected_model:
                    raise ValueError('Variant and baseline use different request models')
                for stage in range(1, EXPERIMENTS[phase].first_changed_stage):
                    name = pid + '.json'
                    if digest(data[stage]) != digest(read_json(baseline / f'stage{stage}' / name)):
                        raise ValueError(f'Unchanged upstream Stage {stage} differs from B0')
                if phase in ('A5', 'A7', 'A8', 'A57') and completed['T'] != bm['T']:
                    raise ValueError('Stage4/5 ablation unexpectedly changed T')
                if phase == 'A57':
                    a5 = output / 'A5' / pid / 'processed'
                    if batch.completed_artifact(row, 'A5', options) is None or digest(data[4]) != digest(read_json(a5 / 'stage4' / (pid+'.json'))):
                        raise ValueError('A57 Stage4 differs from its A5 comparator')
                if phase in ('A8', 'A57'):
                    expected = {key: getattr(EXPERIMENTS[phase], key) for key in
                                ('other_headings','fusion','cross_record_mapping','extra_search','idt_structures')}
                    if manifest.get('experiment_options') != expected:
                        raise ValueError('New ablation lacks its exact mechanism switches')
                if phase == 'A8' and data[3]:
                    audit = read_json(root / 'stage4' / (pid+'_idt_audit.json'), {})
                    if audit.get('external_idt_enabled') is not False or any(audit.get('external_structure_fills', {}).values()):
                        raise ValueError('A8 retained external IDT structure injection')
                    if not audit.get('text_identifier_accumulation_preserved') or not audit.get('text_chemical_name_mapping_preserved'):
                        raise ValueError('A8 also disabled text-only completion')
                    for record in data[4]:
                        chemicals = [record] + record.get('procedure', {}).get('substances', [])
                        if any(x.get('smiles_src') in ('idt_single_mol','idt_cumulative','idt_global') for x in chemicals if isinstance(x,dict)):
                            raise ValueError('A8 contains external IDT structure provenance')
                item.update(B0_T=bm['T'], B0_S=bm['S'], delta_T=completed['T']-bm['T'], delta_S=completed['S']-bm['S'])
        except (OSError, ValueError, TypeError, KeyError) as error:
            issues.append({'patent_id': pid, 'error': str(error)})
    complete = [x for x in per_patent if x['T'] is not None]
    result = {'phase': phase, 'checked_at': datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),
              'patents': len(rows), 'completed': len(complete), 'passed': not issues and len(complete)==len(rows),
              'T': sum(x['T'] for x in complete), 'S': sum(x['S'] for x in complete),
              'issues': issues, 'per_patent': per_patent}
    result['served_model_labels'] = dict(Counter(label for row in rows
        for label in read_json(output / phase / row['patent_id'] / 'processed/run_manifest.json', {}).get('served_models', [])))
    if phase != 'B0':
        result.update(delta_T=sum(x.get('delta_T', 0) for x in complete), delta_S=sum(x.get('delta_S', 0) for x in complete))
    write_json(output / 'reports' / (phase + '_verification.json'), result)
    print(json.dumps({k:v for k,v in result.items() if k not in ('issues','per_patent')}, ensure_ascii=False))
    if issues:
        print(json.dumps(issues[:8], ensure_ascii=False))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--phase', choices=list(EXPERIMENTS)+['all'], default='B0')
    parser.add_argument('--manifest', default=str(batch.DEFAULT_MANIFEST))
    parser.add_argument('--input-root', default=str(batch.DEFAULT_INPUT))
    parser.add_argument('--output-root', default=str(batch.DEFAULT_OUTPUT))
    parser.add_argument('--config', default=str(REPO / 'configs/default.json'))
    args = parser.parse_args()
    RDLogger.DisableLog('rdApp.*')
    results = [verify_phase(phase, vars(args)) for phase in (EXPERIMENTS if args.phase=='all' else [args.phase])]
    if args.phase == 'all' and all(x['passed'] for x in results):
        baseline = results[0]
        target = Path(args.output_root) / 'reports' / 'ablation_final_summary.csv'
        with target.open('w', encoding='utf-8', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=['experiment','patents','T','S','delta_T','delta_S'])
            writer.writeheader()
            for result in results:
                writer.writerow({'experiment':result['phase'],'patents':result['patents'],'T':result['T'],'S':result['S'],
                                 'delta_T':result['T']-baseline['T'],'delta_S':result['S']-baseline['S']})
    return 0 if all(x['passed'] for x in results) else 1


if __name__ == '__main__':
    raise SystemExit(main())
