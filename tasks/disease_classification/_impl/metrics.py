from __future__ import annotations
from common.io import output_root
from common.io import source_root, task_root
ROOT = source_root()
TASK = task_root('disease_classification')
SOURCE_TASK = ROOT / 'downstream/disease_phenotyping/multilabel_classification'
PREPARED = SOURCE_TASK / 'runs'
MODELS = output_root('disease_classification') / 'models/multilabel'
LEGACY_METHODS = ()
import argparse
import csv
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any
import numpy as np
import torch
from tasks.disease_classification._impl.data import EVAL_DATA, PREDICTIONS, VALIDATION, config, fingerprint
from tasks.disease_classification._impl.protocol import LOCKED_SPLIT_SHA256, METHODS, DISPLAY_NAMES, METHOD_COLORS, RADAR_METRICS, RETRAIN_METHODS, SEEDS, registry_rows
THRESHOLD_PROTOCOL = 'per-label validation F1; test fold excluded from model and threshold selection'
REQUIRED_OOF_FIELDS = ('method', 'seed', 'fold', 'sample_id', 'independent_unit', 'label', 'label_index', 'y_true', 'score', 'threshold', 'prediction')

def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda : handle.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()

def sample_list_sha256(values: list[str]) -> str:
    return hashlib.sha256('\n'.join(map(str, values)).encode('utf-8')).hexdigest()

def read_json(path: Path):
    return json.loads(Path(path).read_text(encoding='utf-8'))

def read_tsv(path: Path) -> list[dict[str, str]]:
    with Path(path).open('r', encoding='utf-8', newline='') as handle:
        return list(csv.DictReader(handle, delimiter='\t'))

def write_tsv(path: Path, rows: list[dict[str, Any]], columns: list[str] | None=None) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if columns is None:
        columns = list(rows[0]) if rows else []
    temp = path.with_name(path.name + '.tmp')
    with temp.open('w', encoding='utf-8', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, delimiter='\t', lineterminator='\n', extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(path)

def write_json(path: Path, value: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + '.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + '\n', encoding='utf-8')
    temp.replace(path)

def run_dir(method: str, seed: int, root: Path | None=None) -> Path:
    root = Path(root) if root is not None else MODELS
    return root / method.replace(' ', '_') / f'seed_{seed}'

def load_multilabel_context(enforce_lock: bool=True, config_values=None) -> dict[str, Any]:
    cfg = config_values if config_values is not None else config()
    from common.io import input_path
    evaluation_dir = input_path(cfg['evaluation_dir'])
    if tuple((int(value) for value in cfg.get('seeds', []))) != SEEDS:
        raise ValueError(f'configured seed axis must remain {SEEDS}')
    if len(cfg.get('labels', [])) != 10:
        raise ValueError('the configured multilabel axis must remain ten labels')
    split_path = input_path(cfg['split_manifest'])
    prepared_path = input_path(cfg['prepared_inputs'])
    if not split_path.is_file() or not prepared_path.is_file():
        raise FileNotFoundError('locked multilabel inputs are missing')
    split = read_json(split_path)
    split_sha = sha256_file(split_path)
    prepared_sha = sha256_file(prepared_path)
    if enforce_lock and split.get('split_payload_sha256') != LOCKED_SPLIT_SHA256:
        raise ValueError(f"locked split mismatch: expected {LOCKED_SPLIT_SHA256}, observed {split.get('split_payload_sha256')}")
    if prepared_sha != split.get('prepared_inputs_sha256'):
        raise ValueError('prepared_inputs.pt does not match runs/split_manifest.json')
    if split.get('split_payload_sha256') != fingerprint(split.get('split_fingerprint_payload')):
        raise ValueError('split payload hash is inconsistent')
    sample_axis = [str(value) for value in split.get('sample_axis', [])]
    labels = list(cfg['labels'])
    if not sample_axis or len(sample_axis) != len(set(sample_axis)):
        raise ValueError('locked sample axis is empty or contains duplicates')
    if split.get('label_axis') != labels:
        raise ValueError('locked label axis differs from task parameters')
    if split.get('sample_axis_sha256') != fingerprint(sample_axis):
        raise ValueError('locked sample-axis hash is inconsistent')
    if split.get('label_axis_sha256') != fingerprint(labels):
        raise ValueError('locked label-axis hash is inconsistent')
    payload = torch.load(prepared_path, map_location='cpu', weights_only=False)
    prepared_samples = [str(value) for value in payload['sample_ids']]
    units = [str(value) for value in payload['independent_units']]
    y = np.asarray(payload['labels'], dtype=np.int8)
    if prepared_samples != sample_axis:
        raise ValueError('prepared sample axis differs from the locked split')
    if len(units) != len(sample_axis) or not np.array_equal(np.asarray(units, dtype=object), np.asarray(split.get('independent_unit_axis'), dtype=object)):
        raise ValueError('prepared independent-unit axis differs from the locked split')
    if payload.get('independent_unit_mapping_sha256') != split.get('independent_unit_mapping_sha256'):
        raise ValueError('prepared independent-unit mapping hash differs from the locked split')
    if y.shape != (len(sample_axis), len(labels)) or not np.isin(y, [0, 1]).all():
        raise ValueError('prepared target matrix does not match the locked ten-label axis')
    eligibility_path = evaluation_dir / 'sample_eligibility.tsv'
    eligibility = {}
    for row in read_tsv(eligibility_path):
        sample = str(row.get('sample_id', '')).strip()
        if sample not in set(sample_axis):
            continue
        if sample in eligibility:
            raise ValueError(f'duplicate sample eligibility record: {sample}')
        unit = str(row.get('global_unit_id', '')).strip()
        source = str(row.get('unit_mapping_source', '')).strip()
        if not unit or not source or unit.upper() in {'NA', 'NAN', 'NONE'}:
            raise ValueError(f'invalid global_unit_id mapping: {sample}')
        eligibility[sample] = {'unit': unit, 'source': source}
    if set(eligibility) != set(sample_axis):
        raise ValueError('sample_eligibility.tsv does not cover the locked sample axis')
    if [eligibility[sample]['unit'] for sample in sample_axis] != units:
        raise ValueError('sample_eligibility.tsv global_unit_id differs from the locked split')
    mapping_payload = [{'sample_id': sample, 'global_unit_id': eligibility[sample]['unit'], 'unit_mapping_source': eligibility[sample]['source']} for sample in sample_axis]
    if fingerprint(mapping_payload) != split.get('independent_unit_mapping_sha256'):
        raise ValueError('sample_eligibility.tsv mapping fingerprint differs from the locked split')
    sample_index = {sample: index for (index, sample) in enumerate(sample_axis)}
    unit_by_sample = dict(zip(sample_axis, units))
    test_fold = {}
    unit_test_folds = defaultdict(set)
    for fold in split.get('folds', []):
        fold_id = int(fold['fold'])
        partitions = {}
        for phase in ('fit', 'validation', 'test'):
            values = [str(value) for value in fold.get(f'{phase}_ids', [])]
            if len(values) != len(set(values)) or not set(values).issubset(sample_index):
                raise ValueError(f'fold {fold_id} {phase} partition is duplicated or invalid')
            partitions[phase] = values
        combined = partitions['fit'] + partitions['validation'] + partitions['test']
        if len(combined) != len(sample_axis) or set(combined) != set(sample_axis):
            raise ValueError(f'fold {fold_id} does not partition all prepared samples')
        group_sets = {phase: {unit_by_sample[sample] for sample in values} for (phase, values) in partitions.items()}
        names = ('fit', 'validation', 'test')
        for (index, left) in enumerate(names):
            for right in names[index + 1:]:
                if group_sets[left] & group_sets[right]:
                    raise ValueError(f'global_unit_id leakage within fold {fold_id}: {left}/{right}')
        for sample in partitions['test']:
            if sample in test_fold:
                raise ValueError(f'sample is assigned to more than one test fold: {sample}')
            test_fold[sample] = fold_id
            unit_test_folds[unit_by_sample[sample]].add(fold_id)
    if len(split.get('folds', [])) != int(cfg['split']['folds']):
        raise ValueError('locked fold count differs from task parameters')
    if set(test_fold) != set(sample_axis):
        raise ValueError('outer test folds do not cover every sample exactly once')
    if any((len(values) != 1 for values in unit_test_folds.values())):
        raise ValueError('a global_unit_id appears in multiple outer test folds')
    common_rows = read_tsv(evaluation_dir / 'common_disease_axis.tsv')
    common = [row['disease'] for row in common_rows if str(row.get('common_disease', '')).strip().lower() in {'true', '1', 'yes'}]
    if not common or any((label not in labels for label in common)):
        raise ValueError('common_disease_axis.tsv does not match the locked ten-label axis')
    return {'config': cfg, 'split': split, 'split_path': split_path, 'split_sha256': split_sha, 'prepared_path': prepared_path, 'prepared_sha256': prepared_sha, 'payload': payload, 'samples': sample_axis, 'sample_axis': sample_axis, 'sample_index': sample_index, 'labels': labels, 'units': units, 'unit_by_sample': unit_by_sample, 'unit_mapping_sources': {sample: eligibility[sample]['source'] for sample in sample_axis}, 'y': y, 'test_fold': test_fold, 'unit_test_folds': unit_test_folds, 'common_axis': common, 'common_axis_sha256': sha256_file(evaluation_dir / 'common_disease_axis.tsv'), 'sample_eligibility_sha256': sha256_file(eligibility_path), 'config_sha256': fingerprint(cfg)}

def validate_method_run(method: str, seed: int, context: dict[str, Any], directory: Path | None=None) -> dict[str, Any]:
    if method not in METHODS or int(seed) not in SEEDS:
        raise ValueError(f'method or seed is outside the formal multilabel contract: {method}/{seed}')
    directory = Path(directory) if directory is not None else run_dir(method, int(seed))
    prediction_path = directory / 'predictions.tsv'
    manifest_path = directory / 'run_manifest.json'
    if not prediction_path.is_file() or not manifest_path.is_file():
        raise FileNotFoundError(f'prediction or run manifest is missing: {directory}')
    manifest = read_json(manifest_path)
    if manifest.get('method') != method or int(manifest.get('seed', -1)) != int(seed):
        raise ValueError(f'run manifest method/seed mismatch: {directory}')
    expected_rows = len(context['sample_axis']) * len(context['labels'])
    if int(manifest.get('prediction_rows', -1)) != expected_rows:
        raise ValueError(f'run manifest row count mismatch: {directory}')
    if manifest.get('prepared_inputs_sha256') not in {None, context['prepared_sha256']}:
        raise ValueError(f'run manifest prepared-input hash mismatch: {directory}')
    split_fingerprints = [manifest.get(key) for key in ('split_payload_sha256', 'split_manifest_sha256', 'selection_manifest_sha256') if manifest.get(key)]
    if any((value not in {context['split']['split_payload_sha256'], context['split_sha256']} for value in split_fingerprints)):
        raise ValueError(f'run manifest lacks or mismatches the locked split fingerprint: {directory}')
    threshold_protocol = str(manifest.get('threshold_strategy', manifest.get('threshold_protocol', ''))).strip().lower()
    if 'validation' not in threshold_protocol:
        raise ValueError(f'run manifest does not record validation-selected thresholds: {directory}')
    if 'test' not in threshold_protocol and threshold_protocol != 'per-label validation f1':
        raise ValueError(f'run manifest does not exclude test labels from threshold selection: {directory}')
    if manifest.get('prediction_sha256') and manifest['prediction_sha256'] != sha256_file(prediction_path):
        raise ValueError(f'prediction hash differs from run manifest: {directory}')
    rows = read_tsv(prediction_path)
    required = set(REQUIRED_OOF_FIELDS)
    if not rows or required - set(rows[0]):
        raise ValueError(f'prediction file lacks required fields {sorted(required - set(rows[0]) if rows else required)}: {directory}')
    expected = {}
    for sample in context['sample_axis']:
        index = context['sample_index'][sample]
        for (label_index, label) in enumerate(context['labels']):
            expected[context['test_fold'][sample], sample, label] = {'label_index': label_index, 'y_true': int(context['y'][index, label_index]), 'independent_unit': context['unit_by_sample'][sample]}
    seen = set()
    thresholds = {}
    for row in rows:
        if row['method'] != method or int(row['seed']) != int(seed):
            raise ValueError(f'prediction method/seed mismatch: {directory}')
        (sample, label) = (str(row['sample_id']), str(row['label']))
        if sample not in context['test_fold'] or label not in context['labels']:
            raise ValueError(f'prediction has an unknown sample or label: {directory}')
        fold = int(row['fold'])
        key = (fold, sample, label)
        if key not in expected:
            raise ValueError(f'prediction fold differs from the locked test fold: {directory}/{key}')
        if key in seen:
            raise ValueError(f'duplicate method/seed/sample/label row: {directory}/{key}')
        seen.add(key)
        record = expected[key]
        if int(row['label_index']) != record['label_index']:
            raise ValueError(f'label index differs from the locked label axis: {directory}/{key}')
        if int(row['y_true']) != record['y_true']:
            raise ValueError(f'y_true differs from prepared_inputs.pt: {directory}/{key}')
        if str(row['independent_unit']) != record['independent_unit']:
            raise ValueError(f'independent_unit differs from the locked mapping: {directory}/{sample}')
        try:
            (score, threshold) = (float(row['score']), float(row['threshold']))
        except (TypeError, ValueError) as exc:
            raise ValueError(f'non-numeric score or threshold: {directory}/{key}') from exc
        if not math.isfinite(score) or not math.isfinite(threshold) or (not 0 <= score <= 1) or (not 0 <= threshold <= 1):
            raise ValueError(f'score or threshold is outside [0,1]: {directory}/{key}')
        prediction = int(row['prediction'])
        if prediction not in (0, 1) or prediction != int(score >= threshold):
            raise ValueError(f'binary prediction differs from score >= threshold: {directory}/{key}')
        threshold_key = (fold, label)
        if threshold_key in thresholds and (not math.isclose(thresholds[threshold_key], threshold, rel_tol=0, abs_tol=1e-12)):
            raise ValueError(f'threshold varies within a fold and label: {directory}/{threshold_key}')
        thresholds[threshold_key] = threshold
    if seen != set(expected) or len(rows) != expected_rows:
        raise ValueError(f'method/seed does not exactly cover the locked sample/label/fold axis: {directory}')
    fold_records = {int(item['fold']): item for item in manifest.get('folds', []) if isinstance(item, dict) and 'fold' in item}
    fold_sources = []
    for split_fold in context['split']['folds']:
        fold_id = int(split_fold['fold'])
        fold_path = directory / f'fold_{fold_id}' / 'run_manifest.json'
        fold_record = read_json(fold_path) if fold_path.is_file() else fold_records.get(fold_id)
        if fold_record is not None:
            if int(fold_record.get('fold', fold_id)) != fold_id:
                raise ValueError(f'fold run record is misidentified: {directory}/{fold_id}')
            for phase in ('fit', 'validation', 'test'):
                stored_hash = fold_record.get(f'{phase}_sample_sha256')
                expected_hash = hashlib.sha256('\n'.join(map(str, split_fold[f'{phase}_ids'])).encode('utf-8')).hexdigest()
                if stored_hash and stored_hash != expected_hash:
                    raise ValueError(f'fold {phase} record differs from the locked split: {directory}/{fold_id}')
        if fold_record and fold_record.get('split_payload_sha256') not in {None, context['split']['split_payload_sha256']}:
            raise ValueError(f'fold run record uses a different split: {directory}/{fold_id}')
        fold_sources.append({'fold': fold_id, 'path': fold_path.relative_to(TASK).as_posix() if fold_path.is_file() else None, 'sha256': sha256_file(fold_path) if fold_path.is_file() else None})
    for asset in manifest.get('assets', []):
        relative = Path(asset.get('path', ''))
        if relative.is_absolute() or '..' in relative.parts:
            raise ValueError(f'unsafe inference-asset path: {directory}/{relative}')
        asset_path = directory / relative
        if not asset_path.is_file() or sha256_file(asset_path) != asset.get('sha256'):
            raise ValueError(f'inference-asset hash mismatch: {asset_path}')
    return {'method': method, 'seed': int(seed), 'directory': directory, 'prediction_path': prediction_path, 'run_manifest_path': manifest_path, 'prediction_sha256': sha256_file(prediction_path), 'run_manifest_sha256': sha256_file(manifest_path), 'fold_sources': fold_sources, 'manifest': manifest, 'rows': rows}

def validate_official_oof(prediction_path: Path, manifest_path: Path, context: dict[str, Any]) -> tuple[list[dict[str, str]], dict[str, Any]]:
    manifest = read_json(manifest_path)
    if manifest.get('prediction_sha256') != sha256_file(prediction_path):
        raise ValueError('formal OOF content hash differs from prediction_manifest.json')
    expected_methods = list(METHODS)
    expected_seeds = list(SEEDS)
    if manifest.get('methods') != expected_methods or manifest.get('seeds') != expected_seeds:
        raise ValueError('formal OOF method or seed axis differs from the single registry')
    if manifest.get('sample_axis') != context['sample_axis'] or manifest.get('label_axis') != context['labels']:
        raise ValueError('formal OOF sample or label axis differs from the locked prepared inputs')
    if manifest.get('common_disease_axis') != context['common_axis'] or manifest.get('common_disease_axis_sha256') != context['common_axis_sha256']:
        raise ValueError('formal OOF common disease axis differs from the locked evaluation axis')
    if manifest.get('independent_unit_axis') != context['units']:
        raise ValueError('formal OOF independent-unit axis differs from the locked split')
    if manifest.get('split_payload_sha256') != context['split']['split_payload_sha256']:
        raise ValueError('formal OOF uses a different split payload')
    if manifest.get('prepared_inputs_sha256') != context['prepared_sha256']:
        raise ValueError('formal OOF uses different prepared inputs')
    if manifest.get('split_manifest_sha256') != context['split_sha256']:
        raise ValueError('formal OOF manifest hash differs from the locked split file')
    if manifest.get('threshold_protocol') != THRESHOLD_PROTOCOL:
        raise ValueError('formal OOF manifest has an unexpected threshold protocol')
    rows = read_tsv(prediction_path)
    expected_count = len(METHODS) * len(SEEDS) * len(context['sample_axis']) * len(context['labels'])
    if len(rows) != expected_count:
        raise ValueError(f'formal OOF row count mismatch: expected {expected_count}, observed {len(rows)}')
    required = set(REQUIRED_OOF_FIELDS)
    if not rows or required - set(rows[0]):
        raise ValueError(f'formal OOF lacks fields: {sorted(required - set(rows[0]) if rows else required)}')
    expected_method_set = set(METHODS)
    expected_seed_set = {str(seed) for seed in SEEDS}
    if {row['method'] for row in rows} != expected_method_set:
        raise ValueError('formal OOF method set does not match the 13-method registry')
    if {str(row['seed']) for row in rows} != expected_seed_set:
        raise ValueError('formal OOF seed set differs from 42/43/44')
    seen = set()
    thresholds = {}
    for row in rows:
        (method, seed) = (row['method'], int(row['seed']))
        (sample, label) = (str(row['sample_id']), str(row['label']))
        if sample not in context['test_fold'] or label not in context['labels']:
            raise ValueError(f'formal OOF contains an unknown sample or label: {row}')
        key = (method, seed, sample, label)
        if key in seen:
            raise ValueError(f'formal OOF has a duplicate method/seed/sample/label row: {key}')
        seen.add(key)
        fold = int(row['fold'])
        if fold != context['test_fold'][sample]:
            raise ValueError(f'formal OOF fold differs from locked test assignment: {key}')
        label_index = context['labels'].index(label)
        sample_index = context['sample_index'][sample]
        if int(row['label_index']) != label_index:
            raise ValueError(f'formal OOF label_index mismatch: {key}')
        if int(row['y_true']) != int(context['y'][sample_index, label_index]):
            raise ValueError(f'formal OOF y_true differs from prepared labels: {key}')
        if row['independent_unit'] != context['unit_by_sample'][sample]:
            raise ValueError(f'formal OOF independent-unit mapping mismatch: {key}')
        (score, threshold) = (float(row['score']), float(row['threshold']))
        if not math.isfinite(score) or not math.isfinite(threshold) or (not 0 <= score <= 1) or (not 0 <= threshold <= 1):
            raise ValueError(f'formal OOF has an invalid score or threshold: {key}')
        prediction = int(row['prediction'])
        if prediction not in (0, 1) or prediction != int(score >= threshold):
            raise ValueError(f'formal OOF prediction differs from score >= threshold: {key}')
        threshold_key = (method, seed, fold, label)
        if threshold_key in thresholds and (not math.isclose(thresholds[threshold_key], threshold, rel_tol=0, abs_tol=1e-12)):
            raise ValueError(f'formal OOF threshold differs within a fold/label: {threshold_key}')
        thresholds[threshold_key] = threshold
    if len(seen) != expected_count:
        raise ValueError('formal OOF has missing method/seed/sample/label combinations')
    return (rows, manifest)

def validate_oof(prediction_path: Path, manifest_path: Path, context: dict[str, Any]) -> list[dict[str, str]]:
    (rows, _) = validate_official_oof(prediction_path, manifest_path, context)
    return rows

def registry_tsv_rows() -> list[dict[str, Any]]:
    return [{'method': method, 'display_name': DISPLAY_NAMES[method], 'display_order': index + 1, 'color': METHOD_COLORS[method]} for (index, method) in enumerate(METHODS)]
TABLES = output_root('disease_classification') / 'tables'
PENDING_RUNS = MODELS / 'pending'
METHODS = ('GutMIM-FT',)
