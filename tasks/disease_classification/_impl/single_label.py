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
import hashlib
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from tasks.disease_classification._impl.data import EVAL_DATA, SINGLE_RUNS, config, fingerprint, read_json, read_tsv, sha256_file, stable_slug, write_tsv
from common.model import load_task_context
from tasks.disease_classification._impl.training import neural_scores

def choose_threshold(truth: np.ndarray, score: np.ndarray) -> float:
    candidates = np.unique(np.r_[0.5, score])
    (best_score, best_threshold) = (-1.0, 0.5)
    for threshold in candidates:
        pred = score >= threshold
        tp = int(np.sum((truth == 1) & pred))
        fp = int(np.sum((truth == 0) & pred))
        fn = int(np.sum((truth == 1) & ~pred))
        f1 = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0
        if f1 > best_score or (np.isclose(f1, best_score) and abs(threshold - 0.5) < abs(best_threshold - 0.5)):
            (best_score, best_threshold) = (float(f1), float(threshold))
    return best_threshold

def task_dir(disease: str, method: str, seed: int) -> Path:
    return SINGLE_RUNS / stable_slug(disease) / method.replace(' ', '_') / f'seed_{seed}'

def run_task(task: dict[str, str], task_file: Path, config_values=None) -> None:
    cfg = config_values if config_values is not None else config()
    (disease, method, seed) = (task['disease'], task['method'], int(task['seed']))
    if disease not in cfg['labels'] or method not in cfg['methods'] or seed not in cfg['seeds']:
        raise ValueError(f'unconfigured task: {task}')
    expected_fingerprint = task['task_fingerprint']
    from common.io import input_path
    prep = input_path(cfg['single_label_inputs'])
    prep_manifest = input_path(cfg['single_label_splits'])
    if not prep.is_file() or not prep_manifest.is_file():
        raise FileNotFoundError('comparison preparation outputs are missing')
    if sha256_file(prep) != read_json(prep_manifest).get('prepared_inputs_sha256'):
        raise ValueError('prepared input fingerprint differs from split_manifest.json')
    split_doc = read_json(prep_manifest)
    disease_split = split_doc['diseases'][disease]
    if disease_split['status'] != 'five_fold_grouped':
        raise ValueError(f"{disease} is not eligible for the locked five-fold protocol: {disease_split['reason']}")
    payload = torch.load(prep, map_location='cpu', weights_only=False)
    ids = [str(x) for x in payload['sample_ids']]
    index = {sample: i for (i, sample) in enumerate(ids)}
    if len(index) != len(ids):
        raise ValueError('prepared single-label sample axis contains duplicates')
    sample_meta = {str(r['sample_id']): r for r in disease_split['sample_rows']}
    if any((sample not in index or sample not in sample_meta for sample in (x for fold in disease_split['folds'] for part in ('fit_ids', 'validation_ids', 'test_ids') for x in fold[part]))):
        raise ValueError('locked fold references a sample missing from the prepared data')
    y = np.asarray([1 if sample in sample_meta and sample_meta[sample]['role'] == 'case' else 0 for sample in ids], dtype=np.int8)
    baseline = np.asarray(payload['baseline'], dtype=np.float32)
    raw = np.asarray(payload['raw_features'], dtype=np.float32)
    if baseline.shape[0] != len(ids) or raw.shape[0] != len(ids):
        raise ValueError('prepared feature rows do not align with the sample axis')
    if not np.isfinite(baseline).all() or not np.isfinite(raw).all():
        raise ValueError('prepared features contain nonfinite values')
    hierarchy = np.asarray(payload['hierarchy'], dtype=np.int32)
    feature_frame = pd.DataFrame(raw, index=ids, columns=payload['feature_names'])
    from common.experiment import device as select_device
    device = select_device(cfg['training'])
    ctx = load_task_context(ROOT)
    run_root = task_dir(disease, method, seed)
    run_root.mkdir(parents=True, exist_ok=True)
    (rows, fold_details, asset_paths) = ([], [], [])
    config_hash = fingerprint(cfg)
    for fold in disease_split['folds']:
        fold_id = int(fold['fold'])
        fit = np.asarray([index[x] for x in fold['fit_ids']], dtype=int)
        val = np.asarray([index[x] for x in fold['validation_ids']], dtype=int)
        test = np.asarray([index[x] for x in fold['test_ids']], dtype=int)
        for (name, ix) in (('fit', fit), ('validation', val), ('test', test)):
            if set(y[ix].tolist()) != {0, 1}:
                raise ValueError(f'{disease} fold {fold_id} {name} split lacks both classes')
        fold_root = run_root / f'fold_{fold_id}'
        artifact_root = fold_root / 'inference_state'
        fold_root.mkdir(parents=True, exist_ok=True)
        model_seed = seed + fold_id
        (val_matrix, test_matrix, metadata) = neural_scores(ctx, payload['records'], fit, val, test, y[:, None], cfg['training'], model_seed, device, artifact_root / 'model_state.pt', adaptation='pretrained')
        val_score = np.asarray(val_matrix, dtype=np.float64).reshape(len(val), -1)[:, 0]
        test_score = np.asarray(test_matrix, dtype=np.float64).reshape(len(test), -1)[:, 0]
        if len(val_score) != len(val) or len(test_score) != len(test) or (not np.isfinite(val_score).all()) or (not np.isfinite(test_score).all()):
            raise ValueError(f'{method} returned invalid scores in {disease} fold {fold_id}')
        threshold = choose_threshold(y[val], val_score)
        fold_asset_root = fold_root / 'inference_state'
        assets = sorted((p for p in fold_asset_root.rglob('*') if p.is_file())) if fold_asset_root.exists() else []
        model_suffixes = {'.pt', '.pth', '.joblib', '.pkl', '.pickle', '.npz', '.bin', '.safetensors'}
        state_files = [p for p in assets if p.suffix.lower() in model_suffixes]
        if not state_files:
            raise RuntimeError(f'{method} fold {fold_id} did not preserve a model inference state')
        for path in assets:
            asset_paths.append({'path': path.relative_to(run_root).as_posix(), 'sha256': sha256_file(path)})
        fold_details.append({'fold': fold_id, 'model_seed': model_seed, 'threshold_strategy': 'validation F1', 'threshold': threshold, 'fit_sample_sha256': fingerprint(fold['fit_ids']), 'validation_sample_sha256': fingerprint(fold['validation_ids']), 'test_sample_sha256': fingerprint(fold['test_ids']), 'method_metadata': metadata, 'inference_state_files': [p.relative_to(run_root).as_posix() for p in state_files]})
        for (idx, score) in zip(test, test_score):
            sample = ids[int(idx)]
            meta = sample_meta[sample]
            rows.append({'disease': disease, 'method': method, 'seed': seed, 'fold': fold_id, 'sample_id': sample, 'independent_unit': meta['global_unit_id'], 'case_control_pair_id': meta['case_control_pair_id'], 'BioProject': meta['BioProject'], 'study': meta['BioProject'], 'role': meta['role'], 'y_true': int(y[int(idx)]), 'score': float(score), 'threshold': float(threshold), 'prediction': int(score >= threshold)})
    pred_path = run_root / 'predictions.tsv'
    columns = ['disease', 'method', 'seed', 'fold', 'sample_id', 'independent_unit', 'case_control_pair_id', 'BioProject', 'study', 'role', 'y_true', 'score', 'threshold', 'prediction']
    write_tsv(pred_path, rows, columns)
    manifest = {'schema': 'gutmim.single_label_comparison.run', 'disease': disease, 'method': method, 'seed': seed, 'task_fingerprint': expected_fingerprint, 'config_sha256': config_hash, 'prepared_inputs_sha256': sha256_file(prep), 'selection_manifest_sha256': sha256_file(prep_manifest), 'model_asset_sha256': ctx.get('model_asset_sha256') if ctx else None, 'prediction_file': pred_path.name, 'prediction_sha256': sha256_file(pred_path), 'prediction_rows': len(rows), 'fold_count': len(fold_details), 'threshold_strategy': 'per-fold validation F1; test fold excluded', 'inference_state_complete': True, 'assets': asset_paths, 'folds': fold_details}
    manifest_path = run_root / 'run_manifest.json'
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False, sort_keys=True) + '\n', encoding='utf-8')
    print(f'Saved {len(rows)} OOF rows for {disease} / {method} / seed {seed}.', flush=True)

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--task-file', type=Path, required=True)
    parser.add_argument('--task-index', type=int, required=True)
    args = parser.parse_args()
    tasks = read_tsv(args.task_file)
    if args.task_index < 0 or args.task_index >= len(tasks):
        raise IndexError(f'task index {args.task_index} is outside {len(tasks)} pending tasks')
    run_task(tasks[args.task_index], args.task_file)
