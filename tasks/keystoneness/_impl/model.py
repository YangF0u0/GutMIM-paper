from __future__ import annotations
import copy
import hashlib
import json
from pathlib import Path
from typing import Any, Mapping, Sequence
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.model_selection import GroupKFold, StratifiedGroupKFold
from common.model import collate_task_records, encode_taxonomy_table, load_task_context, new_task_model, pooled_hidden
from common.io import source_root
PROJECT_ROOT=source_root()
MODEL_CONTRACT = 'public_bundle'
MAX_LEN = 512
SEEDS = (42, 123, 2024, 3407, 777)

def project_context() -> dict[str, Any]:
    return load_task_context(PROJECT_ROOT)

def validate_axes(sample_ids: Sequence[str], feature_names: Sequence[str], values: np.ndarray) -> None:
    matrix = np.asarray(values)
    if matrix.ndim != 2 or matrix.shape != (len(sample_ids), len(feature_names)):
        raise ValueError('sample, feature and abundance axes differ')
    if len(set(map(str, sample_ids))) != len(sample_ids):
        raise ValueError('sample axis contains duplicate IDs')
    if not np.isfinite(matrix).all() or (matrix < 0).any():
        raise ValueError('abundance matrix must be finite and non-negative')
    if np.any(matrix.sum(axis=1) <= 0):
        raise ValueError('every retained sample must contain positive abundance')

def write_prepared(directory: Path, sample_ids: Sequence[str], feature_names: Sequence[str], values: np.ndarray, metadata: pd.DataFrame, splits: pd.DataFrame, manifest: Mapping[str, Any]) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    validate_axes(sample_ids, feature_names, values)
    np.savez_compressed(directory / 'counts.npz', sample_ids=np.asarray(sample_ids, dtype='U'), feature_names=np.asarray(feature_names, dtype='U'), counts=np.asarray(values, dtype=np.float64))
    metadata.to_csv(directory / 'metadata.tsv', sep='\t', index=False)
    splits.to_csv(directory / 'fold_plan.tsv', sep='\t', index=False)
    (directory / 'manifest.json').write_text(json.dumps(dict(manifest), indent=2, sort_keys=True), encoding='utf-8')

def read_prepared(directory: Path) -> tuple[np.ndarray, np.ndarray, list[str], pd.DataFrame, pd.DataFrame]:
    bundle_path = directory / 'counts.npz'
    metadata_path = directory / 'metadata.tsv'
    split_path = directory / 'fold_plan.tsv'
    if not all((path.is_file() for path in (bundle_path, metadata_path, split_path))):
        raise FileNotFoundError(f'Prepared inputs are incomplete under {directory}')
    with np.load(bundle_path, allow_pickle=False) as bundle:
        sample_ids = bundle['sample_ids'].astype(str)
        feature_names = bundle['feature_names'].astype(str).tolist()
        counts = bundle['counts'].astype(np.float64)
    metadata = pd.read_csv(metadata_path, sep='\t', dtype={'sample_id': str})
    splits = pd.read_csv(split_path, sep='\t', dtype={'sample_id': str})
    validate_axes(sample_ids, feature_names, counts)
    if metadata['sample_id'].astype(str).tolist() != sample_ids.tolist():
        raise ValueError('metadata order differs from the prepared sample axis')
    return (sample_ids, counts, feature_names, metadata, splits)

def write_full_cohort_prepared(directory: Path, sample_ids: Sequence[str], feature_names: Sequence[str], values: np.ndarray, metadata: pd.DataFrame, manifest: Mapping[str, Any]) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    validate_axes(sample_ids, feature_names, values)
    if 'sample_id' not in metadata or metadata['sample_id'].astype(str).tolist() != list(map(str, sample_ids)):
        raise ValueError('full-cohort metadata order differs from the sample axis')
    np.savez_compressed(directory / 'counts.npz', sample_ids=np.asarray(sample_ids, dtype='U'), feature_names=np.asarray(feature_names, dtype='U'), counts=np.asarray(values, dtype=np.float64))
    metadata.to_csv(directory / 'metadata.tsv', sep='\t', index=False)
    (directory / 'manifest.json').write_text(json.dumps(dict(manifest), indent=2, sort_keys=True), encoding='utf-8')

def read_full_cohort_prepared(directory: Path) -> tuple[np.ndarray, np.ndarray, list[str], pd.DataFrame, dict[str, Any]]:
    bundle_path = directory / 'counts.npz'
    metadata_path = directory / 'metadata.tsv'
    manifest_path = directory / 'manifest.json'
    if not all((path.is_file() for path in (bundle_path, metadata_path, manifest_path))):
        raise FileNotFoundError(f'Full-cohort inputs are incomplete under {directory}')
    with np.load(bundle_path, allow_pickle=False) as bundle:
        sample_ids = bundle['sample_ids'].astype(str)
        feature_names = bundle['feature_names'].astype(str).tolist()
        counts = bundle['counts'].astype(np.float64)
    metadata = pd.read_csv(metadata_path, sep='\t', dtype={'sample_id': str})
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    validate_axes(sample_ids, feature_names, counts)
    if metadata['sample_id'].astype(str).tolist() != sample_ids.tolist():
        raise ValueError('full-cohort metadata order differs from the sample axis')
    if manifest.get('training_scope') != 'full_cohort':
        raise ValueError('prepared manifest is not a full-cohort contract')
    return (sample_ids, counts, feature_names, metadata, manifest)

def make_fold_plan(metadata: pd.DataFrame, *, subject_column: str, label_column: str, n_splits: int, seed: int) -> pd.DataFrame:
    required = {subject_column, label_column, 'sample_id'}
    if not required.issubset(metadata.columns):
        raise ValueError('fold metadata is missing sample, subject or label identity')
    groups = metadata[subject_column].astype(str).to_numpy()
    labels = metadata[label_column].astype(str).to_numpy()
    samples = metadata['sample_id'].astype(str).to_numpy()
    n_splits = int(n_splits)
    if len(np.unique(groups)) < n_splits:
        raise ValueError(f'need at least {n_splits} independent subjects')
    splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=int(seed))
    try:
        folds = list(splitter.split(np.zeros(len(samples)), labels, groups))
    except ValueError:
        folds = list(GroupKFold(n_splits=n_splits).split(np.zeros(len(samples)), labels, groups))
    rows: list[dict[str, Any]] = []
    for fold, (train_valid, test) in enumerate(folds):
        train_groups = sorted(set(groups[train_valid]))
        local = metadata.loc[metadata[subject_column].astype(str).isin(train_groups)].copy()
        local_labels = local[label_column].astype(str).to_numpy()
        local_groups = local[subject_column].astype(str).to_numpy()
        if len(np.unique(local_groups)) < 2:
            validation_groups: set[str] = set()
        else:
            n_inner = 5 if len(np.unique(local_groups)) >= 5 else 2
            inner = GroupKFold(n_splits=n_inner)
            _, valid_local = next(inner.split(np.zeros(len(local)), local_labels, local_groups))
            validation_groups = set(local_groups[valid_local])
        test_groups = set(groups[test])
        for index, sample_id in enumerate(samples):
            if groups[index] in test_groups:
                role = 'test'
            elif groups[index] in validation_groups:
                role = 'validation'
            else:
                role = 'train'
            rows.append({'sample_id': sample_id, 'subject_id': groups[index], 'fold': int(fold), 'role': role, 'seed': int(seed)})
    plan = pd.DataFrame(rows)
    for fold, current in plan.groupby('fold', sort=True):
        if current.groupby('sample_id')['role'].nunique().max() != 1:
            raise ValueError(f'fold {fold} has inconsistent sample roles')
        if current['role'].value_counts().get('test', 0) == 0:
            raise ValueError(f'fold {fold} has no outer test samples')
    return plan

def canonical_records(sample_ids: Sequence[str], counts: np.ndarray, feature_names: Sequence[str], context: Mapping[str, Any], *, source_id: str) -> tuple[list[dict[str, Any]], list[str], dict[str, str]]:
    matrix = np.asarray(counts, dtype=np.float64)
    validate_axes(sample_ids, feature_names, matrix)
    records, _ = encode_taxonomy_table([str(item) for item in sample_ids], [str(item) for item in feature_names], matrix, str(source_id), context, max_len=MAX_LEN)
    key_to_label: dict[str, str] = {}
    for index, feature in enumerate(feature_names):
        resolution = context['resolver'].resolve_text(str(feature), source='SILVA', feature_key=f'{source_id}:feature:{index}')
        key_to_label.setdefault(str(resolution.data_taxon_key), str(feature))
    return (records, sorted(key_to_label), key_to_label)

def select_record(record: Mapping[str, Any], selected: set[str]) -> dict[str, Any] | None:
    keys = [str(item) for item in record['data_taxon_keys']]
    keep = [index for index, key in enumerate(keys) if key in selected]
    if not keep:
        return None
    out = copy.deepcopy(dict(record))
    for field, value in list(out.items()):
        if isinstance(value, list) and len(value) == len(keys):
            out[field] = [value[index] for index in keep]
    return out

def information_screen(record: Mapping[str, Any], sources: set[str]) -> dict[str, Any]:
    allowed = {'taxonomy', 'cooccurrence', 'abundance'}
    unknown = sources.difference(allowed)
    if unknown:
        raise ValueError(f'unknown information sources: {sorted(unknown)}')
    out = copy.deepcopy(dict(record))
    if 'taxonomy' in sources:
        for field in ('data_taxon_ids', 'data_residual_ids', 'reference_anchor_id', 'reference_match_depth'):
            out[field] = [0] * len(out[field])
    if 'cooccurrence' in sources:
        out['cooccurrence_id'] = [0] * len(out['cooccurrence_id'])
        out['co_available'] = [False] * len(out['co_available'])
    if 'abundance' in sources:
        out['abund_vals'] = [0.0] * len(out['abund_vals'])
    return out

class OrdinalHead(nn.Module):

    def __init__(self, hidden: int, score_values: Sequence[float]):
        super().__init__()
        self.score = nn.Linear(int(hidden), 1)
        self.score_values = tuple((float(value) for value in score_values))
        self.threshold_base = nn.Parameter(torch.tensor(-1.0))
        self.threshold_gaps = nn.Parameter(torch.zeros(max(len(self.score_values) - 2, 0)))

    def thresholds(self) -> torch.Tensor:
        if self.threshold_gaps.numel() == 0:
            return self.threshold_base.reshape(1)
        gaps = F.softplus(self.threshold_gaps) + 0.0001
        return torch.cat((self.threshold_base.reshape(1), self.threshold_base + gaps.cumsum(0)))

    def forward(self, pooled: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        latent = self.score(pooled).squeeze(-1)
        logits = latent[:, None] - self.thresholds()[None, :]
        cumulative = torch.sigmoid(logits)
        probabilities = torch.cat((1.0 - cumulative[:, :1], cumulative[:, :-1] - cumulative[:, 1:], cumulative[:, -1:]), dim=1).clamp_min(1e-08)
        probabilities = probabilities / probabilities.sum(dim=1, keepdim=True)
        score_values = torch.as_tensor(self.score_values, dtype=pooled.dtype, device=pooled.device)
        expected = probabilities @ score_values
        return (expected, probabilities, logits)

class RegressionHead(nn.Module):

    def __init__(self, hidden: int):
        super().__init__()
        self.linear = nn.Linear(int(hidden), 1)

    def forward(self, pooled: torch.Tensor) -> torch.Tensor:
        return self.linear(pooled).squeeze(-1)

class BinaryHead(nn.Module):

    def __init__(self, hidden: int):
        super().__init__()
        self.linear = nn.Linear(int(hidden), 1)

    def forward(self, pooled: torch.Tensor) -> torch.Tensor:
        return self.linear(pooled).squeeze(-1)

class CategoricalHead(nn.Module):

    def __init__(self, hidden: int, n_classes: int):
        super().__init__()
        if int(n_classes) < 2:
            raise ValueError('categorical head needs at least two classes')
        self.linear = nn.Linear(int(hidden), int(n_classes))

    def forward(self, pooled: torch.Tensor) -> torch.Tensor:
        return self.linear(pooled)

def build_head(kind: str, hidden: int, spec: Mapping[str, Any]) -> nn.Module:
    if kind == 'ordinal':
        return OrdinalHead(hidden, spec['score_values'])
    if kind == 'categorical':
        return CategoricalHead(hidden, int(spec['n_classes']))
    if kind == 'regression':
        return RegressionHead(hidden)
    if kind == 'binary':
        return BinaryHead(hidden)
    raise ValueError(f'unsupported predictor kind: {kind}')

def choose_device(value: str) -> torch.device:
    if value == 'auto':
        return torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if value == 'cuda' and (not torch.cuda.is_available()):
        raise RuntimeError('CUDA was requested but is unavailable')
    if value not in {'cpu', 'cuda'}:
        raise ValueError(f'unsupported device: {value}')
    return torch.device(value)

def fit_full_cohort_classifier(context: Mapping[str, Any], records: Sequence[Mapping[str, Any]], labels: np.ndarray, sample_ids: Sequence[str], *, class_names: Sequence[str], seed: int, config: Mapping[str, Any], output_path: Path, device_name: str='auto') -> dict[str, Any]:
    if config.get('loss') != 'cross_entropy' or config.get('training_scope') != 'full_cohort':
        raise ValueError('T2D fitting requires nominal cross-entropy on the full cohort')
    if any(int(config[key]) < 1 for key in ('epochs', 'batch_size', 'max_len')) or float(config['learning_rate']) <= 0 or float(config['weight_decay']) < 0:
        raise ValueError('invalid training parameters')
    names = tuple((str(value) for value in class_names))
    y = np.asarray(labels, dtype=np.int64)
    if len(y) != len(records) or len(y) != len(sample_ids):
        raise ValueError('full-cohort labels, records and sample identities differ')
    if len(names) != 5 or set(y.tolist()) != set(range(len(names))):
        raise ValueError('full-cohort fit requires all five nominal T2D classes')
    device = choose_device(device_name)
    model, adapter = new_task_model(context, device, adaptation='pretrained', seed=int(seed))
    head_spec = {'class_names': list(names), 'n_classes': len(names)}
    head = build_head('categorical', context['config'].d_model, head_spec).to(device)
    parameters = [parameter for parameter in list(model.parameters()) + list(head.parameters()) if parameter.requires_grad]
    if not parameters:
        raise ValueError('no trainable parameters in current foundation adapter')
    before = {name: parameter.detach().clone() for name, parameter in model.named_parameters() if 'lora_b' in name.lower() and ('to_q' in name.lower() or 'to_k' in name.lower())}
    if not before:
        raise ValueError('the fitted model exposes no Q/K LoRA B parameters')
    optimizer = torch.optim.AdamW(parameters, lr=float(config['learning_rate']), weight_decay=float(config['weight_decay']))
    rng = np.random.default_rng(int(seed))
    all_indices = np.arange(len(y), dtype=int)
    batch_size = int(config['batch_size'])
    for _epoch in range(int(config['epochs'])):
        model.train()
        head.train()
        order = rng.permutation(all_indices)
        for start in range(0, len(order), batch_size):
            indices = order[start:start + batch_size]
            batch = collate_task_records(records, indices, int(config['max_len']))
            batch = {key: value.to(device) for key, value in batch.items()}
            target = torch.as_tensor(y[indices], dtype=torch.long, device=device)
            optimizer.zero_grad(set_to_none=True)
            logits = head(pooled_hidden(model, batch))
            loss = F.cross_entropy(logits, target)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(parameters, 1.0)
            optimizer.step()
    deltas = {}
    for name, parameter in model.named_parameters():
        if name in before:
            deltas[name] = float(torch.linalg.vector_norm(parameter.detach() - before[name]).cpu())
    q_update = sum((value for name, value in deltas.items() if 'to_q' in name.lower()))
    k_update = sum((value for name, value in deltas.items() if 'to_k' in name.lower()))
    if not np.isfinite(q_update) or not np.isfinite(k_update) or q_update <= 0 or (k_update <= 0):
        raise RuntimeError('the nominal classifier did not update both Q and K LoRA parameters')
    model.eval()
    head.eval()
    artifact = {'task': str(config['task']), 'fit_scope': 'full_cohort', 'predictor_kind': 'categorical', 'class_names': list(names), 'class_to_index': {name: index for index, name in enumerate(names)}, 'head_spec': head_spec, 'model_state': {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}, 'head_state': {key: value.detach().cpu().clone() for key, value in head.state_dict().items()}, 'adapter': adapter, 'training_config': {key: value for key, value in config.items() if key not in {'abundance', 'labels', 'clinical', 'biosample', 'sample_column', 'patient_column'}}, 'preprocessing': {'max_len': int(config['max_len']), 'top_k': MAX_LEN, 'selection': 'raw abundance descending; canonical key breaks ties', 'abundance': 'one CLR transform on retained microbial view'}, 'model_contract': MODEL_CONTRACT, 'model_asset_source': context['model_asset_source'], 'model_asset_sha256': context['model_asset_sha256'], 'seed': int(seed), 'n_samples': int(len(y)), 'sample_identity_sha256': hashlib.sha256('\n'.join(map(str, sample_ids)).encode()).hexdigest(), 'lora_update_norms': {'q': q_update, 'k': k_update, 'parameters': deltas}, 'epochs_run': int(config['epochs']), 'loss': 'nominal_cross_entropy'}
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = output_path.with_name(output_path.name + '.tmp')
    torch.save(artifact, temporary_path)
    temporary_path.replace(output_path)
    probe = np.arange(min(8, len(records)), dtype=int)
    before_restore = predict_loaded(model, head, 'categorical', records, probe, device, config)['probability']
    restored_model, restored_head, restored, restored_device = restore_predictor(context, output_path, device_name='cuda' if device.type == 'cuda' else 'cpu')
    after_restore = predict_loaded(restored_model, restored_head, 'categorical', records, probe, restored_device, restored['training_config'])['probability']
    if not np.allclose(before_restore, after_restore, atol=1e-07, rtol=1e-07):
        raise AssertionError('restored checkpoint outputs differ from the saved full-cohort model')
    return artifact

def fit_predictor(context: Mapping[str, Any], records: Sequence[Mapping[str, Any]], labels: np.ndarray, train_indices: Sequence[int], validation_indices: Sequence[int], *, kind: str, head_spec: Mapping[str, Any], seed: int, config: Mapping[str, Any], output_path: Path, device_name: str='auto') -> dict[str, Any]:
    device = choose_device(device_name)
    y = np.asarray(labels)
    train = np.asarray(train_indices, dtype=int)
    valid = np.asarray(validation_indices, dtype=int)
    if not len(train) or not len(valid):
        raise ValueError('predictor needs non-empty train and validation partitions')
    model, adapter = new_task_model(context, device, adaptation='pretrained', seed=int(seed))
    head = build_head(kind, context['config'].d_model, head_spec).to(device)
    parameters = [p for p in list(model.parameters()) + list(head.parameters()) if p.requires_grad]
    if not parameters:
        raise ValueError('no trainable parameters in current foundation adapter')
    optimizer = torch.optim.AdamW(parameters, lr=float(config['learning_rate']), weight_decay=float(config['weight_decay']))
    batch_size = int(config['batch_size'])
    max_len = int(config.get('max_len', MAX_LEN))
    rng = np.random.default_rng(int(seed))
    best_state: tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]] | None = None
    best_metric = -float('inf')
    stale = 0
    for _epoch in range(int(config['epochs'])):
        model.train()
        head.train()
        order = rng.permutation(train)
        for start in range(0, len(order), batch_size):
            indices = order[start:start + batch_size]
            batch = collate_task_records(records, indices, max_len)
            batch = {name: value.to(device) for name, value in batch.items()}
            target = torch.as_tensor(y[indices], device=device)
            optimizer.zero_grad(set_to_none=True)
            pooled = pooled_hidden(model, batch)
            if kind == 'ordinal':
                _, _, logits = head(pooled)
                thresholds = torch.arange(logits.shape[1], device=device)
                ordinal_target = (target.long()[:, None] > thresholds[None, :]).to(logits.dtype)
                loss = F.binary_cross_entropy_with_logits(logits, ordinal_target)
            elif kind == 'regression':
                prediction = head(pooled)
                loss = F.mse_loss(prediction, target.to(torch.float32))
            else:
                logits = head(pooled)
                loss = F.binary_cross_entropy_with_logits(logits, target.to(torch.float32))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(parameters, 1.0)
            optimizer.step()
        model.eval()
        head.eval()
        validation = predict_loaded(model, head, kind, records, valid, device, config)
        if kind == 'binary':
            target_valid = y[valid].astype(int)
            if len(np.unique(target_valid)) > 1:
                from sklearn.metrics import roc_auc_score
                metric = float(roc_auc_score(target_valid, validation['probability']))
            else:
                metric = -float(np.mean((target_valid - validation['probability']) ** 2))
        elif kind == 'ordinal':
            metric = -float(np.mean(np.abs(y[valid].astype(float) - validation['prediction'])))
        else:
            metric = -float(np.mean((y[valid].astype(float) - validation['prediction']) ** 2))
        if metric > best_metric:
            best_metric = metric
            best_state = ({key: value.detach().cpu().clone() for key, value in model.state_dict().items()}, {key: value.detach().cpu().clone() for key, value in head.state_dict().items()})
            stale = 0
        else:
            stale += 1
        if stale >= int(config['patience']):
            break
    if best_state is None:
        raise ValueError('validation failed to select a predictor')
    artifact = {'task': str(config['task']), 'predictor_kind': kind, 'head_spec': dict(head_spec), 'model_state': best_state[0], 'head_state': best_state[1], 'adapter': adapter, 'training_config': dict(config), 'preprocessing': {'max_len': max_len, 'top_k': 512, 'selection': 'raw abundance descending; canonical key breaks ties', 'abundance': 'one CLR transform on retained view'}, 'model_contract': MODEL_CONTRACT, 'model_asset_source': context['model_asset_source'], 'model_asset_sha256': context['model_asset_sha256'], 'seed': int(seed), 'best_validation_metric': float(best_metric)}
    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(artifact, output_path)
    return artifact

def restore_predictor(context: Mapping[str, Any], checkpoint: Path, *, device_name: str='auto') -> tuple[nn.Module, nn.Module, dict[str, Any], torch.device]:
    device = choose_device(device_name)
    artifact = torch.load(checkpoint, map_location='cpu', weights_only=False)
    if artifact.get('model_contract') != MODEL_CONTRACT:
        raise ValueError('predictor references a different model contract')
    if artifact.get('model_asset_sha256') != context['model_asset_sha256']:
        raise ValueError('predictor and loaded foundation contract differ')
    model, _adapter = new_task_model(context, device, adaptation='pretrained', seed=int(artifact['seed']))
    model.load_state_dict(artifact['model_state'], strict=True)
    head = build_head(str(artifact['predictor_kind']), context['config'].d_model, artifact['head_spec'])
    head.load_state_dict(artifact['head_state'], strict=True)
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    for parameter in head.parameters():
        parameter.requires_grad_(False)
    model.eval()
    head.to(device).eval()
    return (model, head, artifact, device)

@torch.no_grad()
def predict_loaded(model: nn.Module, head: nn.Module, kind: str, records: Sequence[Mapping[str, Any]], indices: Sequence[int], device: torch.device, config: Mapping[str, Any]) -> dict[str, np.ndarray]:
    selected = np.asarray(indices, dtype=int)
    batch_size = int(config.get('batch_size', 16))
    max_len = int(config.get('max_len', MAX_LEN))
    predictions: list[np.ndarray] = []
    probabilities: list[np.ndarray] = []
    for start in range(0, len(selected), batch_size):
        idx = selected[start:start + batch_size]
        batch = collate_task_records(records, idx, max_len)
        batch = {name: value.to(device) for name, value in batch.items()}
        pooled = pooled_hidden(model, batch)
        if kind == 'ordinal':
            expected, class_probabilities, _ = head(pooled)
            predictions.append(expected.cpu().numpy())
            probabilities.append(class_probabilities.cpu().numpy())
        elif kind == 'categorical':
            class_probabilities = torch.softmax(head(pooled), dim=-1)
            predictions.append(class_probabilities.argmax(dim=-1).cpu().numpy())
            probabilities.append(class_probabilities.cpu().numpy())
        elif kind == 'regression':
            predictions.append(head(pooled).cpu().numpy())
        else:
            if kind != 'binary':
                raise ValueError(f'unsupported predictor kind: {kind}')
            probability = torch.sigmoid(head(pooled))
            predictions.append(probability.cpu().numpy())
            probabilities.append(probability.cpu().numpy())
    result = {'prediction': np.concatenate(predictions) if predictions else np.empty(0)}
    if probabilities:
        result['probability'] = np.concatenate(probabilities)
    return result

def score_checkpoint(context: Mapping[str, Any], checkpoint: Path, records: Sequence[Mapping[str, Any]], *, device_name: str='auto') -> dict[str, np.ndarray]:
    model, head, artifact, device = restore_predictor(context, checkpoint, device_name=device_name)
    return predict_loaded(model, head, str(artifact['predictor_kind']), records, np.arange(len(records)), device, artifact['training_config'])

def grouped_clr(values: np.ndarray, eps: float=1e-12) -> np.ndarray:
    matrix = np.asarray(values, dtype=np.float64)
    if matrix.ndim != 2 or (matrix < 0).any() or (not np.isfinite(matrix).all()):
        raise ValueError('CLR input must be a finite non-negative matrix')
    positive = np.maximum(matrix, float(eps))
    positive = positive / positive.sum(axis=1, keepdims=True)
    logged = np.log(positive)
    return (logged - logged.mean(axis=1, keepdims=True)).astype(np.float32)

def roles_for(plan: pd.DataFrame, fold: int, sample_ids: Sequence[str]) -> dict[str, np.ndarray]:
    selected = plan.loc[plan['fold'].astype(int).eq(int(fold))].copy()
    if selected['sample_id'].duplicated().any():
        raise ValueError(f'fold {fold} contains duplicate sample identities')
    lookup = selected.set_index('sample_id')['role'].to_dict()
    missing = set(map(str, sample_ids)).difference(lookup)
    if missing:
        raise ValueError(f'fold {fold} misses samples: {sorted(missing)[:5]}')
    roles = np.asarray([str(lookup[str(sample)]) for sample in sample_ids])
    return {role: np.flatnonzero(roles == role) for role in ('train', 'validation', 'test')}

def write_rows(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(list(rows)).to_csv(path, sep='\t', index=False)

def load_rows(path: Path) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(path)
    return pd.read_csv(path, sep='\t')
