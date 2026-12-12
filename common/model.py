"""Shared loading and input conversion for supervised disease tasks."""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
from typing import Any, Mapping, Sequence
import numpy as np
import torch
import torch.nn as nn
from common.io import source_root
import sys
sys.path.insert(0, str(source_root()))
from model.config import ModelConfig, load_yaml
from model.contracts import model_input_dict
from model.tokenization import collate_tokens
from model.pretrain_model import GutTUMPretrainModel
from model.robust_evaluation_contract import load_formal_contract
from model.taxonomy import TaxonomyPool, TaxonomyResolver, TaskVocabulary
from model.tokenization import encode_sample

def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()

def fingerprint(values: Any) -> str:
    payload = json.dumps(values, sort_keys=True, separators=(',', ':'), ensure_ascii=False).encode()
    return hashlib.sha256(payload).hexdigest()

def load_task_context(project_root: str | Path, contract_relative_path: str='downstream/robust_representations/model_contract.json') -> dict[str, Any]:
    root = Path(project_root).resolve(strict=True)
    contract_path = (root / contract_relative_path).resolve(strict=True)
    if not contract_path.is_relative_to(root):
        raise ValueError('model contract path must stay under the GutMIM repository')
    contract = load_formal_contract(root, contract_path)
    pretrain_config = load_yaml(root / contract['config'])
    declared_model = dict(pretrain_config.get('model', {}))
    model_values = dict(contract['model_configuration'])
    if any((model_values.get(key) != value for key, value in declared_model.items())):
        raise ValueError('pretraining model configuration differs from the registered model contract')
    config = ModelConfig(**model_values)
    pool_path = root / contract['taxonomy_pool_manifest']
    vocabulary_path = root / contract['data_task_vocabulary']
    pool = TaxonomyPool.load(pool_path)
    vocabulary = TaskVocabulary.load(vocabulary_path)
    if pool.pool_fingerprint != contract['asset_fingerprints']['taxonomy_pool']:
        raise ValueError('taxonomy pool fingerprint differs from the registered model contract')
    if vocabulary.task_fingerprint != contract['asset_fingerprints']['data_task_vocabulary'] or vocabulary.data_identity_fingerprint != contract['asset_fingerprints']['data_identity_fingerprint']:
        raise ValueError('task vocabulary fingerprints differ from the registered model contract')
    co_payload = torch.load(root / contract['cooccurrence_asset'], map_location='cpu', weights_only=False)
    if co_payload.get('data_identity_fingerprint') != vocabulary.data_identity_fingerprint:
        raise ValueError('official co-occurrence prior does not match the task vocabulary')
    keys = co_payload.get('data_taxon_keys')
    available = co_payload.get('available')
    if not isinstance(keys, list) or not isinstance(available, torch.Tensor):
        raise ValueError('official co-occurrence prior has an invalid frozen vocabulary')
    co_map = {str(key): index + 1 for index, key in enumerate(keys)}
    available_ids = {index + 1 for index, flag in enumerate(available[1:].tolist()) if bool(flag)}
    checkpoint = torch.load(root / contract['checkpoint'], map_location='cpu', weights_only=False)
    if checkpoint.get('asset_fingerprints') != contract.get('asset_fingerprints'):
        raise ValueError('official checkpoint asset fingerprints differ from the registered model contract')
    if not isinstance(checkpoint.get('model_state_dict'), Mapping):
        raise ValueError('official checkpoint lacks model_state_dict')
    return {'root': root, 'contract': contract, 'config': config, 'base_state': checkpoint['model_state_dict'], 'pool': pool, 'resolver': TaxonomyResolver(pool), 'vocabulary': vocabulary, 'cooccurrence_map': co_map, 'cooccurrence_available': available_ids, 'model_asset_source': contract['checkpoint'], 'model_asset_sha256': contract['checkpoint_sha256']}

class LoRALinear(nn.Module):

    def __init__(self, base: nn.Linear, rank: int=8, alpha: float=16.0, dropout: float=0.05):
        super().__init__()
        if rank < 1:
            raise ValueError('LoRA rank must be positive')
        self.base = base
        for parameter in self.base.parameters():
            parameter.requires_grad_(False)
        self.scale = float(alpha) / int(rank)
        self.dropout = nn.Dropout(float(dropout))
        self.lora_a = nn.Linear(base.in_features, int(rank), bias=False)
        self.lora_b = nn.Linear(int(rank), base.out_features, bias=False)
        nn.init.kaiming_uniform_(self.lora_a.weight, a=np.sqrt(5))
        nn.init.zeros_(self.lora_b.weight)

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        return self.base(values) + self.lora_b(self.lora_a(self.dropout(values))) * self.scale

def new_task_model(context: Mapping[str, Any], device: torch.device, *, adaptation: str='pretrained', seed: int=42) -> tuple[GutTUMPretrainModel, dict[str, Any]]:
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))
    contract = context['contract']
    root = Path(context['root'])
    model = GutTUMPretrainModel(context['config'], pool_manifest=str(root / contract['taxonomy_pool_manifest']), taxonomy_asset=str(root / contract['taxonomy_asset']), data_task_vocabulary=str(root / contract['data_task_vocabulary']), cooccurrence_asset=str(root / contract['cooccurrence_asset']), cooccurrence_corpus=str(root / contract['cooccurrence_corpus_manifest']))
    if model.asset_fingerprints != dict(contract['asset_fingerprints']):
        raise ValueError('model priors differ from the registered formal checkpoint contract')
    if adaptation == 'pretrained':
        model.load_state_dict(context['base_state'], strict=True)
    elif adaptation in {'random_init', 'random_init_lora'}:
        pass
    else:
        raise ValueError(f'unsupported model initialization: {adaptation}')
    lora_modules: list[str] = []
    use_lora_scope = adaptation in {'pretrained', 'random_init_lora'}
    if use_lora_scope:
        for parameter in model.parameters():
            parameter.requires_grad_(False)

        def inject(parent: nn.Module, prefix: str='') -> None:
            for name, child in list(parent.named_children()):
                full_name = f'{prefix}.{name}' if prefix else name
                if name in {'to_q', 'to_k', 'to_v'} and isinstance(child, nn.Linear):
                    setattr(parent, name, LoRALinear(child))
                    lora_modules.append(full_name)
                else:
                    inject(child, full_name)
        inject(model.backbone)
        for parameter in model.fusion.parameters():
            parameter.requires_grad_(True)
    else:
        for parameter in model.parameters():
            parameter.requires_grad_(True)
    model.to(device)
    if use_lora_scope and (not lora_modules):
        raise ValueError('the registered Performer backbone exposes no q/k/v linear layers for LoRA')
    return (model, {'initialization': adaptation, 'adapter': 'LoRA rank 8 alpha 16' if use_lora_scope else 'full model', 'lora_modules': lora_modules})

def encode_taxonomy_table(sample_ids: Sequence[str], feature_names: Sequence[str], values: np.ndarray, source_id: str, context: Mapping[str, Any], max_len: int=512, clr_eps: float=1e-12) -> tuple[list[dict[str, Any]], np.ndarray]:
    matrix = np.asarray(values, dtype=np.float64)
    if matrix.ndim != 2 or matrix.shape != (len(sample_ids), len(feature_names)):
        raise ValueError('sample, taxonomy, and abundance axes are inconsistent')
    if np.any(~np.isfinite(matrix)) or np.any(matrix < 0):
        raise ValueError('abundance values must be finite and non-negative')
    resolver: TaxonomyResolver = context['resolver']
    vocabulary: TaskVocabulary = context['vocabulary']
    co_map = context['cooccurrence_map']
    co_available = context['cooccurrence_available']
    resolved = []
    for position, feature in enumerate(feature_names):
        resolved.append(resolver.resolve_text(str(feature), source='SILVA', feature_key=f'{source_id}:feature:{position}'))
    records: list[dict[str, Any]] = []
    feature_count = max(vocabulary.data_taxon_id_by_key.values(), default=0)
    baseline = np.zeros((len(sample_ids), feature_count), dtype=np.float32)
    for sample_pos, sample_id in enumerate(sample_ids):
        by_key: dict[str, dict[str, Any]] = {}
        for position in np.flatnonzero(matrix[sample_pos] > 0):
            amount = float(matrix[sample_pos, position])
            resolution = resolved[int(position)]
            key = str(resolution.data_taxon_key)
            row = by_key.get(key)
            if row is None:
                row = {'sample_id': str(sample_id), 'source_id': str(source_id), 'split': 'evaluation', 'data_taxon_key': key, 'data_taxon_id': int(vocabulary.data_taxon_id_by_key.get(key, 0)), 'data_residual_id': int(vocabulary.residual_id(key)), 'data_trusted_depth': int(resolution.data_trusted_depth), 'reference_anchor_id': int(resolution.reference_anchor_id), 'reference_match_depth': int(resolution.reference_match_depth), 'task_node_id': int(vocabulary.task_node_id(key)), 'abundance_raw': 0.0}
                levels = vocabulary.level_ids(key)
                for level, rank in enumerate(('domain', 'phylum', 'class', 'order', 'family', 'genus')):
                    row[f'taxonomy_{rank}_id'] = int(levels[level])
                    row[f'taxonomy_{rank}_mask'] = int(levels[level] >= 0 and level < resolution.data_trusted_depth)
                by_key[key] = row
            row['abundance_raw'] += amount
        rows = [by_key[key] for key in sorted(by_key)]
        if not rows:
            raise ValueError(f'sample has no positive taxonomy features: {sample_id}')
        record = encode_sample(rows, vocabulary, co_map, co_available, int(max_len), float(clr_eps))
        if str(record['sample_id']) != str(sample_id):
            raise ValueError('token conversion changed the sample identifier')
        record['input_mask'] = [True] * len(record['token_ids'])
        records.append(record)
        for taxon_id, abundance in zip(record['data_taxon_ids'], record['abund_vals'], strict=True):
            feature_index = int(taxon_id) - 1
            if 0 <= feature_index < feature_count:
                baseline[sample_pos, feature_index] += float(abundance)
    return (records, baseline)

def collate_task_records(records: Sequence[Mapping[str, Any]], indices: Sequence[int], max_len: int=512) -> dict[str, Any]:
    batch = collate_tokens([records[int(index)] for index in indices], int(max_len))
    return model_input_dict(batch)

def pooled_hidden(model: GutTUMPretrainModel, batch: Mapping[str, Any]) -> torch.Tensor:
    output = model(dict(batch))
    mask = batch['input_mask'].bool()
    hidden = output['hidden_states']
    return (hidden * mask.unsqueeze(-1)).sum(dim=1) / mask.sum(dim=1, keepdim=True).clamp_min(1)

class BinaryHead(nn.Module):

    def __init__(self, hidden: int):
        super().__init__()
        self.linear = nn.Linear(int(hidden), 1)

    def forward(self, pooled: torch.Tensor) -> torch.Tensor:
        return self.linear(pooled).squeeze(-1)

def predict_binary_model(model: GutTUMPretrainModel, head: BinaryHead, records: Sequence[Mapping[str, Any]], indices: Sequence[int], device: torch.device, config: Mapping[str, Any]) -> np.ndarray:
    model.eval()
    head.eval()
    values = []
    batch_size = int(config['batch_size'])
    with torch.no_grad():
        for start in range(0, len(indices), batch_size):
            selected = np.asarray(indices[start:start + batch_size], dtype=int)
            batch = collate_task_records(records, selected, int(config['max_len']))
            batch = {name: value.to(device) for name, value in batch.items()}
            values.append(torch.sigmoid(head(pooled_hidden(model, batch))).cpu().numpy())
    return np.concatenate(values) if values else np.empty(0, dtype=np.float32)

class OriginalLabelWiseAttention(nn.Module):

    def __init__(self, hidden: int, labels: int):
        super().__init__()
        self.query = nn.Parameter(torch.randn(labels, hidden) * 0.02)
        self.bias = nn.Parameter(torch.zeros(labels))

    def forward(self, hidden: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        scores = torch.einsum('bld,cd->bcl', hidden, self.query).masked_fill(~mask[:, None, :], -10000.0)
        weights = torch.softmax(scores, dim=-1)
        pooled = torch.einsum('bcl,bld->bcd', weights, hidden)
        return (pooled * self.query[None, :, :]).sum(-1) / np.sqrt(hidden.shape[-1]) + self.bias[None, :]

class DecoupledMultilabelHead(nn.Module):

    def __init__(self, hidden: int, labels: int):
        super().__init__()
        self.query = nn.Parameter(torch.randn(labels, hidden) * 0.02)
        self.classifier_weight = nn.Parameter(torch.empty(labels, hidden))
        nn.init.xavier_uniform_(self.classifier_weight)
        self.bias = nn.Parameter(torch.zeros(labels))

    def forward(self, hidden: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        scores = torch.einsum('bld,cd->bcl', hidden, self.query).masked_fill(~mask[:, None, :], -10000.0)
        weights = torch.softmax(scores, dim=-1)
        pooled = torch.einsum('bcl,bld->bcd', weights, hidden)
        return (pooled * self.classifier_weight[None, :, :]).sum(dim=-1) + self.bias[None, :]
