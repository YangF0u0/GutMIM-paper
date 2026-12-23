from __future__ import annotations
import json
from pathlib import Path
from torch.utils.data import Dataset
from gutmim.taxonomy import IDENTITY_CONTRACT
from typing import Any, Mapping, Sequence
import numpy as np
import torch
from gutmim.contracts import NORMAL_ID, PAD_ID, TAXONOMY_LEVELS, validate_data_targets, validate_model_inputs
from gutmim.taxonomy import TaskVocabulary


def clr(values: Sequence[float], eps: float=1e-12) -> list[float]:
    array = np.asarray(values, dtype=np.float64)
    if array.ndim != 1 or array.size == 0 or np.any(~np.isfinite(array)) or np.any(array <= 0):
        raise ValueError('CLR requires a non-empty vector of finite positive values')
    probabilities = array / array.sum()
    logs = np.log(np.maximum(probabilities, float(eps)))
    return (logs - logs.mean()).astype(np.float32).tolist()

def select_top_k(rows: Sequence[Mapping[str, Any]], max_len: int) -> list[Mapping[str, Any]]:
    positive = [row for row in rows if float(row['abundance_raw']) > 0]
    if len(positive) > max_len:
        positive = sorted(positive, key=lambda row: (-float(row['abundance_raw']), str(row['data_taxon_key'])))[:max_len]
    return sorted(positive, key=lambda row: str(row['data_taxon_key']))

def encode_sample(rows: Sequence[Mapping[str, Any]], task_vocabulary: TaskVocabulary, cooccurrence: Mapping[str, int], available: set[int], max_len: int, eps: float=1e-12) -> dict[str, Any]:
    selected = select_top_k(rows, max_len)
    if not selected:
        raise ValueError('a model sample must contain at least one positive data identity')
    values = clr([float(row['abundance_raw']) for row in selected], eps)
    return {'sample_id': str(selected[0]['sample_id']), 'source_id': ';'.join(sorted({source for row in selected for source in str(row['source_id']).split(';') if source})), 'source_ids': [str(row.get('source_ids', row.get('source_id', ''))) for row in selected], 'source_feature_keys': [str(row.get('source_feature_keys', '[]')) for row in selected], 'split': str(selected[0]['split']), 'data_taxon_keys': [str(row['data_taxon_key']) for row in selected], 'token_ids': [NORMAL_ID] * len(selected), 'data_taxon_ids': [int(row['data_taxon_id']) for row in selected], 'data_residual_ids': [int(row['data_residual_id']) for row in selected], 'taxonomy_ids': [[int(row[f'taxonomy_{rank}_id']) for rank in ('domain', 'phylum', 'class', 'order', 'family', 'genus')] for row in selected], 'taxonomy_level_mask': [[bool(int(row[f'taxonomy_{rank}_mask'])) for rank in ('domain', 'phylum', 'class', 'order', 'family', 'genus')] for row in selected], 'data_trusted_depth': [int(row['data_trusted_depth']) for row in selected], 'reference_anchor_id': [int(row['reference_anchor_id']) for row in selected], 'reference_match_depth': [int(row['reference_match_depth']) for row in selected], 'task_node_id': [int(row['task_node_id']) for row in selected], 'cooccurrence_id': [int(cooccurrence.get(str(row['data_taxon_key']), 0)) for row in selected], 'co_available': [int(cooccurrence.get(str(row['data_taxon_key']), 0)) in available for row in selected], 'abund_vals': values}

def collate_tokens(items: list[Mapping[str, Any]], max_len: int) -> dict[str, Any]:
    if not items:
        raise ValueError('cannot collate an empty token batch')
    lengths: list[int] = []
    for item in items:
        n = len(item['token_ids'])
        if not 1 <= n <= max_len:
            raise ValueError('token shard contains an invalid real-token length')
        lengths.append(n)
    batch_len = max(lengths)
    fields = ('token_ids', 'data_taxon_ids', 'data_residual_ids', 'taxonomy_ids', 'taxonomy_level_mask', 'data_trusted_depth', 'reference_anchor_id', 'reference_match_depth', 'task_node_id', 'cooccurrence_id', 'co_available', 'abund_vals')
    tensor_data: dict[str, list[torch.Tensor]] = {key: [] for key in fields}
    sample_ids: list[str] = []
    for item in items:
        n = len(item['token_ids'])
        pad = batch_len - n
        tensor_data['token_ids'].append(torch.tensor(item['token_ids'] + [PAD_ID] * pad, dtype=torch.long))
        tensor_data['data_taxon_ids'].append(torch.tensor(item['data_taxon_ids'] + [0] * pad, dtype=torch.long))
        tensor_data['data_residual_ids'].append(torch.tensor(item['data_residual_ids'] + [0] * pad, dtype=torch.long))
        tensor_data['taxonomy_ids'].append(torch.tensor(item['taxonomy_ids'] + [[-1] * TAXONOMY_LEVELS] * pad, dtype=torch.long))
        tensor_data['taxonomy_level_mask'].append(torch.tensor(item['taxonomy_level_mask'] + [[False] * TAXONOMY_LEVELS] * pad, dtype=torch.bool))
        tensor_data['data_trusted_depth'].append(torch.tensor(item['data_trusted_depth'] + [0] * pad, dtype=torch.long))
        tensor_data['reference_anchor_id'].append(torch.tensor(item['reference_anchor_id'] + [0] * pad, dtype=torch.long))
        tensor_data['reference_match_depth'].append(torch.tensor(item['reference_match_depth'] + [0] * pad, dtype=torch.long))
        tensor_data['task_node_id'].append(torch.tensor(item['task_node_id'] + [0] * pad, dtype=torch.long))
        tensor_data['cooccurrence_id'].append(torch.tensor(item['cooccurrence_id'] + [0] * pad, dtype=torch.long))
        tensor_data['co_available'].append(torch.tensor(item['co_available'] + [False] * pad, dtype=torch.bool))
        tensor_data['abund_vals'].append(torch.tensor(item['abund_vals'] + [0.0] * pad, dtype=torch.float32))
        sample_ids.append(str(item['sample_id']))
    batch = {key: torch.stack(value) for key, value in tensor_data.items()}
    batch['input_mask'] = batch['token_ids'].ne(PAD_ID)
    batch['sample_ids'] = sample_ids
    validate_data_targets(batch)
    validate_model_inputs({key: batch[key] for key in ('token_ids', 'data_taxon_ids', 'data_residual_ids', 'reference_anchor_id', 'reference_match_depth', 'cooccurrence_id', 'co_available', 'abund_vals', 'input_mask')})
    return batch


class TokenDataset(Dataset):

    def __init__(self, manifest_path: str | Path, split: str):
        manifest_file = Path(manifest_path).expanduser().resolve()
        payload = json.loads(manifest_file.read_text(encoding='utf-8'))
        if payload.get('schema') != 'guttum.token_build.data_identity' or payload.get('identity_contract') != IDENTITY_CONTRACT:
            raise ValueError('unsupported token build identity contract')
        self.manifest_path = manifest_file
        self.max_len = int(payload['max_len'])
        self.items: list[dict[str, Any]] = []
        for shard in payload.get('shards', []):
            shard_path = Path(str(shard))
            if not shard_path.is_absolute():
                shard_path = (manifest_file.parent / shard_path).resolve()
            entries = torch.load(shard_path, map_location='cpu', weights_only=False)
            if not isinstance(entries, list):
                raise ValueError(f'token shard must contain a list: {shard_path}')
            self.items.extend((item for item in entries if str(item.get('split')) == split))
        if not self.items:
            raise ValueError(f'token build contains no samples for split={split!r}')

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, index: int) -> dict[str, Any]:
        return self.items[index]
