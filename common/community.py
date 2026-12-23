from __future__ import annotations
from pathlib import Path
from typing import Any, Mapping, Sequence
from collections import defaultdict, deque
import json
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F


def load_bhi_observations(abundance_path: str | Path, taxonomy_path: str | Path, strain_codes: Sequence[str]) -> tuple[pd.DataFrame, list[str], np.ndarray, np.ndarray]:
    codes = [str(code) for code in strain_codes]
    if len(codes) != 15 or len(set(codes)) != len(codes):
        raise ValueError('Gut15 input requires 15 unique strain codes in the declared order')
    table = pd.read_csv(abundance_path, dtype={'sample_id': str, 'assembly_id': str})
    required = {'sample_id', 'assembly_id', *codes}
    missing = sorted(required.difference(table.columns))
    if missing:
        raise ValueError(f'BHI observation table is missing columns: {missing}')
    for code in codes:
        table[code] = pd.to_numeric(table[code], errors='raise')
    values = table[codes].to_numpy(dtype=np.float64)
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError('BHI observed abundances must be finite and non-negative')
    if not np.allclose(values.sum(axis=1), 1.0, atol=1e-06):
        raise ValueError('Each BHI observation must be a relative composition')
    grouped = table.groupby('assembly_id', sort=True, observed=True)
    means = grouped[codes].mean()
    means = means.div(means.sum(axis=1), axis=0)
    replicates = grouped.size().reindex(means.index).astype(int)
    assembly_ids = means.index.astype(str).tolist()
    targets = means.to_numpy(dtype=np.float32)
    if not np.allclose(targets.sum(axis=1), 1.0, atol=1e-06):
        raise ValueError('Replicate-mean BHI targets must sum to one')
    taxonomy = pd.read_csv(taxonomy_path, dtype=str)
    taxonomy_required = {'strain_code', 'paper_species', 'model_taxonomy'}
    absent = sorted(taxonomy_required.difference(taxonomy.columns))
    if absent:
        raise ValueError(f'Named BHI strain taxonomy is missing fields: {absent}')
    taxonomy = taxonomy.set_index('strain_code').reindex(codes)
    if taxonomy[['paper_species', 'model_taxonomy']].isna().any().any():
        raise ValueError('Named taxonomy does not cover all 15 BHI strains')
    lineages: list[str] = []
    for code in codes:
        row = taxonomy.loc[code]
        lineage = str(row['model_taxonomy']).strip().rstrip(';')
        species = str(row['paper_species']).strip()
        if 's__' not in lineage.split(';')[-1]:
            lineage = f"{lineage};s__{species.replace(' ', '_')}"
        else:
            lineage = ';'.join((f"s__{species.replace(' ', '_')}" if part.startswith('s__') else part for part in lineage.split(';')))
        lineages.append(lineage)
    membership = np.zeros((len(assembly_ids), len(codes)), dtype=bool)
    for row_index, assembly_id in enumerate(assembly_ids):
        members = [part.strip() for part in assembly_id.split('-') if part.strip()]
        if not members or len(set(members)) != len(members):
            raise ValueError(f'Invalid declared BHI assembly name: {assembly_id}')
        unknown = sorted(set(members).difference(codes))
        if unknown:
            raise ValueError(f'Assembly {assembly_id} has unknown strain codes: {unknown}')
        for member in members:
            membership[row_index, codes.index(member)] = True
    frame = pd.DataFrame({'assembly_id': assembly_ids, 'richness': membership.sum(axis=1).astype(int), 'n_replicates': replicates.to_numpy(dtype=int), 'target_origin': 'observed_terminal_relative_abundance_assembly_mean', 'membership_origin': 'declared_assembly_id'})
    for position, code in enumerate(codes):
        frame[f'target_{code}'] = targets[:, position]
        frame[f'member_{code}'] = membership[:, position]
    return (frame, lineages, targets, membership)

def encode_bhi_membership(context: Mapping[str, Any], assembly_ids: Sequence[str], lineages: Sequence[str], membership: np.ndarray, *, max_len: int=512) -> list[dict[str, Any]]:
    from common.model import encode_taxonomy_table
    samples = list(map(str, assembly_ids))
    taxa = list(map(str, lineages))
    matrix = np.asarray(membership, dtype=np.float64)
    if matrix.shape != (len(samples), len(taxa)) or matrix.dtype == object:
        raise ValueError('BHI membership matrix does not align with named assembly and strain axes')
    if not np.isin(matrix, (0.0, 1.0)).all() or not matrix.astype(bool).any(axis=1).all():
        raise ValueError('BHI model input must be a non-empty binary assembly membership matrix')
    records, _clr = encode_taxonomy_table(samples, taxa, matrix, 'Gut15_BHI', context, max_len=int(max_len))
    return records

def predict_membership_compositions(model: Any, head: Any, records: Sequence[Mapping[str, Any]], membership: np.ndarray, device: Any, *, max_len: int=512, batch_size: int=32) -> np.ndarray:
    from common.model import collate_task_records, pooled_hidden
    matrix = np.asarray(membership, dtype=bool)
    if matrix.ndim != 2 or len(records) != len(matrix) or (not matrix.any(axis=1).all()):
        raise ValueError('Membership prediction inputs are not aligned or contain an empty assembly')
    predictions: list[np.ndarray] = []
    model.eval()
    head.eval()
    import torch
    with torch.no_grad():
        for start in range(0, len(records), int(batch_size)):
            indices = np.arange(start, min(start + int(batch_size), len(records)), dtype=int)
            batch = collate_task_records(records, indices, int(max_len))
            batch = {name: value.to(device) for name, value in batch.items()}
            membership_tensor = torch.as_tensor(matrix[indices], dtype=torch.bool, device=device)
            predictions.append(head(pooled_hidden(model, batch), membership_tensor).cpu().numpy())
    if not predictions:
        raise ValueError('No membership compositions were predicted')
    result = np.concatenate(predictions, axis=0)
    if not np.isfinite(result).all() or not np.allclose(result[~matrix], 0.0, atol=1e-08):
        raise ValueError('Membership head returned invalid abundance outside declared assemblies')
    return result

def load_topology_distance(path: str | Path, strain_codes: Sequence[str]) -> tuple[np.ndarray, dict[str, Any]]:
    payload = json.loads(Path(path).read_text(encoding='utf-8'))
    raw_edges = payload.get('edges')
    if not isinstance(raw_edges, list) or not raw_edges:
        raise ValueError('The BHI topology reference must contain named edges')
    graph: defaultdict[str, set[str]] = defaultdict(set)
    edge_keys: set[tuple[str, str]] = set()
    for raw_edge in raw_edges:
        if not isinstance(raw_edge, list) or len(raw_edge) != 2:
            raise ValueError(f'Invalid topology edge: {raw_edge}')
        left, right = (str(item).strip() for item in raw_edge)
        edge = tuple(sorted((left, right)))
        if not left or not right or left == right or (edge in edge_keys):
            raise ValueError(f'Invalid or duplicated topology edge: {raw_edge}')
        edge_keys.add(edge)
        graph[left].add(right)
        graph[right].add(left)
    codes = [str(code) for code in strain_codes]
    missing = sorted(set(codes).difference(graph))
    if missing:
        raise ValueError(f'Topology is missing named strain leaves: {missing}')
    nodes = set(graph)
    if len(edge_keys) != len(nodes) - 1:
        raise ValueError('BHI topology must be one connected acyclic tree')
    reached: set[str] = set()
    queue = deque([next(iter(nodes))])
    while queue:
        node = queue.popleft()
        if node in reached:
            continue
        reached.add(node)
        queue.extend(graph[node].difference(reached))
    if reached != nodes:
        raise ValueError('BHI topology is disconnected')
    distance = np.zeros((len(codes), len(codes)), dtype=np.float32)
    for row, source in enumerate(codes):
        current = {source: 0}
        queue = deque([source])
        while queue:
            node = queue.popleft()
            for neighbor in graph[node]:
                if neighbor not in current:
                    current[neighbor] = current[node] + 1
                    queue.append(neighbor)
        for column, target in enumerate(codes):
            distance[row, column] = current[target]
    if not np.allclose(distance, distance.T) or not np.allclose(np.diag(distance), 0):
        raise ValueError('Topology distance matrix is not symmetric with a zero diagonal')
    return (distance, {'source': str(payload.get('source', '')), 'doi': str(payload.get('doi', '')), 'representation': 'topology_only_unweighted', 'branch_lengths_available': False})

def composition_metrics(observed: np.ndarray, predicted: np.ndarray, membership: np.ndarray) -> dict[str, float]:
    truth = np.asarray(observed, dtype=float)
    estimate = np.asarray(predicted, dtype=float)
    declared = np.asarray(membership, dtype=bool)
    if truth.shape != estimate.shape or truth.shape != declared.shape or truth.ndim != 2:
        raise ValueError('Observed, predicted and membership compositions must be aligned matrices')
    if not np.isfinite(estimate).all() or not np.allclose(estimate[~declared], 0.0, atol=1e-08):
        raise ValueError('Predictions must be finite and exactly masked outside membership')
    bray = 0.5 * np.abs(truth - estimate).sum(axis=1)
    js = []
    for left, right, mask in zip(truth, estimate, declared, strict=True):
        p = left[mask]
        q = right[mask]
        midpoint = (p + q) / 2.0
        p_kl = np.sum(p * np.log(np.maximum(p, 1e-12) / np.maximum(midpoint, 1e-12)))
        q_kl = np.sum(q * np.log(np.maximum(q, 1e-12) / np.maximum(midpoint, 1e-12)))
        js.append(float(0.5 * (p_kl + q_kl)))
    positive = declared
    log_truth = np.log(np.maximum(truth[positive], 1e-08))
    log_prediction = np.log(np.maximum(estimate[positive], 1e-08))
    clr_truth = log_truth - np.repeat(np.asarray([np.log(np.maximum(row[mask], 1e-08)).mean() for row, mask in zip(truth, declared, strict=True)]), declared.sum(axis=1))
    clr_prediction = log_prediction - np.repeat(np.asarray([np.log(np.maximum(row[mask], 1e-08)).mean() for row, mask in zip(estimate, declared, strict=True)]), declared.sum(axis=1))
    return {'bray_curtis': float(np.mean(bray)), 'jensen_shannon': float(np.mean(js)), 'clr_rmse': float(np.sqrt(np.mean(np.square(clr_truth - clr_prediction)))), 'n_assemblies': float(len(truth))}
