from __future__ import annotations
import csv,re
from collections import defaultdict
from pathlib import Path
import numpy as np

def load_gutbugs_genus(path: Path):
    with path.open(encoding='utf-8', newline='') as handle:
        reader = csv.reader(handle, delimiter='\t')
        header = next(reader)
        samples = [value.removesuffix('.relative_abundance') for value in header[1:]]
        if len(samples) != len(set(samples)):
            raise ValueError('Duplicate GutBugs sample ID')
        features, columns = ([], [])
        for row in reader:
            parts = row[0].split('|')
            if len(parts) != 6 or not parts[-1].startswith('g__') or parts[-1] == 'g__':
                continue
            labels = [part.split('__', 1)[1] for part in parts]
            feature = '.'.join(labels)
            if feature in features:
                raise ValueError(f'Duplicate GutBugs genus: {feature}')
            if len(row) != len(header):
                raise ValueError(f'Ragged GutBugs genus row: {feature}')
            features.append(feature)
            columns.append([float(value) for value in row[1:]])
    if not columns:
        raise ValueError('GutBugs table contains no genus profiles')
    matrix = np.asarray(columns, dtype=float).T
    sums = matrix.sum(axis=1)
    if not np.isfinite(matrix).all() or (matrix < 0).any() or (sums <= 0).any():
        raise ValueError('Invalid GutBugs genus abundance')
    if not (np.allclose(sums, 100, atol=0.5, rtol=0) or np.allclose(sums, 1, atol=0.005, rtol=0)):
        raise ValueError('GutBugs genus abundance is neither percent nor unit relative abundance')
    matrix = matrix / sums[:, None]
    return ({sample: matrix[i].astype(np.float32) for i, sample in enumerate(samples)}, features)

def fmt_longitudinal_rows(metadata, sample_vectors, treatment):
    recipients = [row for row in metadata if row['Participant_type'] == 'Recipient' and row['Treatment'] == treatment]
    result = []
    for person in sorted({row['Participant_ID'] for row in recipients}):
        rows = [row for row in recipients if row['Participant_ID'] == person]
        matches = {time: [row for row in rows if row['Timepoint'] == time] for time in ('Baseline', 'Week 6', 'Week 12', 'Week 26')}
        if len(matches['Baseline']) != 1 or any((len(items) > 1 for items in matches.values())):
            raise ValueError(f'Invalid longitudinal sample multiplicity: {person}')
        baseline = matches['Baseline'][0]
        result.append({'participant_id': person, 'treatment_batch': baseline['Treatment_batch'], 'sample_ids': {time: items[0]['Sample_ID'] if items else None for time, items in matches.items()}, 'vectors': {time: sample_vectors[items[0]['Sample_ID']] if items else None for time, items in matches.items()}})
    return result

def silva_path(feature: str) -> str:
    parts = feature.split('.')
    if len(parts) != 6 or any((not part for part in parts)):
        raise ValueError(f'Expected a complete six-rank taxonomy path: {feature}')
    return ';'.join((f'{rank}__{part}' for rank, part in zip(('d', 'p', 'c', 'o', 'f', 'g'), parts)))

def natural_order(values):
    return sorted(values, key=lambda value: (0, int(value)) if str(value).isdigit() else (1, str(value)))

def unit_sum(values):
    vector = np.asarray(values, dtype=np.float64)
    if np.any(vector < 0) or not np.isfinite(vector).all() or vector.sum() <= 0:
        raise ValueError('Invalid donor pool composition')
    return (vector / vector.sum()).astype(np.float32)
