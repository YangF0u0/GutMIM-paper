from __future__ import annotations
from collections import defaultdict
import numpy as np

def validate_grouped_splits(manifest, sample_ids, independent_units):
    sample_set = set(sample_ids)
    unit_by_sample = dict(zip(sample_ids, independent_units))
    if manifest.get('independent_unit_axis') != independent_units:
        raise ValueError('prepared independent-unit mapping differs from the split manifest')
    test_counts = defaultdict(int)
    unit_test_fold_ids = defaultdict(set)
    split_folds = manifest.get('folds', [])
    if not split_folds:
        raise ValueError('split manifest has no outer folds')
    for split in split_folds:
        partitions = {name: list(split.get(f'{name}_ids', [])) for name in ('fit', 'validation', 'test')}
        if any((len(values) != len(set(values)) for values in partitions.values())):
            raise ValueError(f"split fold {split.get('fold')} repeats a sample within a partition")
        if any((sample not in sample_set for values in partitions.values() for sample in values)):
            raise ValueError(f"split fold {split.get('fold')} contains an unknown sample")
        combined = [sample for values in partitions.values() for sample in values]
        if len(combined) != len(sample_set) or set(combined) != sample_set:
            raise ValueError(f"split fold {split.get('fold')} does not partition the full sample axis")
        groups = {name: {unit_by_sample[sample] for sample in values} for name, values in partitions.items()}
        names = ('fit', 'validation', 'test')
        if any((groups[a] & groups[b] for i, a in enumerate(names) for b in names[i + 1:])):
            raise ValueError(f"independent unit leaks across fit, validation, or test in fold {split.get('fold')}")
        for sample in partitions['test']:
            test_counts[sample] += 1
            unit_test_fold_ids[unit_by_sample[sample]].add(int(split['fold']))
    if set(test_counts) != sample_set or any((count != 1 for count in test_counts.values())):
        raise ValueError('outer test folds do not cover every sample exactly once')
    if any((len(fold_ids) != 1 for fold_ids in unit_test_fold_ids.values())):
        raise ValueError('independent unit appears in multiple outer test folds')
