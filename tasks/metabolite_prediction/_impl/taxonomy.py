from __future__ import annotations
import re
from collections import defaultdict

def map_prism_taxa(source_labels, taxonomy_pool):
    """Resolve a PRISM species label only when its genus has one pool lineage."""
    by_genus = defaultdict(set)
    for node in taxonomy_pool.nodes:
        labels = tuple((str(value) for value in node.get('labels', ())))
        if len(labels) == 6 and all(labels):
            key = re.sub('[^a-z0-9]', '', labels[-1].casefold())
            by_genus[key].add(labels)
    mapped = []
    for label in source_labels:
        genus = label.split('_', 1)[0]
        key = re.sub('[^a-z0-9]', '', genus.casefold())
        candidates = by_genus.get(key, set())
        mapped.append('.'.join(next(iter(candidates))) if len(candidates) == 1 else None)
    return mapped

def silva_path(feature: str) -> str:
    parts = feature.split('.')
    if len(parts) != 6 or any((not part for part in parts)):
        raise ValueError(f'Expected a complete six-rank taxonomy path: {feature}')
    return ';'.join((f'{rank}__{part}' for rank, part in zip(('d', 'p', 'c', 'o', 'f', 'g'), parts)))
