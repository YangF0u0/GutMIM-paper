import hashlib
import numpy as np

def neighbors(matrix, anchor, candidates, k):
    distances = np.linalg.norm(matrix[candidates] - matrix[anchor], axis=1)
    order = np.lexsort((np.asarray(candidates), distances))
    return [candidates[int(index)] for index in order[:k]]

def score_neighborhood(anchor, candidates, ordered, labels, k):
    if len(candidates) < k:
        return {'status': 'insufficient_candidates', 'candidate_count': len(candidates), 'p': None, 'q': None, 'enrichment': None}
    same = sum((labels[index] == labels[anchor] for index in candidates))
    q = same / len(candidates)
    if q == 0 or q == 1:
        return {'status': 'no_same_label_candidates' if q == 0 else 'no_other_label_candidates', 'candidate_count': len(candidates), 'p': None, 'q': q, 'enrichment': None}
    p = sum((labels[index] == labels[anchor] for index in ordered)) / k
    return {'status': 'ok', 'candidate_count': len(candidates), 'p': p, 'q': q, 'enrichment': (p - q) / (1 - q)}

def candidate_field(label_name):
    return 'candidate_sample_ids_site' if label_name == 'label_site' else 'candidate_sample_ids_compartment'

def rng_for(case_id, condition, seed):
    material = f'{seed}|{case_id}|{condition}'.encode()
    value = int.from_bytes(hashlib.sha256(material).digest()[:8], 'little')
    return np.random.default_rng(value)
