import itertools
import numpy as np
import pandas as pd

def member_key(members: frozenset[str] | set[str] | tuple[str, ...]) -> str:
    return '|'.join(sorted(members))

def build_contexts(config: dict, codes: list[str], measured_sets: set[frozenset[str]]) -> tuple[pd.DataFrame, pd.DataFrame]:
    sampling = config['sampling']
    richness_values = [int(value) for value in sampling['retained_richness']]
    per_bin = int(sampling['contexts_per_pair_richness'])
    random = np.random.default_rng(int(sampling['random_seed']))
    ordered_codes = sorted(codes)
    context_rows: list[dict[str, object]] = []
    requests: dict[str, frozenset[str]] = {}

    def add_request(members: frozenset[str]) -> str:
        key = member_key(members)
        request_id = f'members:{key}'
        requests[request_id] = members
        return request_id
    for source in ordered_codes:
        for target in ordered_codes:
            if source == target:
                continue
            for richness in richness_values:
                candidate_codes = [code for code in ordered_codes if code != source]
                candidates = []
                for values in itertools.combinations(candidate_codes, richness):
                    retained = frozenset(values)
                    if target not in retained:
                        continue
                    full_members = retained | {source}
                    if retained in measured_sets or full_members in measured_sets:
                        continue
                    candidates.append(retained)
                candidate_count = len(candidates)
                selected_count = min(per_bin, candidate_count)
                if selected_count:
                    chosen_indices = sorted((int(value) for value in random.choice(candidate_count, size=selected_count, replace=False)))
                    selected = [candidates[index] for index in chosen_indices]
                else:
                    selected = []
                for index, retained in enumerate(selected, start=1):
                    full_members = retained | {source}
                    context_rows.append({'context_id': f'{source}->{target}:r{richness}:n{index:02d}', 'source_taxon': source, 'target_taxon': target, 'retained_richness': richness, 'retained_members': member_key(retained), 'full_members': member_key(full_members), 'retained_request_id': add_request(retained), 'full_request_id': add_request(full_members)})
    contexts = pd.DataFrame(context_rows, columns=['context_id', 'source_taxon', 'target_taxon', 'retained_richness', 'retained_members', 'full_members', 'retained_request_id', 'full_request_id'])
    request_rows = [{'request_id': request_id, 'member_set': member_key(members), 'member_count': len(members), 'membership_source': 'declared_membership_only'} for request_id, members in sorted(requests.items())]
    request_frame = pd.DataFrame(request_rows, columns=['request_id', 'member_set', 'member_count', 'membership_source'])
    if not contexts.empty and contexts['context_id'].duplicated().any():
        raise ValueError('Context IDs are not unique')
    if not request_frame.empty and request_frame['request_id'].duplicated().any():
        raise ValueError('Prediction request IDs are not unique')
    return (contexts, request_frame)
