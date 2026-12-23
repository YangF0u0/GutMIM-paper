from collections.abc import Mapping
import math
import numpy as np
import pandas as pd
from common.interaction_response import relative_share_response
RICHNESS_LABEL = {4:'r4', 7:'r7', 10:'r10'}


def score_multibackground(contexts: pd.DataFrame, predictions: Mapping[str, Mapping[str, float]], method: str, seed: int, codes: list[str], richness_values: list[int]) -> tuple[pd.DataFrame, pd.DataFrame]:
    required = {'context_id', 'source_taxon', 'target_taxon', 'retained_richness', 'retained_members', 'full_members', 'retained_request_id', 'full_request_id'}
    missing = sorted(required.difference(contexts.columns))
    if missing:
        raise ValueError(f'Context manifest lacks required fields: {missing}')
    context_rows: list[dict[str, object]] = []
    for row in contexts.itertuples(index=False):
        retained_members = str(row.retained_members).split('|')
        source = str(row.source_taxon)
        target = str(row.target_taxon)
        retained_set = frozenset(retained_members)
        full_set = retained_set | {source}
        if source == target or source in retained_set or target not in retained_set:
            raise ValueError(f'Invalid direction or membership for context {row.context_id}')
        if str(row.full_members) != '|'.join(sorted(full_set)):
            raise ValueError(f'Full member set does not equal retained members plus source for context {row.context_id}')
        full = predictions.get(str(row.full_request_id))
        retained = predictions.get(str(row.retained_request_id))
        if full is None or retained is None:
            u, v, score, reason = (math.nan, math.nan, math.nan, 'missing_context_composition')
        else:
            u, v, score, reason = relative_share_response(full, retained, target, retained_members)
        context_rows.append({'method': method, 'seed': int(seed), 'context_id': str(row.context_id), 'source_taxon': source, 'target_taxon': target, 'retained_richness': int(row.retained_richness), 'retained_members': str(row.retained_members), 'full_members': str(row.full_members), 'u_full_reclosed_share': u, 'v_retained_reclosed_share': v, 'context_response': score, 'missing_reason': reason})
    context_scores = pd.DataFrame(context_rows)
    edge_rows: list[dict[str, object]] = []
    for source in codes:
        for target in codes:
            if source == target:
                continue
            edge_contexts = context_scores.loc[context_scores['source_taxon'].eq(source) & context_scores['target_taxon'].eq(target)]
            bin_means: dict[int, float] = {}
            bin_counts: dict[int, int] = {}
            bin_expected: dict[int, int] = {}
            for richness in richness_values:
                block = edge_contexts.loc[edge_contexts['retained_richness'].eq(richness)]
                values = pd.to_numeric(block['context_response'], errors='coerce').to_numpy(dtype=float)
                finite = values[np.isfinite(values)]
                bin_means[richness] = float(finite.mean()) if len(finite) else math.nan
                bin_counts[richness] = int(len(finite))
                bin_expected[richness] = int(len(block))
            complete_bins = all((math.isfinite(bin_means[value]) for value in richness_values))
            d_value = float(np.mean([bin_means[value] for value in richness_values])) if complete_bins else math.nan
            missing_bins = [RICHNESS_LABEL.get(value, f'r{value}') for value in richness_values if not math.isfinite(bin_means[value])]
            edge_rows.append({'method': method, 'seed': int(seed), 'source_taxon': source, 'target_taxon': target, 'D': d_value, 'n_contexts': int(sum(bin_expected.values())), 'n_effective_contexts': int(sum(bin_counts.values())), 'D_r4': bin_means.get(4, math.nan), 'D_r7': bin_means.get(7, math.nan), 'D_r10': bin_means.get(10, math.nan), 'n_effective_r4': bin_counts.get(4, 0), 'n_effective_r7': bin_counts.get(7, 0), 'n_effective_r10': bin_counts.get(10, 0), 'missing_D_reason': '' if complete_bins else 'missing_richness_bins:' + '|'.join(missing_bins)})
    edge_scores = pd.DataFrame(edge_rows)
    edge_scores['source_rms'] = math.nan
    edge_scores['score'] = math.nan
    edge_scores['source_status'] = 'incomplete_source_D_coverage'
    edge_scores['missing_reason'] = edge_scores['missing_D_reason']
    for _source, index in edge_scores.groupby('source_taxon', sort=False).groups.items():
        source_rows = edge_scores.loc[index]
        values = pd.to_numeric(source_rows['D'], errors='coerce').to_numpy(dtype=float)
        if len(values) != len(codes) - 1 or not np.isfinite(values).all():
            edge_scores.loc[index, 'missing_reason'] = 'incomplete_source_D_coverage'
            continue
        rms = float(np.sqrt(np.mean(np.square(values))))
        edge_scores.loc[index, 'source_rms'] = rms
        if rms == 0.0 and np.equal(values, 0.0).all():
            edge_scores.loc[index, 'score'] = 0.0
            edge_scores.loc[index, 'source_status'] = 'all_zero_source'
            edge_scores.loc[index, 'missing_reason'] = ''
        elif math.isfinite(rms) and rms > 0:
            edge_scores.loc[index, 'score'] = values / rms
            edge_scores.loc[index, 'source_status'] = 'scaled'
            edge_scores.loc[index, 'missing_reason'] = ''
        else:
            edge_scores.loc[index, 'missing_reason'] = 'invalid_source_rms'
    return (context_scores, edge_scores)
