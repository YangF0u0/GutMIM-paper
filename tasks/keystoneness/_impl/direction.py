from __future__ import annotations
import argparse
from collections import Counter
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from tasks.keystoneness._impl.names import literature_name_for_genus, qualify_genus_name
from tasks.keystoneness._impl.paths import GUTMIM_ARTIFACTS, RESULTS_DISCOVERY
CLASS_ORDER = ('normal_glycemia', 'IFG', 'IGT', 'IFG+IGT', 'untreated_T2D')
COMPARISONS = (('IFG', 'normal_glycemia'), ('IGT', 'normal_glycemia'), ('IFG+IGT', 'normal_glycemia'), ('untreated_T2D', 'normal_glycemia'))
MIN_EFFECTIVE_PER_GROUP = 5

def rank_biserial(group_values: np.ndarray, normal_values: np.ndarray) -> float:
    """Return P(group > normal) - P(group < normal), retaining tie pairs in the denominator."""
    group_values = np.asarray(group_values, dtype=float)
    normal_values = np.asarray(normal_values, dtype=float)
    if group_values.ndim != 1 or normal_values.ndim != 1:
        raise ValueError('rank-biserial inputs must be one-dimensional')
    if not len(group_values) or not len(normal_values):
        raise ValueError('rank-biserial inputs must both be non-empty')
    if not np.isfinite(group_values).all() or not np.isfinite(normal_values).all():
        raise ValueError('rank-biserial inputs must be finite')
    combined = np.concatenate((group_values, normal_values))
    ranks = rankdata(combined, method='average')
    n_group = len(group_values)
    u_group = float(ranks[:n_group].sum() - n_group * (n_group + 1) / 2)
    result = 2.0 * u_group / (n_group * len(normal_values)) - 1.0
    if not np.isfinite(result) or result < -1.0 - 1e-12 or result > 1.0 + 1e-12:
        raise AssertionError(f'rank-biserial result is outside [-1, 1]: {result}')
    return float(min(1.0, max(-1.0, result)))

def validate_rank_biserial_examples() -> None:
    assert rank_biserial(np.array([2.0, 3.0]), np.array([0.0, 1.0])) == 1.0
    assert rank_biserial(np.array([0.0, 1.0]), np.array([2.0, 3.0])) == -1.0
    assert rank_biserial(np.array([1.0, 1.0]), np.array([1.0, 1.0])) == 0.0
    tied = rank_biserial(np.array([0.0, 1.0]), np.array([1.0, 2.0]))
    assert np.isclose(tied, -0.75)
    assert np.isclose(rank_biserial(np.array([1.0, 2.0]), np.array([0.0, 1.0])), -tied)

def _read_tsv(path: Path) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(f'Required input does not exist: {path}')
    return pd.read_csv(path, sep='\t', dtype=str, keep_default_na=False)

def _numeric(series: pd.Series) -> pd.Series:
    cleaned = series.astype(str).str.strip().replace({'': np.nan, 'NA': np.nan, 'NaN': np.nan})
    return pd.to_numeric(cleaned, errors='coerce')

def _finite_integer(value: object, label: str) -> int:
    parsed = pd.to_numeric(pd.Series([value]), errors='coerce').iloc[0]
    if pd.isna(parsed) or not np.isfinite(float(parsed)) or (not float(parsed).is_integer()):
        raise ValueError(f'{label} must be a finite integer; found {value!r}')
    return int(parsed)

def _required_columns(frame: pd.DataFrame, required: set[str], label: str) -> None:
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(f'{label} is missing required columns: {missing}')

def _audit_names(sample_scores: pd.DataFrame) -> tuple[pd.DataFrame, list[dict[str, object]]]:
    _required_columns(sample_scores, {'genus_key', 'genus_taxon_id', 'genus_name'}, 'sample genus score table')
    identity = sample_scores[['genus_key', 'genus_taxon_id', 'genus_name']].drop_duplicates()
    if identity['genus_key'].str.strip().eq('').any() or identity['genus_key'].duplicated().any():
        raise ValueError('sample genus score table has empty or conflicting genus identities')
    audit_rows: list[dict[str, object]] = []
    candidates: list[dict[str, object]] = []
    for row in identity.sort_values('genus_key', kind='mergesort').to_dict('records'):
        key = str(row['genus_key'])
        raw_name = str(row['genus_name']).strip()
        decision = qualify_genus_name(key, row['genus_taxon_id'], raw_name)
        literature_name, literature_match = literature_name_for_genus(decision.display_name) if decision.qualified else ('', '')
        audit_rows.append({'genus_key': key, 'genus_taxon_id': row['genus_taxon_id'], 'genus_name_raw': raw_name, 'display_name': decision.display_name if decision.qualified else '', 'taxonomy_level_evidence': decision.taxonomy_evidence, 'name_qualified': bool(decision.qualified), 'qualification_reason': decision.reason, 'selection_status': 'pending_four_comparisons' if decision.qualified else f'excluded:{decision.reason}', 'S': np.nan, 'candidate_rank': '', 'display_rank': '', 'r_IFG': np.nan, 'r_IGT': np.nan, 'r_IFG_IGT': np.nan, 'r_untreated_T2D': np.nan, 'literature_reference_name': literature_name, 'literature_match_type': literature_match})
        if decision.qualified:
            candidates.append({'genus_key': key, 'genus_taxon_id': _finite_integer(row['genus_taxon_id'], f'{key} genus_taxon_id'), 'genus_name': raw_name, 'display_name': decision.display_name, 'taxonomy_level_evidence': decision.taxonomy_evidence, 'literature_reference_name': literature_name, 'literature_match_type': literature_match})
    if len(candidates) < 20:
        raise ValueError(f'Only {len(candidates)} named genus identities are qualified; 20 are required')
    return (pd.DataFrame(audit_rows), candidates)

def _weighted_abs_r(values: dict[str, float]) -> float:
    score = 0.5 * abs(values['untreated_T2D']) + (abs(values['IFG']) + abs(values['IGT']) + abs(values['IFG+IGT'])) / 6.0
    if not np.isfinite(score) or score < 0 or score > 1 + 1e-12:
        raise AssertionError(f'weighted mean absolute r is invalid: {score}')
    return float(score)

def _rank_and_select(all_directions: pd.DataFrame, audit: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    scores: dict[str, float] = {}
    r_by_key: dict[str, dict[str, float]] = {}
    for key, rows in all_directions.groupby('genus_key', sort=False):
        if len(rows) != len(COMPARISONS) or set(rows['phenotype_class']) != {group for group, _ in COMPARISONS}:
            raise AssertionError(f'{key}: expected exactly four unique phenotype comparisons')
        values = {str(row['phenotype_class']): float(row['rank_biserial']) for row in rows.to_dict('records') if str(row['status']) == 'evaluated'}
        audit_index = audit.index[audit['genus_key'].astype(str).eq(str(key))]
        if len(audit_index) != 1:
            raise AssertionError(f'{key}: expected one name-audit record')
        for phenotype, column in (('IFG', 'r_IFG'), ('IGT', 'r_IGT'), ('IFG+IGT', 'r_IFG_IGT'), ('untreated_T2D', 'r_untreated_T2D')):
            if phenotype in values:
                audit.at[audit_index[0], column] = values[phenotype]
        if len(values) != len(COMPARISONS) or not rows['status'].eq('evaluated').all():
            continue
        if not all((np.isfinite(value) and -1 <= value <= 1 for value in values.values())):
            raise ValueError(f'{key}: evaluated r values must all be finite and within [-1, 1]')
        r_by_key[str(key)] = values
        scores[str(key)] = _weighted_abs_r(values)
    ranked_keys = sorted(scores, key=lambda key: (-scores[key], key))
    if len(ranked_keys) < 20:
        raise ValueError(f'Only {len(ranked_keys)} named genera have four valid comparisons; 20 are required')
    selected_keys = ranked_keys[:20]
    selected_names = all_directions.drop_duplicates('genus_key').set_index('genus_key').loc[selected_keys, 'display_name'].astype(str)
    conflicts = Counter(selected_names)
    display_names = {key: f'{selected_names.loc[key]} [{key}]' if conflicts[selected_names.loc[key]] > 1 else selected_names.loc[key] for key in selected_keys}
    rank_by_key = {key: rank for rank, key in enumerate(ranked_keys, start=1)}
    display_rank_by_key = {key: rank for rank, key in enumerate(selected_keys, start=1)}
    audit = audit.copy()
    for index, row in audit.iterrows():
        key = str(row['genus_key'])
        if key in r_by_key:
            values = r_by_key[key]
            audit.at[index, 'S'] = scores[key]
            audit.at[index, 'candidate_rank'] = str(rank_by_key[key])
            if key in display_rank_by_key:
                audit.at[index, 'display_rank'] = str(display_rank_by_key[key])
                audit.at[index, 'display_name'] = display_names[key]
                audit.at[index, 'selection_status'] = 'selected_top_20_by_weighted_abs_r'
            else:
                audit.at[index, 'selection_status'] = 'eligible_below_top_20'
        elif bool(row['name_qualified']):
            audit.at[index, 'selection_status'] = 'excluded:one_or_more_comparisons_unassessable'
    selected = all_directions.loc[all_directions['genus_key'].isin(selected_keys)].copy()
    selected['S'] = selected['genus_key'].map(scores).astype(float)
    selected['display_rank'] = selected['genus_key'].map(display_rank_by_key).astype(int)
    selected['display_name'] = selected['genus_key'].map(display_names)
    order = {phenotype: index for index, (phenotype, _) in enumerate(COMPARISONS)}
    selected['_phenotype_order'] = selected['phenotype_class'].map(order)
    selected = selected.sort_values(['display_rank', '_phenotype_order'], kind='mergesort').drop(columns='_phenotype_order')
    if len(selected) != 80 or selected.duplicated(['genus_key', 'phenotype_class']).any():
        raise AssertionError('Top-20 S selection did not produce exactly 80 unique comparison rows')
    if not selected['status'].eq('evaluated').all():
        raise AssertionError('Selected genera must have four evaluated comparisons')
    return (audit, selected.reset_index(drop=True))

def _validate_selected_identities(selected: list[dict[str, object]], sample_scores: pd.DataFrame) -> pd.DataFrame:
    selected_keys = {str(row['genus_key']) for row in selected}
    rows = sample_scores.loc[sample_scores['genus_key'].isin(selected_keys)].copy()
    for candidate in selected:
        key = str(candidate['genus_key'])
        current = rows.loc[rows['genus_key'].eq(key)]
        names = {value.strip() for value in current['genus_name'].astype(str)}
        ids = {_finite_integer(value, f'{key} sample genus_taxon_id') for value in current['genus_taxon_id'].astype(str).unique()}
        if names != {str(candidate['genus_name']).strip()}:
            raise ValueError(f"genus identity name mismatch for {key}: candidate={candidate['genus_name']!r}, sample scores={sorted(names)}")
        if ids != {int(candidate['genus_taxon_id'])}:
            raise ValueError(f"genus identity id mismatch for {key}: candidate={candidate['genus_taxon_id']}, sample scores={sorted(ids)}")
    return rows

def _boolean_values(series: pd.Series, label: str) -> pd.Series:
    values = series.astype(str).str.strip().str.casefold()
    mapping = {'true': True, '1': True, 'yes': True, 'false': False, '0': False, 'no': False}
    unknown = sorted(set(values) - set(mapping))
    if unknown:
        raise ValueError(f'{label} contains unsupported boolean values: {unknown[:20]}')
    return values.map(mapping).astype(bool)

def _build_direction_table(selected: list[dict[str, object]], sample_scores: pd.DataFrame, mean_heatmap: pd.DataFrame) -> pd.DataFrame:
    required_scores = {'sample_id', 'subject_id', 'phenotype_class', 'genus_key', 'genus_taxon_id', 'genus_name', 'detected', 'score_status', 'K'}
    required_heatmap = {'genus_key', 'genus_taxon_id', 'genus_name', 'phenotype_class', 'n_group_total', 'n_scored_samples', 'n_partial_truncation_samples', 'n_detected_samples', 'mean_K'}
    _required_columns(sample_scores, required_scores, 'sample genus score table')
    _required_columns(mean_heatmap, required_heatmap, 'formal mean-K heatmap table')
    if sample_scores['sample_id'].str.strip().eq('').any() or sample_scores['subject_id'].str.strip().eq('').any():
        raise ValueError('sample genus score table contains empty sample_id or subject_id')
    duplicate_scores = sample_scores.duplicated(['sample_id', 'genus_key'], keep=False)
    if duplicate_scores.any():
        details = sample_scores.loc[duplicate_scores, ['sample_id', 'genus_key']].drop_duplicates().head(20).to_dict('records')
        raise ValueError(f'duplicate sample_id × genus_key score rows: {details}')
    duplicate_heatmap = mean_heatmap.duplicated(['genus_key', 'phenotype_class'], keep=False)
    if duplicate_heatmap.any():
        details = mean_heatmap.loc[duplicate_heatmap, ['genus_key', 'phenotype_class']].drop_duplicates().head(20).to_dict('records')
        raise ValueError(f'duplicate genus_key × phenotype_class mean-K rows: {details}')
    observed_classes = set(sample_scores['phenotype_class'])
    if observed_classes != set(CLASS_ORDER):
        raise ValueError(f'sample score table phenotype classes differ from contract: {sorted(observed_classes)}')
    sample_scores = sample_scores.copy()
    sample_scores['detected_bool'] = _boolean_values(sample_scores['detected'], 'detected')
    sample_scores['K_numeric'] = _numeric(sample_scores['K'])
    finite_k = np.isfinite(sample_scores['K_numeric'].fillna(np.nan))
    negative_k = finite_k & sample_scores['K_numeric'].lt(0)
    if negative_k.any():
        details = sample_scores.loc[negative_k, ['sample_id', 'genus_key', 'K']].head(20).to_dict('records')
        raise ValueError(f'sample genus K contains negative finite values: {details}')
    absent = sample_scores['score_status'].eq('absent_zero')
    invalid_absent = absent & finite_k & sample_scores['K_numeric'].ne(0)
    if invalid_absent.any():
        details = sample_scores.loc[invalid_absent, ['sample_id', 'genus_key', 'score_status', 'K']].head(20).to_dict('records')
        raise ValueError(f'finite absent_zero rows must carry K=0: {details}')
    sample_scores['effective_K'] = finite_k & (sample_scores['score_status'].eq('complete') | absent & sample_scores['K_numeric'].eq(0))
    selected_rows = _validate_selected_identities(selected, sample_scores)
    mean_rows = mean_heatmap.loc[mean_heatmap['genus_key'].isin([str(row['genus_key']) for row in selected])].copy()
    mean_rows['mean_K_numeric'] = _numeric(mean_rows['mean_K'])
    mean_rows['n_group_total_numeric'] = _numeric(mean_rows['n_group_total'])
    mean_rows['n_scored_numeric'] = _numeric(mean_rows['n_scored_samples'])
    mean_rows['n_partial_numeric'] = _numeric(mean_rows['n_partial_truncation_samples'])
    mean_rows['n_detected_numeric'] = _numeric(mean_rows['n_detected_samples'])
    rows: list[dict[str, object]] = []
    for candidate in selected:
        key = str(candidate['genus_key'])
        genus_scores = selected_rows.loc[selected_rows['genus_key'].eq(key)].copy()
        genus_means = mean_rows.loc[mean_rows['genus_key'].eq(key)].copy()
        observed = list(genus_means['phenotype_class'].astype(str))
        missing = [phenotype for phenotype in CLASS_ORDER if phenotype not in observed]
        unexpected = sorted(set(observed) - set(CLASS_ORDER))
        if len(genus_means) != 5 or missing or unexpected:
            raise ValueError(f'{key} formal mean-K table must have exactly one row per phenotype; observed={observed}; missing={missing}; unexpected={unexpected}')
        if set(genus_scores['phenotype_class']) != set(CLASS_ORDER):
            raise ValueError(f'{key} sample score table does not contain all five phenotype classes')
        mean_names = {value.strip() for value in genus_means['genus_name'].astype(str)}
        mean_ids = {_finite_integer(value, f'{key} formal mean genus_taxon_id') for value in genus_means['genus_taxon_id'].astype(str).unique()}
        if mean_names != {str(candidate['genus_name']).strip()} or mean_ids != {int(candidate['genus_taxon_id'])}:
            raise ValueError(f'{key} formal mean table taxonomy identity mismatch: names={sorted(mean_names)}, ids={sorted(mean_ids)}')
        mean_by_class = genus_means.set_index('phenotype_class')
        for phenotype in CLASS_ORDER:
            score_group = genus_scores.loc[genus_scores['phenotype_class'].eq(phenotype)]
            summary = mean_by_class.loc[phenotype]
            expected_total = _finite_integer(summary['n_group_total_numeric'], f'{key}/{phenotype} n_group_total')
            expected_detected = _finite_integer(summary['n_detected_numeric'], f'{key}/{phenotype} n_detected_samples')
            observed_total = int(score_group['sample_id'].nunique())
            observed_detected = int(score_group['detected_bool'].sum())
            if observed_total != expected_total:
                raise ValueError(f'{key}/{phenotype} sample count mismatch: sample_genus_scores={observed_total}, formal mean table={expected_total}')
            if observed_detected != expected_detected:
                raise ValueError(f'{key}/{phenotype} detected count mismatch: sample_genus_scores={observed_detected}, formal mean table={expected_detected}')
            finite_mean = summary['mean_K_numeric']
            if pd.notna(finite_mean) and (not np.isfinite(float(finite_mean)) or float(finite_mean) < 0):
                raise ValueError(f'{key}/{phenotype} formal mean_K must be finite and non-negative')
        for phenotype, reference in COMPARISONS:
            group_rows = genus_scores.loc[genus_scores['phenotype_class'].eq(phenotype) & genus_scores['effective_K']]
            normal_rows = genus_scores.loc[genus_scores['phenotype_class'].eq(reference) & genus_scores['effective_K']]
            group_values = group_rows['K_numeric'].to_numpy(dtype=float)
            normal_values = normal_rows['K_numeric'].to_numpy(dtype=float)
            n_group = int(group_rows['sample_id'].nunique())
            n_normal = int(normal_rows['sample_id'].nunique())
            if group_rows['subject_id'].astype(str).duplicated().any():
                raise ValueError(f'{key}/{phenotype} has multiple effective samples for one subject')
            if normal_rows['subject_id'].astype(str).duplicated().any():
                raise ValueError(f'{key}/{reference} has multiple effective samples for one subject')
            status = 'evaluated'
            support_reason = ''
            score = np.nan
            if n_group < MIN_EFFECTIVE_PER_GROUP or n_normal < MIN_EFFECTIVE_PER_GROUP:
                status = 'insufficient_group_support'
                deficient = []
                if n_group < MIN_EFFECTIVE_PER_GROUP:
                    deficient.append(f'{phenotype}_below_{MIN_EFFECTIVE_PER_GROUP}')
                if n_normal < MIN_EFFECTIVE_PER_GROUP:
                    deficient.append(f'{reference}_below_{MIN_EFFECTIVE_PER_GROUP}')
                support_reason = ';'.join(deficient)
            else:
                score = rank_biserial(group_values, normal_values)
            group_mean = mean_by_class.loc[phenotype, 'mean_K_numeric']
            normal_mean = mean_by_class.loc[reference, 'mean_K_numeric']
            group_info = mean_by_class.loc[phenotype]
            normal_info = mean_by_class.loc[reference]
            rows.append({'genus_key': key, 'genus_taxon_id': candidate['genus_taxon_id'], 'genus_name': candidate['genus_name'], 'display_name': candidate['display_name'], 'phenotype_class': phenotype, 'reference_class': reference, 'n_group': n_group, 'n_normal': n_normal, 'n_group_total': int(group_info['n_group_total_numeric']), 'n_normal_total': int(normal_info['n_group_total_numeric']), 'n_detected_group': int(group_info['n_detected_numeric']), 'n_detected_normal': int(normal_info['n_detected_numeric']), 'n_formal_scored_group': int(group_info['n_scored_numeric']), 'n_formal_scored_normal': int(normal_info['n_scored_numeric']), 'n_partial_truncation_group': int(group_info['n_partial_numeric']), 'n_partial_truncation_normal': int(normal_info['n_partial_numeric']), 'mean_K_group': group_mean, 'mean_K_normal': normal_mean, 'rank_biserial': score, 'status': status, 'status_detail': support_reason, 'literature_reference_name': candidate['literature_reference_name'], 'literature_match_type': candidate['literature_match_type']})
    result = pd.DataFrame(rows)
    expected_pairs = {(str(row['genus_key']), phenotype) for row in selected for phenotype, _ in COMPARISONS}
    observed_pairs = set(zip(result['genus_key'].astype(str), result['phenotype_class'].astype(str)))
    if len(result) != 4 * len(selected) or observed_pairs != expected_pairs or result.duplicated(['genus_key', 'phenotype_class']).any():
        raise AssertionError('each qualified genus must have four unique comparison rows')
    finite_values = _numeric(result['rank_biserial'])
    finite_values = finite_values[np.isfinite(finite_values)]
    if ((finite_values < -1.0) | (finite_values > 1.0)).any():
        raise AssertionError('rank_biserial output contains values outside [-1, 1]')
    return result.reset_index(drop=True)

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description='Build the auditable signed T2D discovery direction table from existing GutMIM scores.')
    parser.add_argument('--sample-scores', type=Path, default=GUTMIM_ARTIFACTS / 'sample_genus_scores.tsv')
    parser.add_argument('--mean-heatmap', type=Path, default=RESULTS_DISCOVERY / 'genus_phenotype_heatmap.tsv')
    parser.add_argument('--output-dir', type=Path, default=RESULTS_DISCOVERY)
    parser.add_argument('--self-check', action='store_true', help='check synthetic rank-biserial sign examples only')
    return parser.parse_args()

def main() -> None:
    args = parse_args()
    if args.self_check:
        validate_rank_biserial_examples()
        print('rank_biserial_self_check=passed; cases=all_greater,all_less,all_ties,swap_sign,partial_ties')
        return
    scores = _read_tsv(args.sample_scores)
    mean_heatmap = _read_tsv(args.mean_heatmap)
    audit, qualified = _audit_names(scores)
    all_directions = _build_direction_table(qualified, scores, mean_heatmap)
    audit, result = _rank_and_select(all_directions, audit)
    score_source = str(args.sample_scores.resolve())
    audit['sample_genus_scores_source'] = score_source
    result['sample_genus_scores_source'] = score_source
    args.output_dir.mkdir(parents=True, exist_ok=True)
    audit.to_csv(args.output_dir / 'genus_phenotype_direction_audit.tsv', sep='\t', index=False, na_rep='')
    result.to_csv(args.output_dir / 'genus_phenotype_direction.tsv', sep='\t', index=False, na_rep='')
    print(f"t2d_direction_summary\tselected={result['genus_key'].nunique()}\trows={len(result)}\tnamed_qualified={len(qualified)}\tfour_comparison_eligible={audit['S'].notna().sum()}")
    for candidate in result.loc[result['phenotype_class'].eq('untreated_T2D')].to_dict('records'):
        print(f"selected\tdisplay_rank={candidate['display_rank']}\tgenus_key={candidate['genus_key']}\tname={candidate['display_name']}\tS={candidate['S']}")
if __name__ == '__main__':
    main()
