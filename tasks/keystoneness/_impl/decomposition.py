from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from tasks.keystoneness._impl.paths import RESULTS_BRANCHES, RESULTS_DISCOVERY
GROUP = 'untreated_T2D'
REFERENCE = 'normal_glycemia'
COMPARISONS = ('IFG', 'IGT', 'IFG+IGT', GROUP)
BRANCHES = ('taxonomy', 'abundance', 'cooccurrence')
DRAW_ORDER = ('cooccurrence', 'abundance', 'taxonomy')

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description='Allocate the weighted mean absolute association across the three existing K branch shares.')
    parser.add_argument('--direction', type=Path, default=RESULTS_DISCOVERY / 'genus_phenotype_direction.tsv')
    parser.add_argument('--mean-heatmap', type=Path, default=RESULTS_DISCOVERY / 'genus_phenotype_heatmap.tsv')
    parser.add_argument('--output', type=Path, default=RESULTS_BRANCHES / 'genus_direction_aligned_decomposition.tsv')
    return parser.parse_args()

def read_table(path: Path, columns: set[str], label: str) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(f'{label} is missing: {path}')
    table = pd.read_csv(path, sep='\t', dtype=str, keep_default_na=False)
    missing = columns - set(table.columns)
    if missing:
        raise ValueError(f'{label} lacks columns {sorted(missing)}')
    return table

def finite(row: pd.Series, column: str, key: str) -> float:
    raw = row[column]
    try:
        value = float(raw)
    except (TypeError, ValueError) as exc:
        raise ValueError(f'{key}: {column} must be finite; found {raw!r}') from exc
    if not np.isfinite(value):
        raise ValueError(f'{key}: {column} must be finite; found {raw!r}')
    return value

def integer(row: pd.Series, column: str, key: str) -> int:
    value = finite(row, column, key)
    if not value.is_integer() or value < 0:
        raise ValueError(f'{key}: {column} must be a nonnegative integer; found {row[column]!r}')
    return int(value)

def close(left: float, right: float) -> bool:
    return bool(np.isclose(left, right, rtol=1e-06, atol=1e-10))

def score_close(left: float, right: float) -> bool:
    return bool(np.isclose(left, right, rtol=1e-12, atol=1e-14))

def build(direction: pd.DataFrame, heatmap: pd.DataFrame) -> pd.DataFrame:
    if len(direction) != 80 or direction.duplicated(['genus_key', 'phenotype_class']).any():
        raise ValueError('direction table must contain 20 genera with four unique comparisons each')
    for key, rows in direction.groupby('genus_key', sort=False):
        if len(rows) != 4 or set(rows['phenotype_class']) != set(COMPARISONS):
            raise ValueError(f'{key}: missing or unexpected phenotype comparisons')
        if not rows['reference_class'].eq(REFERENCE).all() or not rows['status'].eq('evaluated').all():
            raise ValueError(f'{key}: all four comparisons must be evaluated against normal glycemia')
        values = {str(row['phenotype_class']): finite(row, 'rank_biserial', key) for _, row in rows.iterrows()}
        if any((not -1 <= value <= 1 for value in values.values())):
            raise ValueError(f'{key}: rank-biserial r is outside [-1, 1]')
        expected_s = 0.5 * abs(values[GROUP]) + sum((abs(values[group]) for group in COMPARISONS[:3])) / 6.0
        stored_s = [finite(row, 'S', key) for _, row in rows.iterrows()]
        if expected_s < 0 or any((not score_close(value, expected_s) for value in stored_s)):
            raise ValueError(f'{key}: stored S differs from its four unrounded r values')
    chosen = direction.loc[direction['phenotype_class'].eq(GROUP) & direction['reference_class'].eq(REFERENCE)].copy()
    if len(chosen) != 20 or chosen['genus_key'].duplicated().any():
        raise ValueError('direction table must have exactly 20 unique untreated-T2D versus normal candidate rows')
    chosen['display_rank_number'] = [integer(row, 'display_rank', str(row['genus_key'])) for _, row in chosen.iterrows()]
    if sorted(chosen['display_rank_number'].tolist()) != list(range(1, 21)):
        raise ValueError('direction display_rank must be exactly 1 through 20')
    chosen['target_number'] = [finite(row, 'S', str(row['genus_key'])) for _, row in chosen.iterrows()]
    if chosen['target_number'].lt(0).any():
        raise ValueError('S must be nonnegative')
    chosen = chosen.sort_values('display_rank_number', kind='mergesort').reset_index(drop=True)
    expected_order = chosen.sort_values(['target_number', 'genus_key'], ascending=[False, True], kind='mergesort')['genus_key'].tolist()
    if chosen['genus_key'].tolist() != expected_order:
        raise ValueError('discovery display ranks do not follow descending unrounded S and stable genus_key ties')
    chosen['plot_rank'] = np.arange(1, 21)
    selected_keys = set(chosen['genus_key'])
    relevant = heatmap.loc[heatmap['genus_key'].isin(selected_keys) & heatmap['phenotype_class'].isin((GROUP, REFERENCE))].copy()
    duplicate = relevant.duplicated(['genus_key', 'phenotype_class'], keep=False)
    if duplicate.any():
        pairs = relevant.loc[duplicate, ['genus_key', 'phenotype_class']].drop_duplicates().to_dict('records')
        raise ValueError(f'duplicate mean-K branch rows: {pairs[:20]}')
    relevant = relevant.set_index(['genus_key', 'phenotype_class'])
    rows: list[dict[str, object]] = []
    for _, candidate in chosen.iterrows():
        key = str(candidate['genus_key'])
        group_key, reference_key = ((key, GROUP), (key, REFERENCE))
        if group_key not in relevant.index or reference_key not in relevant.index:
            raise ValueError(f'{key}: missing {GROUP} or {REFERENCE} mean-K branch row')
        group = relevant.loc[group_key]
        reference = relevant.loc[reference_key]
        if str(group['genus_name']) != str(candidate['genus_name']) or str(reference['genus_name']) != str(candidate['genus_name']):
            raise ValueError(f'{key}: genus_name differs between direction and mean-K tables')
        if integer(group, 'genus_taxon_id', key) != integer(candidate, 'genus_taxon_id', key):
            raise ValueError(f'{key}: genus_taxon_id differs in {GROUP}')
        if integer(reference, 'genus_taxon_id', key) != integer(candidate, 'genus_taxon_id', key):
            raise ValueError(f'{key}: genus_taxon_id differs in {REFERENCE}')
        for table, label, suffix in ((group, GROUP, 'group'), (reference, REFERENCE, 'normal')):
            for actual, expected in (('n_group_total', f'n_{suffix}_total'), ('n_scored_samples', f'n_formal_scored_{suffix}'), ('n_detected_samples', f'n_detected_{suffix}')):
                if integer(table, actual, f'{key}/{label}') != integer(candidate, expected, key):
                    raise ValueError(f'{key}/{label}: {actual} differs from direction {expected}')
            mean_k = finite(table, 'mean_K', f'{key}/{label}')
            if mean_k < 0 or not close(mean_k, finite(candidate, f'mean_K_{suffix}', key)):
                raise ValueError(f'{key}/{label}: mean_K differs from direction mean_K_{suffix}')
            components = [finite(table, f'mean_C_{branch}', f'{key}/{label}') for branch in BRANCHES]
            if any((value < 0 for value in components)) or not close(sum(components), mean_k):
                raise ValueError(f'{key}/{label}: three mean_C values do not sum to mean_K')
        n_group = integer(candidate, 'n_group', key)
        n_normal = integer(candidate, 'n_normal', key)
        if n_group > integer(candidate, 'n_formal_scored_group', key) or n_normal > integer(candidate, 'n_formal_scored_normal', key):
            raise ValueError(f'{key}: effective support exceeds formal scored support')
        masses = {branch: (finite(group, f'mean_C_{branch}', key) + finite(reference, f'mean_C_{branch}', key)) / 2 for branch in BRANCHES}
        total_mass = sum(masses.values())
        target = float(candidate['target_number'])
        if total_mass == 0.0:
            if target != 0.0:
                raise ValueError(f'{key}: total_mass={total_mass} conflicts with target_score={target}')
            status = 'zero_mass_zero_score'
            shares = {branch: np.nan for branch in BRANCHES}
            segments = {branch: 0.0 for branch in BRANCHES}
        else:
            status = 'evaluated'
            shares = {branch: masses[branch] / total_mass for branch in BRANCHES}
            segments = {branch: target * shares[branch] for branch in BRANCHES}
            if not close(sum(shares.values()), 1.0):
                raise AssertionError(f'{key}: branch shares do not sum to one')
            if not score_close(sum(segments.values()), target):
                raise AssertionError(f'{key}: branch segments do not sum to S')
        starts: dict[str, float] = {}
        ends: dict[str, float] = {}
        cursor = 0.0
        for branch in DRAW_ORDER:
            starts[branch] = cursor
            cursor += segments[branch]
            ends[branch] = cursor
        if not score_close(cursor, target):
            raise AssertionError(f'{key}: stacked bar endpoint differs from S')
        for branch in BRANCHES:
            rows.append({'genus_key': key, 'genus_name': str(candidate['genus_name']), 'display_name': str(candidate['display_name']), 'discovery_rank': int(candidate['display_rank_number']), 'plot_rank': int(candidate['plot_rank']), 'phenotype_class': GROUP, 'reference_class': REFERENCE, 'S': target, 'target_score': target, 'n_group': n_group, 'n_normal': n_normal, 'branch': branch, 'mean_C_group': finite(group, f'mean_C_{branch}', key), 'mean_C_reference': finite(reference, f'mean_C_{branch}', key), 'branch_mass': masses[branch], 'branch_share': shares[branch], 'segment_value': segments[branch], 'segment_start': starts[branch], 'segment_end': ends[branch], 'status': status})
    result = pd.DataFrame(rows)
    if len(result) != 60 or result.duplicated(['genus_key', 'branch']).any():
        raise AssertionError('S decomposition must contain 20 genera and 60 unique branch rows')
    return result.sort_values(['plot_rank', 'branch'], kind='mergesort').reset_index(drop=True)

def main() -> None:
    args = parse_args()
    direction = read_table(args.direction, {'genus_key', 'genus_taxon_id', 'genus_name', 'display_name', 'display_rank', 'S', 'phenotype_class', 'reference_class', 'rank_biserial', 'status', 'mean_K_group', 'mean_K_normal', 'n_group', 'n_normal', 'n_group_total', 'n_normal_total', 'n_formal_scored_group', 'n_formal_scored_normal', 'n_detected_group', 'n_detected_normal'}, 'direction table')
    heatmap = read_table(args.mean_heatmap, {'genus_key', 'genus_taxon_id', 'genus_name', 'phenotype_class', 'mean_K', 'n_group_total', 'n_scored_samples', 'n_detected_samples', *(f'mean_C_{branch}' for branch in BRANCHES)}, 'mean-K heatmap')
    result = build(direction, heatmap)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(args.output, sep='\t', index=False, na_rep='')
    print(f"direction_aligned_decomposition\tgenera={result['genus_key'].nunique()}\trows={len(result)}")
if __name__ == '__main__':
    main()
