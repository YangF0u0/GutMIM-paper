from __future__ import annotations
import argparse
import numpy as np
import pandas as pd
from tasks.keystoneness._impl.paths import DATA_ROOT, GUTMIM_ARTIFACTS, RESULTS_DISCOVERY
SOURCES = ('cooccurrence', 'taxonomy', 'abundance')
CLASS_ORDER = ('normal_glycemia', 'IFG', 'IGT', 'IFG+IGT', 'untreated_T2D')
TABLE_ROOT = GUTMIM_ARTIFACTS

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description='Build formal full-cohort T2D phenotype means from taxon or genus scores.')
    parser.add_argument('--scores', default=str(TABLE_ROOT / 'sample_taxon_scores.tsv'))
    parser.add_argument('--genus-scores', default=str(TABLE_ROOT / 'sample_genus_scores.tsv'))
    parser.add_argument('--from-genus-scores', action='store_true', help='refresh genus-level summaries from the existing sample_genus_scores.tsv')
    parser.add_argument('--prepared-dir', default=str(DATA_ROOT / 't2d' / 'prepared_full_cohort'))
    parser.add_argument('--output-dir', default=str(RESULTS_DISCOVERY))
    parser.add_argument('--artifact-dir', default=str(GUTMIM_ARTIFACTS))
    return parser.parse_args()

def sample_genus_table(taxa: pd.DataFrame, metadata: pd.DataFrame) -> pd.DataFrame:
    mapped = taxa.loc[taxa['genus_key'].fillna('').astype(str).ne('')].copy()
    if mapped.empty:
        raise ValueError('no taxa have a confirmed genus identity')
    mapped['genus_key'] = mapped['genus_key'].astype(str)
    genus_identity = mapped[['genus_key', 'genus_taxon_id', 'canonical_taxon_name']].drop_duplicates('genus_key').copy()
    genus_identity['genus_name'] = genus_identity['canonical_taxon_name'].astype(str).str.split('; ').str[-1]
    genus_identity = genus_identity.set_index('genus_key')
    metadata = metadata.copy()
    metadata['sample_id'] = metadata['sample_id'].astype(str)
    sample_ids = metadata['sample_id'].tolist()
    genera = sorted(genus_identity.index.astype(str))
    sample_meta = metadata.set_index('sample_id')
    grouped = {(str(sample), str(genus)): group for (sample, genus), group in mapped.groupby(['sample_id', 'genus_key'], sort=False)}
    rows = []
    for sample_id in sample_ids:
        meta = sample_meta.loc[sample_id]
        for genus_key in genera:
            group = grouped.get((sample_id, genus_key))
            identity = genus_identity.loc[genus_key]
            if group is None:
                rows.append({'sample_id': sample_id, 'subject_id': str(meta['subject_id']), 'phenotype_class': str(meta['phenotype_class']), 'class_index': int(meta['class_index']), 'auc_glucose': meta['auc_glucose'], 'genus_key': genus_key, 'genus_taxon_id': int(identity['genus_taxon_id']), 'genus_name': str(identity['genus_name']), 'abundance': 0.0, 'detected': False, 'member_count_raw': 0, 'member_count_scored': 0, 'score_coverage': np.nan, 'score_status': 'absent_zero', 'is_partial_truncation': False, 'K': 0.0, 'K_partial': 0.0, **{f'C_{source}': 0.0 for source in SOURCES}})
                continue
            score_values = pd.to_numeric(group['K'], errors='coerce')
            n_raw = int(len(group))
            n_scored = int(score_values.notna().sum())
            complete = n_raw > 0 and n_scored == n_raw
            partial_k = float(score_values.sum(min_count=1)) if n_scored else np.nan
            row = {'sample_id': sample_id, 'subject_id': str(meta['subject_id']), 'phenotype_class': str(meta['phenotype_class']), 'class_index': int(meta['class_index']), 'auc_glucose': meta['auc_glucose'], 'genus_key': genus_key, 'genus_taxon_id': int(identity['genus_taxon_id']), 'genus_name': str(identity['genus_name']), 'abundance': float(pd.to_numeric(group['abundance'], errors='coerce').sum()), 'detected': True, 'member_count_raw': n_raw, 'member_count_scored': n_scored, 'score_coverage': n_scored / n_raw if n_raw else 1.0, 'score_status': 'complete' if complete else 'partial_truncation' if n_scored else 'present_unscored', 'is_partial_truncation': bool(n_scored and (not complete)), 'K': float(score_values.sum()) if n_scored else np.nan, 'K_partial': partial_k}
            for source in SOURCES:
                values = pd.to_numeric(group[f'C_{source}'], errors='coerce')
                row[f'C_{source}'] = float(values.sum()) if n_scored and values.notna().all() else np.nan
            rows.append(row)
    return pd.DataFrame(rows)

def summarize_heatmap(sample_genus: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (phenotype, genus), group in sample_genus.groupby(['phenotype_class', 'genus_key'], sort=True):
        scored = group.loc[group['K'].notna()]
        row = {'phenotype_class': phenotype, 'genus_key': genus, 'genus_taxon_id': int(group['genus_taxon_id'].iloc[0]), 'genus_name': str(group['genus_name'].iloc[0]), 'n_samples': int(group['sample_id'].nunique()), 'n_group_total': int(group['sample_id'].nunique()), 'n_scored_samples': int(scored['sample_id'].nunique()), 'n_partial_truncation_samples': int(group['is_partial_truncation'].sum()), 'n_detected_samples': int(group['detected'].sum()), 'detection_rate': float(group['detected'].mean()), 'mean_abundance_all_samples': float(group['abundance'].mean()), 'mean_K': float(scored['K'].mean()) if len(scored) else np.nan}
        for source in SOURCES:
            row[f'mean_C_{source}'] = float(scored[f'C_{source}'].mean()) if len(scored) else np.nan
        rows.append(row)
    frame = pd.DataFrame(rows)
    frame['rank_within_phenotype'] = np.nan
    for phenotype, group in frame.groupby('phenotype_class', sort=True):
        eligible = group.loc[group['mean_K'].notna()].sort_values(['mean_K', 'genus_key'], ascending=[False, True], kind='mergesort')
        frame.loc[eligible.index, 'rank_within_phenotype'] = np.arange(1, len(eligible) + 1)
    return frame.sort_values(['phenotype_class', 'rank_within_phenotype', 'genus_key'], ascending=[True, True, True], na_position='last', kind='mergesort').reset_index(drop=True)

def summarize_unmapped_mass(taxa: pd.DataFrame) -> pd.DataFrame:
    unmapped = taxa.loc[taxa['genus_key'].fillna('').astype(str).eq('')].copy()
    rows = []
    for (phenotype, key), group in unmapped.groupby(['phenotype_class', 'canonical_taxon_key'], sort=True):
        scored = group.loc[group['K'].notna()]
        rows.append({'phenotype_class': phenotype, 'canonical_taxon_key': str(key), 'canonical_taxon_name': str(group['canonical_taxon_name'].iloc[0]), 'taxon_identity_status': str(group['taxon_identity_status'].iloc[0]), 'n_detected_subjects': int(group['sample_id'].nunique()), 'n_scored_subjects': int(scored['sample_id'].nunique()), 'n_unscored_subjects': int(group['sample_id'].nunique() - scored['sample_id'].nunique()), 'total_raw_abundance': float(pd.to_numeric(group['abundance'], errors='coerce').sum()), 'scored_K_mass': float(pd.to_numeric(scored['K'], errors='coerce').sum()), 'scored_C_cooccurrence_mass': float(pd.to_numeric(scored['C_cooccurrence'], errors='coerce').sum()), 'scored_C_taxonomy_mass': float(pd.to_numeric(scored['C_taxonomy'], errors='coerce').sum()), 'scored_C_abundance_mass': float(pd.to_numeric(scored['C_abundance'], errors='coerce').sum())})
    return pd.DataFrame(rows)

def main() -> None:
    args = parse_args()
    output_dir = __import__('pathlib').Path(args.output_dir)
    artifact_dir = __import__('pathlib').Path(args.artifact_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    artifact_dir.mkdir(parents=True, exist_ok=True)
    if args.from_genus_scores:
        sample_genus = pd.read_csv(args.genus_scores, sep='\t', dtype={'sample_id': str, 'subject_id': str, 'phenotype_class': str, 'genus_key': str, 'genus_name': str})
        genus_required = {'sample_id', 'subject_id', 'phenotype_class', 'genus_key', 'genus_taxon_id', 'genus_name', 'abundance', 'detected', 'is_partial_truncation', 'K', 'auc_glucose', 'C_cooccurrence', 'C_taxonomy', 'C_abundance', 'score_status'}
        missing = genus_required.difference(sample_genus.columns)
        if missing:
            raise ValueError(f'sample genus score table lacks {sorted(missing)}')
        identity_columns = ['sample_id', 'genus_key', 'phenotype_class']
        identity = sample_genus[identity_columns]
        if identity.isna().any().any() or identity.astype(str).apply(lambda column: column.str.strip().eq('')).any().any():
            raise ValueError('sample genus score table has an empty sample, genus, or phenotype key')
        if sample_genus.duplicated(['sample_id', 'genus_key']).any():
            raise ValueError('sample_genus_scores has duplicate sample/genus rows')
        sample_count = int(sample_genus['sample_id'].nunique())
        taxa = None
    else:
        taxa = pd.read_csv(args.scores, sep='\t')
        metadata = pd.read_csv(__import__('pathlib').Path(args.prepared_dir) / 'metadata.tsv', sep='\t', dtype={'sample_id': str})
        required = {'sample_id', 'canonical_taxon_key', 'genus_key', 'abundance', 'K', 'C_cooccurrence', 'C_taxonomy', 'C_abundance', 'presence_status'}
        missing = required.difference(taxa.columns)
        if missing:
            raise ValueError(f'sample taxon score table lacks {sorted(missing)}')
        if taxa.duplicated(['sample_id', 'canonical_taxon_key']).any():
            raise ValueError('sample_taxon_scores has duplicate sample/canonical-taxon rows')
        sample_genus = sample_genus_table(taxa, metadata)
        sample_genus.to_csv(artifact_dir / 'sample_genus_scores.tsv', sep='\t', index=False)
        sample_count = int(metadata['sample_id'].nunique())
    heatmap = summarize_heatmap(sample_genus)
    heatmap.to_csv(output_dir / 'genus_phenotype_heatmap.tsv', sep='\t', index=False)
    if taxa is not None:
        unmapped = summarize_unmapped_mass(taxa)
        unmapped.to_csv(artifact_dir / 'unmapped_or_unresolved_taxon_mass.tsv', sep='\t', index=False)
    print(f"t2d_summary\tsamples={sample_count}\tgenera={sample_genus['genus_key'].nunique()}\theatmap={len(heatmap)}")
if __name__ == '__main__':
    main()
