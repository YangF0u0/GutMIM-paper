from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from tasks.keystoneness._impl.model import write_full_cohort_prepared
from common.io import source_root
ROOT=source_root()
TASK_DIR = Path(__file__).resolve().parent
DATA_DIR = ROOT / 'data/evaluation/T2D_progression/PRJNA541332'
CLASS_ORDER = ('normal_glycemia', 'IFG', 'IGT', 'IFG+IGT', 'untreated_T2D')
RAW_CLASS_MAP = {'healthy': 'normal_glycemia', 'normal': 'normal_glycemia', 'normal glycemia': 'normal_glycemia', 'normal glycaemia': 'normal_glycemia', 'normoglycemia': 'normal_glycemia', 'ng': 'normal_glycemia', 'ifg': 'IFG', 'igt': 'IGT', 'ifg+igt': 'IFG+IGT', 'ifg+itg': 'IFG+IGT', 't2d': 'untreated_T2D', 'untreated t2d': 'untreated_T2D', 't2d untreated': 'untreated_T2D', 't2d (untreated)': 'untreated_T2D', 't2d treated': None, 'treated t2d': None, 't2d (treated)': None}

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description='Prepare the full-cohort nominal five-class PRJNA541332 dataset.')
    parser.add_argument('--abundance', type=Path, default=DATA_DIR / 'asv_table.csv')
    parser.add_argument('--labels', type=Path, default=DATA_DIR / 'label.csv')
    parser.add_argument('--clinical', type=Path, default=DATA_DIR / 'PRJNA541332_metadata.csv')
    parser.add_argument('--biosample', type=Path, default=DATA_DIR / 'biosample_metadata.csv')
    parser.add_argument('--sample-column', default='Sample')
    parser.add_argument('--patient-column', default='Group ID')
    parser.add_argument('--output-dir', type=Path, default=TASK_DIR / 'prepared_full_cohort')
    return parser.parse_args()

def read_glucose_table(paths: list[Path]) -> pd.DataFrame:
    candidates = []
    for path in paths:
        if not path.is_file():
            continue
        frame = pd.read_csv(path)
        if 'sample_accession' not in frame.columns:
            continue
        frame['sample_accession'] = frame['sample_accession'].astype(str)
        if frame['sample_accession'].duplicated().any():
            raise ValueError(f'{path} has duplicate sample_accession values')
        if 'auc_glucose' in frame.columns:
            candidates.append((path, frame[['sample_accession', 'auc_glucose']].copy()))
    if not candidates:
        raise ValueError('auc_glucose was not found in clinical metadata keyed by sample_accession')
    selected_path, selected = candidates[0]
    selected['auc_glucose'] = pd.to_numeric(selected['auc_glucose'], errors='coerce')
    for other_path, other in candidates[1:]:
        other['auc_glucose'] = pd.to_numeric(other['auc_glucose'], errors='coerce')
        check = selected.merge(other, on='sample_accession', how='outer', suffixes=('_a', '_b'), validate='one_to_one')
        equal = check['auc_glucose_a'].eq(check['auc_glucose_b']) | check['auc_glucose_a'].isna() & check['auc_glucose_b'].isna()
        if not bool(equal.all()):
            raise ValueError(f'conflicting auc_glucose values in {selected_path} and {other_path}')
    return selected

def main() -> None:
    args = parse_args()
    for path in (args.abundance, args.labels):
        if not path.is_file():
            raise FileNotFoundError(path)
    abundance = pd.read_csv(args.abundance, dtype={args.sample_column: str})
    if args.sample_column not in abundance.columns:
        raise ValueError(f'abundance table lacks {args.sample_column}')
    feature_names = [str(name) for name in abundance.columns if name != args.sample_column]
    if not feature_names:
        raise ValueError('abundance table has no taxon features')
    values = abundance[feature_names].apply(pd.to_numeric, errors='raise').to_numpy(dtype=np.float64)
    raw_abundance_ids = abundance[args.sample_column]
    if raw_abundance_ids.isna().any() or raw_abundance_ids.astype(str).str.strip().eq('').any():
        raise ValueError('T2D abundance sample IDs must be present and non-empty')
    abundance_ids = raw_abundance_ids.astype(str)
    if abundance_ids.duplicated().any():
        raise ValueError('T2D abundance sample IDs must be unique')
    labels = pd.read_csv(args.labels, dtype={args.sample_column: str, args.patient_column: str})
    required = {args.sample_column, 'Group', args.patient_column}
    if not required.issubset(labels.columns):
        raise ValueError(f'label table lacks {sorted(required.difference(labels.columns))}')
    for column in (args.sample_column, args.patient_column):
        values_for_id = labels[column]
        if values_for_id.isna().any() or values_for_id.astype(str).str.strip().eq('').any():
            raise ValueError(f'T2D label IDs in {column} must be present and non-empty')
    labels['sample_id'] = labels[args.sample_column].astype(str)
    labels['subject_id'] = labels[args.patient_column].astype(str)
    if labels['sample_id'].duplicated().any():
        raise ValueError('T2D label table has duplicate sample IDs')
    raw = labels['Group'].astype(str).str.strip()
    normalized = raw.str.casefold().str.replace('[_-]+', ' ', regex=True).str.replace('\\s+', ' ', regex=True)
    unknown = sorted(set(normalized).difference(RAW_CLASS_MAP))
    if unknown:
        raise ValueError(f'unmapped raw T2D label categories: {unknown}')
    labels['raw_label_group'] = raw
    labels['phenotype_class'] = normalized.map(RAW_CLASS_MAP)
    treated_count = int(labels['phenotype_class'].isna().sum())
    labels = labels.loc[labels['phenotype_class'].notna()].copy()
    labels['class_index'] = labels['phenotype_class'].map({name: index for index, name in enumerate(CLASS_ORDER)}).astype(int)
    if labels['subject_id'].duplicated().any():
        raise ValueError('full-cohort T2D preparation requires one sample per unique subject')
    missing = sorted(set(labels['sample_id']).difference(abundance_ids))
    if missing:
        raise ValueError(f'labels refer to missing abundance samples: {missing[:10]}')
    glucose = read_glucose_table([args.clinical, args.biosample])
    labels = labels.merge(glucose, left_on='sample_id', right_on='sample_accession', how='left', validate='one_to_one')
    sample_ids = labels['sample_id'].astype(str).tolist()
    source_position = abundance_ids.reset_index().set_index(args.sample_column)['index']
    values = values[source_position.loc[sample_ids].to_numpy(dtype=int)]
    if set(labels['phenotype_class']) != set(CLASS_ORDER):
        observed = sorted(set(labels['phenotype_class']))
        raise ValueError(f'the five-class cohort is incomplete; observed {observed}')
    if len(labels) < len(CLASS_ORDER):
        raise ValueError('fewer samples than nominal phenotype classes')
    labels['task'] = 't2d_keystoneness_five_class'
    labels['dataset'] = 'PRJNA541332'
    metadata_columns = ['sample_id', 'subject_id', 'raw_label_group', 'phenotype_class', 'class_index', 'auc_glucose', 'task', 'dataset']
    metadata = labels[metadata_columns].copy()
    class_counts = metadata['phenotype_class'].value_counts().reindex(CLASS_ORDER, fill_value=0)
    expected_counts = {'normal_glycemia': 214, 'IFG': 52, 'IGT': 42, 'IFG+IGT': 57, 'untreated_T2D': 48}
    actual_counts = {str(key): int(value) for key, value in class_counts.items()}
    count_differences = {key: actual_counts.get(key, 0) - value for key, value in expected_counts.items() if actual_counts.get(key, 0) != value}
    n_subjects = int(metadata['subject_id'].nunique())
    n_auc_valid = int(metadata['auc_glucose'].notna().sum())
    manifest = {'task': 't2d_keystoneness_five_class', 'dataset': 'PRJNA541332', 'training_scope': 'full_cohort', 'class_order': list(CLASS_ORDER), 'raw_label_map': RAW_CLASS_MAP, 'treated_group': 'excluded from default cohort', 'treated_samples_excluded': treated_count, 'clinical_join': 'sample_accession equals sample_id; one-to-one', 'clinical_endpoint': 'auc_glucose; missingness does not remove a sample', 'label_source': str(args.labels), 'abundance_source': str(args.abundance), 'clinical_sources': [str(args.clinical), str(args.biosample)], 'subject_column': args.patient_column, 'n_samples': int(len(sample_ids)), 'n_features': int(len(feature_names)), 'class_counts': {str(key): int(value) for key, value in class_counts.items()}, 'n_unique_subjects': n_subjects, 'n_auc_glucose_missing': int(metadata['auc_glucose'].isna().sum()), 'snapshot_expectation': {'n_subjects': 413, 'class_counts': expected_counts, 'n_auc_glucose_valid': 409}, 'snapshot_difference': {'n_subjects': n_subjects - 413, 'class_counts': count_differences, 'n_auc_glucose_valid': n_auc_valid - 409}, 'cross_validation_folds': 0}
    write_full_cohort_prepared(args.output_dir, sample_ids, feature_names, values, metadata, manifest)
    print(f"full_cohort_input\tsubjects={n_subjects}\tclass_counts={actual_counts}\tauc_glucose_valid={n_auc_valid}\tsnapshot_difference={manifest['snapshot_difference']}")
if __name__ == '__main__':
    main()
