from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np
from tasks.keystoneness._impl.paths import ANALYSIS_ROOT, DATA_ROOT, GUTMIM_ARTIFACTS
from tasks.keystoneness._impl.model import canonical_records, fit_full_cohort_classifier, project_context, read_full_cohort_prepared

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description='Fit one nominal five-class GutMIM T2D classifier on the full cohort.')
    parser.add_argument('--input-dir', default=str(DATA_ROOT / 't2d' / 'prepared_full_cohort'))
    parser.add_argument('--output', default=str(GUTMIM_ARTIFACTS / 't2d_full_cohort_five_class.pt'))
    parser.add_argument('--device', choices=('auto', 'cpu', 'cuda'), default='auto')
    return parser.parse_args()

def main(config_values=None) -> None:
    args = parse_args()
    sample_ids, counts, features, metadata, manifest = read_full_cohort_prepared(Path(args.input_dir))
    class_names = tuple((str(value) for value in manifest['class_order']))
    class_index = {name: index for index, name in enumerate(class_names)}
    if class_names != ('normal_glycemia', 'IFG', 'IGT', 'IFG+IGT', 'untreated_T2D'):
        raise ValueError('prepared T2D class order differs from the five-class contract')
    labels = metadata['phenotype_class'].astype(str).map(class_index)
    if labels.isna().any() or not np.array_equal(labels.to_numpy(dtype=int), metadata['class_index'].to_numpy(dtype=int)):
        raise ValueError('prepared class names and nominal class indices disagree')
    if set(labels.to_numpy(dtype=int)) != set(range(len(class_names))):
        raise ValueError('all five nominal classes must be represented for full-cohort fitting')
    from common.io import config as paper_config
    config=config_values if config_values is not None else paper_config('keystoneness')
    context = project_context()
    records, _, _ = canonical_records(sample_ids, counts, features, context, source_id='t2d_keystoneness')
    artifact = fit_full_cohort_classifier(context, records, labels.to_numpy(dtype=int), sample_ids, class_names=class_names, seed=int(config['seed']), config=config, output_path=Path(args.output), device_name=args.device)
    print(f"full_cohort_classifier\tsamples={len(sample_ids)}\tclasses={len(class_names)}\tq_update={artifact['lora_update_norms']['q']:.6g}\tk_update={artifact['lora_update_norms']['k']:.6g}")
if __name__ == '__main__':
    main()
