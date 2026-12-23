from __future__ import annotations
import argparse
import json
import re
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from tasks.keystoneness._impl.metrics import SOURCES, components_from_named_gates
from tasks.keystoneness._impl.paths import DATA_ROOT, GUTMIM_ARTIFACTS
from tasks.keystoneness._impl.attention import PerformerAttentionCollector, member_importance
from tasks.keystoneness._impl.model import canonical_records, predict_loaded, project_context, read_full_cohort_prepared, restore_predictor
from common.model import collate_task_records
CLASS_ORDER = ('normal_glycemia', 'IFG', 'IGT', 'IFG+IGT', 'untreated_T2D')
CHECKPOINT = GUTMIM_ARTIFACTS / 't2d_full_cohort_five_class.pt'

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description='Extract fitted GutMIM attention and gate components for full-cohort T2D.')
    parser.add_argument('--input-dir', type=Path, default=DATA_ROOT / 't2d' / 'prepared_full_cohort')
    parser.add_argument('--checkpoint', type=Path, default=CHECKPOINT)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--device', choices=('auto', 'cpu', 'cuda'), default='auto')
    parser.add_argument('--batch-size', type=int, default=8)
    return parser.parse_args()

def raw_abundance_maps(sample_ids, counts, feature_names, context):
    keys = [str(context['resolver'].resolve_text(str(feature), source='SILVA', feature_key=f't2d_keystoneness:feature:{position}').data_taxon_key) for position, feature in enumerate(feature_names)]
    result = {}
    for row, sample_id in enumerate(sample_ids):
        values = {}
        for position in np.flatnonzero(np.asarray(counts[row]) > 0):
            key = keys[int(position)]
            values[key] = values.get(key, 0.0) + float(counts[row, position])
        result[str(sample_id)] = values
    return result

def main() -> None:
    args = parse_args()
    if args.batch_size < 1:
        raise ValueError('--batch-size must be positive')
    sample_ids, counts, features, metadata, manifest = read_full_cohort_prepared(args.input_dir)
    if tuple(manifest['class_order']) != CLASS_ORDER:
        raise ValueError('prepared cohort class order differs from the scorer contract')
    if metadata['sample_id'].astype(str).duplicated().any():
        raise ValueError('sample identities must be unique')
    metadata = metadata.set_index(metadata['sample_id'].astype(str), drop=False)
    context = project_context()
    records, _, key_to_label = canonical_records(sample_ids, counts, features, context, source_id='t2d_keystoneness')
    model_keys_by_sample = {str(sample_id): set((str(key) for key in record['data_taxon_keys'])) for sample_id, record in zip(sample_ids, records, strict=True)}
    raw_by_sample = raw_abundance_maps(sample_ids, counts, features, context)
    model, head, artifact, device = restore_predictor(context, args.checkpoint, device_name=args.device)
    if artifact.get('fit_scope') != 'full_cohort':
        raise ValueError('candidate scores require the full-cohort fitted classifier')
    if tuple(artifact.get('class_names', ())) != CLASS_ORDER:
        raise ValueError('checkpoint class order differs from the T2D scoring contract')
    expected_class_map = {name: index for index, name in enumerate(CLASS_ORDER)}
    if artifact.get('class_to_index') != expected_class_map:
        raise ValueError('checkpoint class map differs from the T2D scoring contract')
    if any((parameter.requires_grad for parameter in model.parameters())):
        raise AssertionError('restored GutMIM backbone must be frozen for scoring')
    if any((parameter.requires_grad for parameter in head.parameters())):
        raise AssertionError('restored classifier head must be frozen for scoring')
    if model.training or head.training:
        raise AssertionError('restored predictor must be in inference mode')
    predictor = predict_loaded(model, head, 'categorical', records, np.arange(len(records)), device, artifact['training_config'])
    branch_names = tuple((str(name) for name in model.fusion.branch_names))
    if set(branch_names) != set(SOURCES) or len(branch_names) != len(SOURCES):
        raise ValueError(f'unexpected model gate branches: {branch_names}')
    class_columns = {name: f"prob_{re.sub('[^A-Za-z0-9]+', '_', name).strip('_').lower()}" for name in CLASS_ORDER}
    scored_by_sample = {}
    collector = PerformerAttentionCollector(model)
    collector.__enter__()
    try:
        with torch.inference_mode():
            for start in range(0, len(records), args.batch_size):
                indices = np.arange(start, min(start + args.batch_size, len(records)), dtype=int)
                batch = {key: value.to(device) for key, value in collate_task_records(records, indices, 512).items()}
                collector.matrices.clear()
                output = model(batch)
                k_values = member_importance(collector.matrices, batch['input_mask'], batch['token_ids']).cpu().numpy()
                gates = output['gate_weights'].detach().cpu().numpy()
                masks = (batch['input_mask'] & batch['token_ids'].ne(0)).cpu().numpy()
                components = components_from_named_gates(k_values, gates, branch_names, masks)
                for local_index, sample_index in enumerate(indices):
                    record = records[int(sample_index)]
                    sample_id = str(sample_ids[int(sample_index)])
                    keys = [str(key) for key in record['data_taxon_keys']]
                    valid_positions = np.flatnonzero(masks[local_index])
                    if len(keys) != len(valid_positions):
                        raise AssertionError('canonical taxa and valid microbial token axes differ')
                    current = {}
                    for key, position in zip(keys, valid_positions, strict=True):
                        levels = context['vocabulary'].level_ids(key)
                        genus_id = int(levels[5]) if len(levels) > 5 and int(levels[5]) > 0 else 0
                        taxonomy_ids = record['taxonomy_ids'][position]
                        data_id = int(context['vocabulary'].data_taxon_id_by_key.get(key, 0))
                        residual_id = int(context['vocabulary'].residual_id(key))
                        co_id = int(context['cooccurrence_map'].get(key, 0))
                        co_available = co_id in context['cooccurrence_available'] if co_id else False
                        taxonomy_available = any((int(value) > 0 for value in taxonomy_ids))
                        available = [source for source, flag in (('cooccurrence', co_available), ('taxonomy', taxonomy_available), ('abundance', True)) if flag]
                        current[key] = {'K': float(k_values[local_index, position]), 'gate_cooccurrence': float(gates[local_index, position, branch_names.index('cooccurrence')]), 'gate_taxonomy': float(gates[local_index, position, branch_names.index('taxonomy')]), 'gate_abundance': float(gates[local_index, position, branch_names.index('abundance')]), 'C_cooccurrence': float(components['cooccurrence'][local_index, position]), 'C_taxonomy': float(components['taxonomy'][local_index, position]), 'C_abundance': float(components['abundance'][local_index, position]), 'genus_taxon_id': genus_id if genus_id > 0 else np.nan, 'genus_key': f'genus:{genus_id}' if genus_id > 0 else '', 'source_available': '|'.join(available), 'source_missing': '|'.join((source for source in SOURCES if source not in available)), 'source_available_cooccurrence': bool(co_available), 'source_available_taxonomy': bool(taxonomy_available), 'source_available_abundance': True, 'data_taxon_id': data_id, 'data_residual_id': residual_id}
                    scored_by_sample[sample_id] = current
    finally:
        collector.__exit__(None, None, None)
    rows = []
    for sample_index, sample_value in enumerate(map(str, sample_ids)):
        meta = metadata.loc[sample_value]
        scored = scored_by_sample.get(sample_value, {})
        for key, amount in sorted(raw_by_sample[sample_value].items()):
            item = scored.get(key)
            levels = context['vocabulary'].level_ids(key)
            genus_key = ''
            genus_id = 0
            if len(levels) > 5 and int(levels[5]) > 0:
                genus_id = int(levels[5])
                genus_key = f'genus:{genus_id}'
            data_id = int(context['vocabulary'].data_taxon_id_by_key.get(key, 0))
            residual_id = int(context['vocabulary'].residual_id(key))
            co_id = int(context['cooccurrence_map'].get(key, 0))
            co_available = co_id in context['cooccurrence_available'] if co_id else False
            taxonomy_available = any((int(value) > 0 for value in levels))
            available = [source for source, flag in (('cooccurrence', co_available), ('taxonomy', taxonomy_available), ('abundance', True)) if flag]
            path = context['vocabulary'].data_path_by_key.get(key, ())
            row = {'sample_id': sample_value, 'subject_id': str(meta['subject_id']), 'phenotype_class': str(meta['phenotype_class']), 'class_index': int(meta['class_index']), 'auc_glucose': meta['auc_glucose'], 'canonical_taxon_key': key, 'canonical_taxon_name': '; '.join(path) if path else key_to_label.get(key, key), 'genus_key': genus_key, 'genus_taxon_id': genus_id if genus_id > 0 else np.nan, 'abundance': float(amount), 'taxon_identity_status': 'confirmed_reference' if key.startswith('silva:') else 'unmapped_raw_taxon', 'entered_model': bool(key in model_keys_by_sample[sample_value]), 'model_token_status': 'scored' if item is not None else 'entered_but_unscorable' if key in model_keys_by_sample[sample_value] else 'truncated_before_model', 'presence_status': 'present_scored' if item is not None else 'present_model_unscorable' if key in model_keys_by_sample[sample_value] else 'present_unscored_truncated', 'K': np.nan, 'gate_cooccurrence': np.nan, 'gate_taxonomy': np.nan, 'gate_abundance': np.nan, 'C_cooccurrence': np.nan, 'C_taxonomy': np.nan, 'C_abundance': np.nan, 'source_available': '|'.join(available), 'source_missing': '|'.join((source for source in SOURCES if source not in available)), 'source_available_cooccurrence': bool(co_available), 'source_available_taxonomy': bool(taxonomy_available), 'source_available_abundance': True, 'data_taxon_id': data_id, 'data_residual_id': residual_id, 'predicted_class': CLASS_ORDER[int(predictor['prediction'][sample_index])]}
            for class_name, column in class_columns.items():
                row[column] = float(predictor['probability'][sample_index, CLASS_ORDER.index(class_name)])
            if item is not None:
                row.update(item)
            rows.append(row)
    output = args.output or GUTMIM_ARTIFACTS / 'sample_taxon_scores.tsv'
    output.parent.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(rows)
    component_sum = frame[['C_cooccurrence', 'C_taxonomy', 'C_abundance']].sum(axis=1, min_count=3)
    scored_rows = frame.loc[frame['K'].notna()].copy()
    scored_rows['C_sum'] = component_sum.loc[scored_rows.index]
    quality = frame.groupby('sample_id', as_index=False).agg(K_sum=('K', 'sum'), n_raw_detected_taxa=('canonical_taxon_key', 'size'), n_entered_model=('entered_model', 'sum'), n_scored_taxa=('K', 'count'))
    c_quality = scored_rows.groupby('sample_id', as_index=False).agg(C_sum=('C_sum', 'sum'))
    quality = quality.merge(c_quality, on='sample_id', how='left', validate='one_to_one')
    quality['K_sum_is_one'] = np.isclose(quality['K_sum'], 1.0, atol=1e-05, rtol=1e-05)
    quality['C_sum_matches_K'] = np.isclose(quality['C_sum'], quality['K_sum'], atol=1e-06, rtol=1e-05)
    if not quality['K_sum_is_one'].all() or not quality['C_sum_matches_K'].all():
        raise AssertionError('per-sample K normalization or C conservation failed')
    frame.to_csv(output, sep='\t', index=False)
    quality.to_csv(output.with_name('sample_score_audit.tsv'), sep='\t', index=False)
    audit = {'task': 't2d_keystoneness_five_class', 'score_table': str(output), 'checkpoint': str(args.checkpoint), 'n_samples': int(len(sample_ids)), 'n_taxon_rows': int(len(frame)), 'n_scored_taxon_rows': int(frame['K'].notna().sum()), 'n_unscored_truncated_taxon_rows': int(frame['presence_status'].eq('present_unscored_truncated').sum()), 'n_entered_but_unscorable_taxon_rows': int(frame['presence_status'].eq('present_model_unscorable').sum()), 'n_truncated_before_model_taxon_rows': int(frame['model_token_status'].eq('truncated_before_model').sum()), 'all_samples_passed_K_and_C_checks': True, 'class_counts': {str(key): int(value) for key, value in metadata['phenotype_class'].value_counts().sort_index().items()}, 'auc_glucose_missingness_does_not_remove_samples': True, 'clinical_fields_are_not_model_inputs': True, 'attention_self_links_included': True, 'k_normalization': 'valid microbial tokens per sample', 'source_component': 'K multiplied by named actual model gate; no missing-prior renormalization', 'truncated_or_unmapped_taxa_retained': True}
    audit_path = output.with_name('sample_taxon_scores_manifest.json')
    audit_path.write_text(json.dumps(audit, indent=2, sort_keys=True), encoding='utf-8')
    print(f'sample_taxon_scores\t{len(frame)} rows\t{output}')
if __name__ == '__main__':
    main()
