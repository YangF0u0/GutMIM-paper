from __future__ import annotations
from common.io import output_root
from common.io import source_root, task_root
ROOT = source_root()
TASK = task_root('disease_classification')
SOURCE_TASK = ROOT / 'downstream/disease_phenotyping/multilabel_classification'
PREPARED = SOURCE_TASK / 'runs'
MODELS = output_root('disease_classification') / 'models/multilabel'
LEGACY_METHODS = ()
import argparse
import hashlib
import json
import math
import shutil
import struct
from collections import defaultdict
from pathlib import Path
from typing import Any
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, label_ranking_average_precision_score, roc_auc_score
from tasks.disease_classification._impl.data import PREDICTIONS, VALIDATION, config
from tasks.disease_classification._impl.metrics import METHODS, DISPLAY_NAMES, METHOD_COLORS, RADAR_METRICS, SEEDS
from tasks.disease_classification._impl.metrics import PENDING_RUNS, REQUIRED_OOF_FIELDS, TABLES, TASK, THRESHOLD_PROTOCOL, load_multilabel_context, read_json, read_tsv, run_dir, sha256_file, validate_method_run, validate_oof, write_json, write_tsv
RADAR_DEFINITIONS = {'LRAP': 'label_ranking_average_precision_score on continuous OOF scores', 'Precision': 'TP/(TP+FP); zero when the predicted set is empty', 'Recall': 'TP/(TP+FN)', 'Jaccard': 'TP/(TP+FP+FN)', 'Complete detection': 'FN=0; extra predicted labels are allowed', 'Exact match': 'FN=0 and FP=0'}

def mean_complete(values: list[float | None], expected: int) -> float | None:
    if len(values) != expected or any((value is None or not math.isfinite(float(value)) for value in values)):
        return None
    return float(np.mean(values))

def compute_per_disease_and_summary(frame, context, prediction_sha: str):
    labels = list(context['labels'])
    common = list(context['common_axis'])
    samples = list(context['samples'])
    sample_index = context['sample_index']
    label_index = {label: i for (i, label) in enumerate(labels)}
    unit_by_sample = context['unit_by_sample']
    per_disease = []
    summary = []
    plot_disease = []
    radar_seed = []
    for method in METHODS:
        for seed in SEEDS:
            part = frame[(frame['method'] == method) & (frame['seed'] == seed)]
            if len(part) != len(samples) * len(labels):
                raise ValueError(f'OOF coverage mismatch for {method}/{seed}')
            if part.duplicated(['sample_id', 'label']).any():
                raise ValueError(f'duplicate sample/label rows for {method}/{seed}')
            truth_matrix = np.zeros((len(samples), len(labels)), dtype=np.int8)
            score_matrix = np.zeros((len(samples), len(labels)), dtype=np.float64)
            prediction_matrix = np.zeros((len(samples), len(labels)), dtype=np.int8)
            for row in part.itertuples(index=False):
                (i, j) = (sample_index[str(row.sample_id)], label_index[str(row.label)])
                truth_matrix[i, j] = int(row.y_true)
                score_matrix[i, j] = float(row.score)
                prediction_matrix[i, j] = int(row.prediction)
            label_metrics = {}
            for label in labels:
                label_part = part[part['label'] == label]
                truth = label_part['y_true'].to_numpy(dtype=np.int8)
                scores = label_part['score'].to_numpy(dtype=np.float64)
                positive = int(truth.sum())
                negative = len(truth) - positive
                auc = float(roc_auc_score(truth, scores)) if positive and negative else None
                ap = float(average_precision_score(truth, scores)) if positive else None
                units = defaultdict(set)
                for (sample, value) in zip(label_part['sample_id'], truth):
                    units[unit_by_sample[str(sample)]].add(int(value))
                positive_units = sum((1 in values for values in units.values()))
                negative_units = sum((0 in values for values in units.values()))
                mixed_units = sum((len(values) > 1 for values in units.values()))
                status = 'evaluable' if auc is not None else 'no_positive_support' if not positive else 'no_negative_support'
                label_metrics[label] = {'auroc': auc, 'average_precision': ap, 'status': status}
                per_disease.append({'method': method, 'seed': seed, 'disease': label, 'fixed_order': label_index[label] + 1, 'auroc': auc if auc is not None else 'NA', 'average_precision': ap if ap is not None else 'NA', 'support_positive_samples': positive, 'support_negative_samples': negative, 'support_positive_subjects': positive_units, 'support_negative_subjects': negative_units, 'support_mixed_subjects': mixed_units, 'common_disease': str(label in common).lower(), 'status': status, 'prediction_sha256': prediction_sha})
            auc_values = [label_metrics[label]['auroc'] for label in labels]
            ap_values = [label_metrics[label]['average_precision'] for label in labels]
            common_auc = [label_metrics[label]['auroc'] for label in common]
            common_ap = [label_metrics[label]['average_precision'] for label in common]
            summary.append({'method': method, 'seed': seed, 'full_ten_label_macro_auroc': mean_complete(auc_values, len(labels)) if mean_complete(auc_values, len(labels)) is not None else 'NA', 'full_ten_label_macro_average_precision': mean_complete(ap_values, len(labels)) if mean_complete(ap_values, len(labels)) is not None else 'NA', 'full_ten_label_evaluable_auroc_diseases': sum((value is not None for value in auc_values)), 'full_ten_label_evaluable_ap_diseases': sum((value is not None for value in ap_values)), 'common_axis_macro_auroc': mean_complete(common_auc, len(common)) if mean_complete(common_auc, len(common)) is not None else 'NA', 'common_axis_macro_average_precision': mean_complete(common_ap, len(common)) if mean_complete(common_ap, len(common)) is not None else 'NA', 'common_axis_disease_count': len(common), 'prediction_sha256': prediction_sha})
            common_population_auc = []
            for label in labels:
                label_part = part[part['label'] == label]
                truth = label_part['y_true'].to_numpy(dtype=np.int8)
                scores = label_part['score'].to_numpy(dtype=np.float64)
                common_population_auc.append(float(roc_auc_score(truth, scores)) if truth.sum() and len(truth) - truth.sum() else None)
            y_count = truth_matrix.sum(axis=1)
            evaluation_indices = np.flatnonzero(y_count >= 2)
            lrap_indices = np.flatnonzero((y_count >= 2) & (y_count < len(labels)))
            if not len(evaluation_indices) or not len(lrap_indices):
                raise ValueError('radar metric population is empty for the locked ten-label axis')
            sample_metric_values = {metric: {} for metric in RADAR_METRICS}
            for i in evaluation_indices:
                truth = truth_matrix[i]
                predicted = prediction_matrix[i]
                tp = int(np.sum((truth == 1) & (predicted == 1)))
                fp = int(np.sum((truth == 0) & (predicted == 1)))
                fn = int(np.sum((truth == 1) & (predicted == 0)))
                sample = samples[i]
                predicted_count = tp + fp
                union_count = tp + fp + fn
                sample_metric_values['Precision'][sample] = tp / predicted_count if predicted_count else 0.0
                sample_metric_values['Recall'][sample] = tp / int(y_count[i])
                sample_metric_values['Jaccard'][sample] = tp / union_count if union_count else 0.0
                sample_metric_values['Complete detection'][sample] = float(fn == 0)
                sample_metric_values['Exact match'][sample] = float(fn == 0 and fp == 0)
                if i in set(lrap_indices.tolist()):
                    sample_metric_values['LRAP'][sample] = float(label_ranking_average_precision_score(truth.reshape(1, -1), score_matrix[i].reshape(1, -1)))
            full_positive = int(np.sum(y_count[evaluation_indices] == len(labels)))
            for metric in RADAR_METRICS:
                cohort_indices = lrap_indices if metric == 'LRAP' else evaluation_indices
                cohort_samples = [samples[i] for i in cohort_indices]
                by_unit = defaultdict(list)
                for sample in cohort_samples:
                    by_unit[unit_by_sample[sample]].append(sample_metric_values[metric][sample])
                subject_values = [float(np.mean(values)) for values in by_unit.values()]
                value = float(np.mean(subject_values))
                if not math.isfinite(value) or not 0 <= value <= 1:
                    raise ValueError(f'radar metric outside [0,1]: {method}/{seed}/{metric}')
                radar_seed.append({'method': method, 'display_name': DISPLAY_NAMES[method], 'display_order': METHODS.index(method) + 1, 'color': METHOD_COLORS[method], 'seed': seed, 'metric': metric, 'value': value, 'valid_sample_count': len(cohort_samples), 'valid_subject_count': len(by_unit), 'label_space': json.dumps(labels, ensure_ascii=False, separators=(',', ':')), 'label_count': len(labels), 'lrap_excluded_full_positive_sample_count': full_positive if metric == 'LRAP' else 0, 'sample_population': '2 <= K_i < |D|' if metric == 'LRAP' else 'K_i >= 2', 'metric_definition': RADAR_DEFINITIONS[metric], 'score_source': 'predictions/oof_predictions.tsv:score' if metric == 'LRAP' else 'not used', 'threshold_source': 'not used for LRAP' if metric == 'LRAP' else 'predictions/oof_predictions.tsv:threshold and prediction', 'subject_aggregation': 'mean within subject, then equal-weight mean across subjects', 'prediction_sha256': prediction_sha})
    for method in METHODS:
        for (label_index_value, label) in enumerate(labels):
            records = [row for row in per_disease if row['method'] == method and row['disease'] == label]
            values = [None if row['auroc'] == 'NA' else float(row['auroc']) for row in records]
            value = mean_complete(values, len(SEEDS))
            plot_disease.append({'method': method, 'display_name': DISPLAY_NAMES[method], 'display_order': METHODS.index(method) + 1, 'color': METHOD_COLORS[method], 'disease': label, 'fixed_order': label_index_value + 1, 'auroc': value if value is not None else 'NA', 'common_disease': str(label in common).lower(), 'population': 'all samples in the locked multilabel OOF', 'prediction_sha256': prediction_sha})
    plot_macro = []
    for method in METHODS:
        method_rows = [row for row in summary if row['method'] == method]
        common_values = [None if row['common_axis_macro_auroc'] == 'NA' else float(row['common_axis_macro_auroc']) for row in method_rows]
        value = mean_complete(common_values, len(SEEDS))
        plot_macro.append({'condition': 'multilabel', 'method': method, 'macro_auroc': value if value is not None else 'NA', 'disease_count': len(common), 'seed_count': len(SEEDS), 'population_note': 'complete multilabel evaluation cohort; seven locked common diseases', 'status': 'evaluable' if value is not None else 'incomplete_common_axis'})
    radar_aggregate = []
    for method in METHODS:
        for metric in RADAR_METRICS:
            records = [row for row in radar_seed if row['method'] == method and row['metric'] == metric]
            if len(records) != len(SEEDS):
                raise ValueError(f'radar seed coverage mismatch: {method}/{metric}')
            samples = {int(row['valid_sample_count']) for row in records}
            subjects = {int(row['valid_subject_count']) for row in records}
            excluded = {int(row['lrap_excluded_full_positive_sample_count']) for row in records}
            if len(samples) != 1 or len(subjects) != 1 or len(excluded) != 1:
                raise ValueError(f'radar evaluation population differs by seed: {method}/{metric}')
            radar_aggregate.append({'method': method, 'display_name': DISPLAY_NAMES[method], 'display_order': METHODS.index(method) + 1, 'color': METHOD_COLORS[method], 'metric': metric, 'value': float(np.mean([float(row['value']) for row in records])), 'valid_sample_count': next(iter(samples)), 'valid_subject_count': next(iter(subjects)), 'label_space': records[0]['label_space'], 'label_count': len(context['labels']), 'lrap_excluded_full_positive_sample_count': next(iter(excluded)), 'seed_count': len(SEEDS), 'seed_aggregation': 'equal-weight mean of per-seed subject-level means', 'unit_mapping_source': 'data/eval_data/sample_eligibility.tsv:global_unit_id', 'score_source': 'predictions/oof_predictions.tsv:score for LRAP', 'threshold_source': 'predictions/oof_predictions.tsv:threshold and prediction for binary metrics', 'prediction_sha256': prediction_sha})
    return (per_disease, summary, plot_disease, plot_macro, radar_seed, radar_aggregate)
