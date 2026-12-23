from __future__ import annotations
from pathlib import Path
from typing import Any, Mapping, Sequence
from collections import defaultdict, deque
import json
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

from sklearn.linear_model import LogisticRegression
VISIT_ORDER = ('6m', '12m', '24m', '36m')
JOINT_CLASS_NAMES = tuple(f'{visit}_{phenotype}' for visit in VISIT_ORDER for phenotype in ('non_ad','ad'))


def _class_spec(metadata: pd.DataFrame) -> tuple[np.ndarray, list[str]]:
    visit_index = {label: index for index, label in enumerate(VISIT_ORDER)}
    visit = metadata['visit_label'].astype(str).to_numpy()
    phenotype = metadata['phenotype'].astype(str).to_numpy()
    if not set(visit).issubset(visit_index):
        raise ValueError('Joint task received an unregistered visit label')
    ad = phenotype != 'healthy'
    target = np.asarray([2 * visit_index[label] + int(is_ad) for label, is_ad in zip(visit, ad)], dtype=int)
    counts = [int(np.count_nonzero(target == value)) for value in range(len(JOINT_CLASS_NAMES))]
    return (target, counts)

def _validate_joint_probabilities(probabilities: np.ndarray, n_samples: int) -> np.ndarray:
    values = np.asarray(probabilities, dtype=float)
    if values.shape != (int(n_samples), len(JOINT_CLASS_NAMES)):
        raise ValueError(f'Joint classifier must return the fixed {len(JOINT_CLASS_NAMES)}-class axis; got {values.shape}')
    if not np.isfinite(values).all() or (values < 0).any() or (values > 1).any():
        raise ValueError('Joint probabilities must be finite and lie in [0, 1]')
    if not np.allclose(values.sum(axis=1), 1.0, rtol=0, atol=1e-06):
        raise ValueError('Joint probability rows must sum to one')
    return values

def _development_score(probabilities: np.ndarray) -> tuple[float, float, bool]:
    values = np.asarray(probabilities, dtype=float)
    health = values[0::2]
    support = float(health.sum())
    zero_support = not np.isfinite(support) or support <= 0
    if zero_support:
        normalized = np.full(4, 0.25, dtype=float)
    else:
        normalized = health / support
    score = float(np.dot(normalized, np.asarray([6.0, 12.0, 24.0, 36.0])))
    return (score, support, zero_support)

def _within_age_ad_score(probabilities: np.ndarray, visit_label: str) -> float:
    visit_index = VISIT_ORDER.index(str(visit_label))
    p_healthy = float(probabilities[2 * visit_index])
    p_ad = float(probabilities[2 * visit_index + 1])
    denominator = p_healthy + p_ad
    if not np.isfinite(denominator) or denominator <= 0:
        return float('nan')
    return p_ad / denominator

def _fit_health_reference(scores: np.ndarray, metadata: pd.DataFrame, train_indices: Sequence[int], healthy_mask: np.ndarray, *, excluded_subject: str | None, shrinkage: float, floor_fraction: float) -> dict[str, dict[str, Any]]:
    train = np.asarray(train_indices, dtype=int)
    allowed = healthy_mask[train] & np.isfinite(scores[train])
    if excluded_subject is not None:
        allowed &= metadata.iloc[train]['subject_id'].astype(str).to_numpy() != str(excluded_subject)
    reference_indices = train[allowed]
    if not len(reference_indices):
        return {visit: {'center': float('nan'), 'scale': float('nan'), 'n_healthy': 0, 'status': 'no_healthy_oof_reference'} for visit in VISIT_ORDER}
    reference_values = scores[reference_indices]
    global_center = float(np.mean(reference_values))
    global_scale = float(np.std(reference_values, ddof=1)) if len(reference_values) > 1 else float('nan')
    if not np.isfinite(global_scale) or global_scale <= 0:
        return {visit: {'center': global_center, 'scale': float('nan'), 'n_healthy': int(len(reference_indices)), 'status': 'zero_or_unestimable_global_scale'} for visit in VISIT_ORDER}
    reference_labels = metadata.iloc[reference_indices]['visit_label'].astype(str).to_numpy()
    result: dict[str, dict[str, Any]] = {}
    for visit in VISIT_ORDER:
        local = reference_indices[reference_labels == visit]
        n_local = len(local)
        if not n_local:
            result[visit] = {'center': global_center, 'scale': max(floor_fraction * global_scale, 1e-08), 'n_healthy': 0, 'status': 'global_center_scale_fallback'}
            continue
        local_values = scores[local]
        local_center = float(np.mean(local_values))
        center = (n_local * local_center + shrinkage * global_center) / (n_local + shrinkage)
        local_scale = float(np.std(local_values, ddof=1)) if n_local > 1 else global_scale
        if not np.isfinite(local_scale) or local_scale <= 0:
            local_scale = global_scale
        pooled_variance = (max(n_local - 1, 0) * local_scale ** 2 + shrinkage * global_scale ** 2) / (max(n_local - 1, 0) + shrinkage)
        scale = max(float(np.sqrt(pooled_variance)), floor_fraction * global_scale, 1e-08)
        result[visit] = {'center': center, 'scale': scale, 'n_healthy': int(n_local), 'status': 'complete'}
    return result

def _patient_readout_rows(readouts: pd.DataFrame, reference: pd.DataFrame, *, split: str, score_scope: str) -> pd.DataFrame:
    frame = readouts.loc[readouts['split'].astype(str).eq(split) & readouts['fit_scope'].astype(str).eq(score_scope)].copy()
    if frame.empty:
        return pd.DataFrame()
    reference_labels = reference.assign(sample_id=reference['sample_id'].astype(str)).set_index('sample_id')['gmt_label']
    expected_labels = frame['sample_id'].astype(str).map(reference_labels)
    if expected_labels.isna().any():
        raise ValueError(f'GMT reference does not cover {split} samples for the clinical readout')
    if 'gmt_label' in frame.columns:
        if frame['gmt_label'].astype(str).ne(expected_labels.astype(str)).any():
            raise ValueError(f'Joint readout GMT labels disagree with the shared reference for {split} samples')
    else:
        frame['gmt_label'] = expected_labels.to_numpy()
    rows: list[dict[str, Any]] = []
    for subject_id, group in frame.groupby('subject_id', sort=True, observed=True):
        visits = group.sort_values(['age_months', 'sample_id'], kind='mergesort')
        if visits['age_months'].nunique() < 2:
            continue
        if visits['split'].nunique() != 1 or visits['phenotype'].nunique() != 1:
            raise ValueError(f'Clinical readout child {subject_id} has inconsistent split or phenotype')
        first = visits.iloc[0]
        last = visits.iloc[-1]
        age_interval = float(last['age_months'] - first['age_months'])
        if age_interval <= 0:
            raise ValueError(f'Clinical readout child {subject_id} has non-positive visit interval')
        z_values = pd.to_numeric(visits['deviation_z'], errors='coerce').to_numpy(dtype=float)
        row: dict[str, Any] = {'subject_id': str(subject_id), 'split': split, 'ad_outcome': int(str(last['phenotype']) != 'healthy'), 'last_phenotype': str(last['phenotype']), 'first_sample_id': str(first['sample_id']), 'last_sample_id': str(last['sample_id']), 'first_age_months': float(first['age_months']), 'last_age_months': float(last['age_months']), 'month_interval': age_interval, 'n_observed_visits': int(len(visits)), 'first_gmt2': int(str(first['gmt_label']) == 'GMT2'), 'last_gmt2': int(str(last['gmt_label']) == 'GMT2'), 'z_first': float(first['deviation_z']) if np.isfinite(float(first['deviation_z'])) else float('nan'), 'z_last': float(last['deviation_z']) if np.isfinite(float(last['deviation_z'])) else float('nan'), 'z_slope_per_month': float((z_values[-1] - z_values[0]) / age_interval) if np.isfinite(z_values[[0, -1]]).all() else float('nan'), 'last_visit_label': str(last['visit_label']), 'z_last_by_6m': float(last['deviation_z']) if last['visit_label'] == '6m' else 0.0, 'z_last_by_12m': float(last['deviation_z']) if last['visit_label'] == '12m' else 0.0, 'z_last_by_24m': float(last['deviation_z']) if last['visit_label'] == '24m' else 0.0, 'z_last_by_36m': float(last['deviation_z']) if last['visit_label'] == '36m' else 0.0, 'sampled_6m': int('6m' in set(visits['visit_label'].astype(str))), 'sampled_12m': int('12m' in set(visits['visit_label'].astype(str))), 'sampled_24m': int('24m' in set(visits['visit_label'].astype(str))), 'sampled_36m': int('36m' in set(visits['visit_label'].astype(str))), 'first_visit_6m': int(first['visit_label'] == '6m'), 'first_visit_12m': int(first['visit_label'] == '12m'), 'first_visit_24m': int(first['visit_label'] == '24m'), 'first_visit_36m': int(first['visit_label'] == '36m'), 'last_visit_6m': int(last['visit_label'] == '6m'), 'last_visit_12m': int(last['visit_label'] == '12m'), 'last_visit_24m': int(last['visit_label'] == '24m'), 'last_visit_36m': int(last['visit_label'] == '36m')}
        rows.append(row)
    return pd.DataFrame(rows)

def _clinical_features(frame: pd.DataFrame, variant: str) -> tuple[np.ndarray, list[str]]:
    columns = _clinical_feature_columns(variant)
    values = frame[columns].apply(pd.to_numeric, errors='coerce').to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError(f'Clinical readout {variant} contains non-finite input values')
    return (values, columns)

def _clinical_feature_columns(variant: str) -> list[str]:
    base = ['first_age_months', 'last_age_months', 'month_interval', 'n_observed_visits', 'sampled_6m', 'sampled_12m', 'sampled_24m', 'sampled_36m', 'first_visit_6m', 'first_visit_12m', 'first_visit_24m', 'first_visit_36m', 'last_visit_6m', 'last_visit_12m', 'last_visit_24m', 'last_visit_36m', 'first_gmt2', 'last_gmt2']
    columns = list(base)
    if variant in {'current_deviation', 'history_increment'}:
        columns += ['z_last', 'z_last_by_6m', 'z_last_by_12m', 'z_last_by_24m', 'z_last_by_36m']
    if variant == 'history_increment':
        columns.append('z_slope_per_month')
    return columns

def _clinical_complete_rows(frame: pd.DataFrame, variant: str) -> np.ndarray:
    columns = _clinical_feature_columns(variant)
    values = frame[columns].apply(pd.to_numeric, errors='coerce').to_numpy(dtype=float)
    return np.isfinite(values).all(axis=1)

def _fit_clinical_logistic(train_frame: pd.DataFrame, test_frame: pd.DataFrame, variant: str, *, seed: int, logistic_c: float, class_weight: str | None) -> tuple[np.ndarray, dict[str, Any]]:
    train_x, columns = _clinical_features(train_frame, variant)
    test_x, _ = _clinical_features(test_frame, variant)
    mean = train_x.mean(axis=0)
    scale = train_x.std(axis=0, ddof=0)
    scale[~np.isfinite(scale) | (scale <= 0)] = 1.0
    train_x = (train_x - mean) / scale
    test_x = (test_x - mean) / scale
    train_y = train_frame['ad_outcome'].to_numpy(dtype=int)
    if len(np.unique(train_y)) < 2:
        raise ValueError('Outer training clinical readout has only one AD outcome class')
    model = LogisticRegression(penalty='l2', C=float(logistic_c), class_weight=class_weight, solver='lbfgs', max_iter=2000, random_state=int(seed))
    model.fit(train_x, train_y)
    probabilities = model.predict_proba(test_x)
    output = np.zeros(len(test_frame), dtype=float)
    for column, class_value in enumerate(model.classes_):
        if int(class_value) == 1:
            output = probabilities[:, column]
    if not np.isfinite(output).all() or ((output < 0) | (output > 1)).any():
        raise ValueError(f'Clinical readout {variant} returned invalid probabilities')
    return (output, {'feature_columns': columns, 'training_mean': mean.tolist(), 'training_scale': scale.tolist(), 'classes': model.classes_.astype(int).tolist(), 'training_subject_count': int(len(train_frame)), 'training_ad_count': int(np.count_nonzero(train_y == 1)), 'training_non_ad_count': int(np.count_nonzero(train_y == 0)), 'logistic_c': float(logistic_c), 'class_weight': class_weight})



def _three_fold_subjects(metadata: pd.DataFrame, train_indices: np.ndarray, seed: int) -> list[tuple[np.ndarray, np.ndarray]]:
    from sklearn.model_selection import StratifiedKFold
    train = np.asarray(train_indices, dtype=int)
    block = metadata.iloc[train][['subject_id', 'phenotype']].drop_duplicates().sort_values('subject_id', kind='mergesort')
    if block['subject_id'].duplicated().any():
        raise ValueError('A COCOA subject has inconsistent phenotype values across visits')
    subject_ids = block['subject_id'].astype(str).to_numpy()
    phenotypes = block['phenotype'].astype(str).to_numpy()
    folds = StratifiedKFold(n_splits=3, shuffle=True, random_state=int(seed))
    result = []
    for training_subject_rows, held_subject_rows in folds.split(subject_ids, phenotypes):
        training_subjects = set(subject_ids[training_subject_rows])
        held_subjects = set(subject_ids[held_subject_rows])
        fit_samples = train[np.isin(metadata.iloc[train]['subject_id'].astype(str), list(training_subjects))]
        held_samples = train[np.isin(metadata.iloc[train]['subject_id'].astype(str), list(held_subjects))]
        result.append((fit_samples, held_samples))
    return result
