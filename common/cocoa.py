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


def load_prepared_inputs(project_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    input_dir = project_dir / 'inputs' / 'cocoa'
    required = [input_dir / 'cohort_metadata.csv', input_dir / 'counts.csv', input_dir / 'taxonomy.csv', input_dir / 'source_counts.csv', input_dir / 'source_taxonomy.csv']
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError(f'Run prepare.py first; missing COCOA inputs: {missing}')
    metadata = pd.read_csv(required[0], dtype={'sample_id': str, 'subject_id': str, 'phenotype': str, 'visit_label': str})
    counts = pd.read_csv(required[1], dtype={'sample_id': str})
    taxonomy = pd.read_csv(required[2], dtype={'feature_id': str, 'taxonomy_path': str}).fillna('')
    source_counts = pd.read_csv(required[3], dtype={'sample_id': str})
    source_taxonomy = pd.read_csv(required[4], dtype={'source_feature_id': str, 'feature_id': str})
    if metadata['sample_id'].duplicated().any() or counts['sample_id'].astype(str).tolist() != metadata['sample_id'].astype(str).tolist():
        raise ValueError('Prepared COCOA metadata and count matrices have mismatched sample axes')
    if source_counts['sample_id'].astype(str).tolist() != metadata['sample_id'].astype(str).tolist():
        raise ValueError('Prepared COCOA metadata and native source matrix have mismatched sample axes')
    if counts.columns[1:].astype(str).tolist() != taxonomy['feature_id'].astype(str).tolist():
        raise ValueError('Prepared COCOA taxonomy map and merged count feature axes differ')
    if source_counts.columns[1:].astype(str).tolist() != source_taxonomy['source_feature_id'].astype(str).tolist():
        raise ValueError('Prepared COCOA source taxonomy map and native source feature axes differ')
    return (metadata, counts, taxonomy)
