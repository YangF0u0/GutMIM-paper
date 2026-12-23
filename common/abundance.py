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


def read_abundance_matrix(path: str | Path, sample_column: str='Sample') -> tuple[list[str], list[str], np.ndarray]:
    source = Path(path)
    with source.open('r', encoding='utf-8-sig') as stream:
        first_line = stream.readline().strip()
    if first_line == '# Constructed from biom file':
        frame = pd.read_csv(source, skiprows=1, low_memory=False)
        if len(frame.columns) < 2 or str(frame.columns[0]) != '#OTU ID':
            raise ValueError("BIOM abundance input must begin with a '#OTU ID' feature column")
        features = frame.iloc[:, 0].astype(str).tolist()
        sample_ids = [str(name) for name in frame.columns[1:]]
        values = frame.iloc[:, 1:].apply(pd.to_numeric, errors='raise').to_numpy(dtype=np.float64).T
    else:
        frame = pd.read_csv(source, low_memory=False)
        if sample_column not in frame.columns or len(frame.columns) < 2:
            raise ValueError(f'Abundance input must contain {sample_column!r} and feature columns')
        sample_ids = frame[sample_column].astype(str).tolist()
        features = [str(name) for name in frame.columns if name != sample_column]
        values = frame.loc[:, features].apply(pd.to_numeric, errors='raise').to_numpy(dtype=np.float64)
    if len(sample_ids) != len(set(sample_ids)):
        raise ValueError('Abundance matrix contains duplicate sample IDs')
    if len(features) != len(set(features)):
        raise ValueError('Abundance matrix contains duplicate feature IDs')
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError('Raw abundance values must be finite and non-negative')
    if np.any(values.sum(axis=1) <= 0):
        raise ValueError('Every abundance sample must contain positive mass')
    return (sample_ids, features, values)
