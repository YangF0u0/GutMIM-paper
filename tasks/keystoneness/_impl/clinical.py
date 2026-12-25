from common.io import output_root
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from common.io import task_root
from common.experiment import table, save_table

def source(args):
    return Path(args.input) if args.input else output_root('keystoneness') / 'results/sample_genus_scores.tsv'

def prepare(args):
    if not source(args).is_file():
        raise FileNotFoundError('run keystoneness first, or supply --input SAMPLE_GENUS_SCORES')

def run(args):
    frame = table(source(args))
    required = {'sample_id', 'subject_id', 'genus_key', 'abundance', 'C_cooccurrence', 'auc_glucose', 'phenotype_class'}
    if not required.issubset(frame.columns):
        raise ValueError('clinical input lacks columns: ' + str(sorted(required - set(frame))))
    if frame.duplicated(['sample_id', 'genus_key']).any():
        raise ValueError('duplicate sample/genus rows')
    identities = frame[['sample_id', 'subject_id']].drop_duplicates()
    if identities.subject_id.duplicated().any():
        raise ValueError('clinical mode requires one sample per subject')
    for column in ('abundance', 'C_cooccurrence', 'auc_glucose'):
        frame[column] = pd.to_numeric(frame[column], errors='coerce')
    if frame.abundance.isna().any() or (frame.abundance < 0).any():
        raise ValueError('invalid genus abundance')
    totals = frame.groupby('sample_id').abundance.sum()
    if (totals <= 0).any():
        raise ValueError('sample has no mapped genus mass')
    frame['relative_abundance'] = frame.abundance / frame.sample_id.map(totals)
    rows = []
    detection = []
    for (key, part) in frame.groupby('genus_key'):
        for variable in ('relative_abundance', 'C_cooccurrence'):
            x = part[variable].to_numpy(float)
            y = part.auc_glucose.to_numpy(float)
            keep = np.isfinite(x) & np.isfinite(y)
            status = 'evaluated' if keep.sum() >= 3 and np.ptp(x[keep]) > 0 and (np.ptp(y[keep]) > 0) else 'insufficient_variation'
            (rho, p) = spearmanr(x[keep], y[keep]) if status == 'evaluated' else (np.nan, np.nan)
            rows.append(dict(genus_key=key, variable=variable, endpoint='auc_glucose', samples=int(keep.sum()), spearman_r=rho, p_value=p))
        for (phenotype, subset) in part.groupby('phenotype_class'):
            detection.append(dict(genus_key=key, phenotype=phenotype, samples=len(subset), detected=int((subset.abundance > 0).sum()), detection_rate=float((subset.abundance > 0).mean())))
    out = output_root('keystoneness') / 'clinical'
    save_table(out / 'associations.tsv', rows)
    save_table(out / 'detection.tsv', detection)

def summarize(args):
    out = output_root('keystoneness') / 'clinical'
    frame = table(out / 'associations.tsv')
    save_table(out / 'summary.tsv', [dict(genera=frame.genus_key.nunique(), evaluated=int(pd.to_numeric(frame.spearman_r, errors='coerce').notna().sum()))])
