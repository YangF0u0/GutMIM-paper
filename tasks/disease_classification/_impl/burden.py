from common.io import output_root
from pathlib import Path
import numpy as np
import pandas as pd
from common.io import task_root, config
from common.experiment import table, save_table
TASK = task_root('disease_classification')

def sources(args):
    if args.input:
        return [Path(args.input)]
    return [output_root('disease_classification') / 'models/multilabel/GutMIM-FT' / f'seed_{seed}' / 'predictions.tsv' for seed in config('disease_classification')['seeds']]

def prepare(args):
    missing = [str(p) for p in sources(args) if not p.is_file()]
    if missing:
        raise FileNotFoundError('run all classification seeds first: ' + ', '.join(missing))

def run(args):
    frame = pd.concat([table(path) for path in sources(args)], ignore_index=True)
    if 'method' not in frame:
        frame['method'] = 'GutMIM-FT'
    selection = table(TASK / 'inputs/burden_samples.tsv').set_index('sample_id').burden.astype(int)
    axis = set(config('disease_classification')['labels'])
    rows = []
    frame = frame.loc[frame.sample_id.isin(selection.index)]
    for ((method, seed, sample), part) in frame.groupby(['method', 'seed', 'sample_id']):
        if len(part) != len(axis) or set(part.label) != axis:
            raise ValueError('incomplete or duplicate label axis')
        truth = part.y_true.astype(int).to_numpy()
        pred = part.prediction.astype(int).to_numpy()
        if not np.isin(truth, [0, 1]).all() or not np.isin(pred, [0, 1]).all():
            raise ValueError('binary labels required')
        if int(truth.sum()) != selection[sample]:
            raise ValueError('burden differs from fixed selection')
        tp = int(((truth == 1) & (pred == 1)).sum())
        fp = int(((truth == 0) & (pred == 1)).sum())
        fn = int(((truth == 1) & (pred == 0)).sum())
        rows.append(dict(method=method, seed=int(seed), sample_id=sample, burden=selection[sample], precision=tp / (tp + fp) if tp + fp else 0.0, recall=tp / (tp + fn), f1=2 * tp / (2 * tp + fp + fn)))
    result = pd.DataFrame(rows)
    expected = set(config('disease_classification')['seeds'])
    for (method, part) in result.groupby('method'):
        if set(part.sample_id) != set(selection.index) or any((set(p.seed) != expected for (_, p) in part.groupby('sample_id'))):
            raise ValueError('burden requires every selected sample across all paper seeds')
    save_table(output_root('disease_classification') / 'burden/sample_metrics.tsv', result)

def summarize(args):
    out = output_root('disease_classification') / 'burden'
    frame = pd.read_csv(out / 'sample_metrics.tsv', sep='\t')
    samples = frame.groupby(['method', 'sample_id', 'burden'], as_index=False)[['precision', 'recall', 'f1']].mean()
    rows = []
    for ((method, burden), part) in samples.groupby(['method', 'burden']):
        for metric in ('precision', 'recall', 'f1'):
            values = part[metric].to_numpy()
            mean = float(values.mean())
            se = float(values.std(ddof=1) / np.sqrt(len(values)))
            rows.append(dict(method=method, burden=burden, metric=metric, mean=mean, ci_low=max(0, mean - 1.96 * se), ci_high=min(1, mean + 1.96 * se), n_samples=len(values)))
    save_table(out / 'burden_summary.tsv', rows)
