from pathlib import Path
import numpy as np
import pandas as pd
from common.io import task_root
from common.experiment import table,save_table
def source(args):
    return Path(args.input) if args.input else task_root('disease_classification')/'outputs/models/multilabel/GutMIM-FT'/f"seed_{args.seed or 42}"/'predictions.tsv'
def prepare(args):
    if not source(args).is_file(): raise FileNotFoundError('run multilabel classification first, or supply --input PREDICTIONS')
def run(args):
    frame=table(source(args));rows=[];axis=set(frame.label)
    for (seed,sample),part in frame.groupby(['seed','sample_id']):
        if len(part)!=len(axis) or set(part.label)!=axis: raise ValueError('incomplete or duplicate label axis')
        truth=part.y_true.astype(int).to_numpy();pred=part.prediction.astype(int).to_numpy()
        if not np.isin(truth,[0,1]).all() or not np.isin(pred,[0,1]).all(): raise ValueError('labels must be binary')
        tp=int(((truth==1)&(pred==1)).sum());fp=int(((truth==0)&(pred==1)).sum());fn=int(((truth==1)&(pred==0)).sum())
        rows.append(dict(seed=int(seed),sample_id=sample,burden=int(truth.sum()),precision=tp/(tp+fp) if tp+fp else float(not truth.any()),recall=tp/(tp+fn) if tp+fn else np.nan,f1=2*tp/(2*tp+fp+fn) if tp+fn else np.nan,empty_set_correct=int(not pred.any()) if not truth.any() else np.nan))
    out=task_root('disease_classification')/'outputs/burden';save_table(out/'sample_metrics.tsv',rows)
def summarize(args):
    out=task_root('disease_classification')/'outputs/burden';frame=pd.read_csv(out/'sample_metrics.tsv',sep='\t')
    result=frame.groupby(['seed','burden'],as_index=False).agg(samples=('sample_id','nunique'),precision=('precision','mean'),recall=('recall','mean'),f1=('f1','mean'),empty_set_correct=('empty_set_correct','mean'))
    save_table(out/'burden_summary.tsv',result)
