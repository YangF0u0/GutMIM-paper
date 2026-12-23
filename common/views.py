from __future__ import annotations
import copy,json
from pathlib import Path
import numpy as np
import torch
from common.model import collate_task_records,pooled_hidden
from common.tokens import encode_sample
def read_jsonl(path):
    with Path(path).open(encoding='utf-8') as stream:
        return [json.loads(line) for line in stream if line.strip()]
def encode_view(view,context,max_len):
    rows=copy.deepcopy(view['rows']);vocabulary=context['vocabulary']
    for row in rows:
        key=str(row['data_taxon_key'])
        if int(row['data_taxon_id'])!=vocabulary.data_taxon_id_by_key.get(key,0) or int(row['data_residual_id'])!=vocabulary.residual_id(key):
            raise ValueError('prepared identity differs from the supplied vocabulary; regenerate the cohort input')
        row['task_node_id']=vocabulary.task_node_id(key)
    return encode_sample(rows,vocabulary,context['cooccurrence_map'],context['cooccurrence_available'],max_len)
def infer_views(model,views,context,cfg):
    records=[encode_view(v,context,cfg['max_len']) for v in views]
    ids=[v['view_id'] for v in views]
    if len(ids)!=len(set(ids)):raise ValueError('duplicate view identity')
    device=next(model.parameters()).device;values=[]
    with torch.inference_mode():
        for start in range(0,len(records),cfg['batch_size']):
            batch={k:v.to(device) for k,v in collate_task_records(records,range(start,min(start+cfg['batch_size'],len(records))),cfg['max_len']).items()}
            values.extend(pooled_hidden(model,batch).cpu().numpy())
    if not np.isfinite(values).all():raise ValueError('nonfinite representation')
    return dict(zip(ids,values))
def cosine_similarity(a,b):
    denominator=np.linalg.norm(a)*np.linalg.norm(b)
    if denominator<=0:raise ValueError('zero representation')
    return float(np.dot(a,b)/denominator)
