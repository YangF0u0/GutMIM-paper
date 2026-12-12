import torch
from common import experiment as ex
from common.cohorts import metabolites
def prepare(args): ex.prepare('metabolite_prediction',args,metabolites)
def make_head(ctx,data,cfg): return torch.nn.Linear(ctx['config'].d_model,len(data['target_names']))
def forward(model,head,data,ix,device,cfg): return head(ex.hidden(data,ix,model,device,cfg))
def loss(pred,data,ix,device,cfg): return torch.nn.functional.mse_loss(pred,ex.array(data,'y',ix,device))
def run(args):
    cfg=ex.settings('metabolite_prediction',args)
    if cfg['mode']!='regression': ex.reuse('metabolite_prediction',args,'regression')
    else: ex.fit('metabolite_prediction',args,make_head,forward,loss)
def summarize(args):
    ex.regression_summary('metabolite_prediction',args)
    if ex.settings('metabolite_prediction',args)['mode']=='associations': summarize_associations(args)


def summarize_associations(args):
    import numpy as np
    from collections import defaultdict
    from tasks.metabolite_prediction._impl.associations import associations
    cfg,out,data,state,ctx,model,device=ex.restore('metabolite_prediction',args)
    catalog=defaultdict(list)
    with torch.no_grad():
        for i in state['split']['test']:
            batch=ex.inputs(data,np.asarray([i]),model,device,cfg);values=model(batch)['hidden_states'][0].cpu().numpy()
            for position,key in enumerate(data['records'][i]['data_taxon_keys']): catalog[str(key)].append((i,values[position]))
    rows=[]
    for key,items in sorted(catalog.items())[:cfg['analysis_taxa']]:
        if len(items)<4: continue
        indices=np.asarray([i for i,x in items]);vectors=np.stack([x for i,x in items]);scores=associations(vectors,np.asarray(data['y'])[indices])
        for target,score in zip(data['target_names'],scores):
            if np.isfinite(score): rows.append(dict(taxon_key=key,target=target,distance_correlation_squared_unbiased=float(score),samples=len(items)))
    if not rows: raise ValueError('association analysis needs variable targets and at least four held-out occurrences')
    ex.save_table(out/'associations.tsv',rows)
