import numpy as np
import torch
from sklearn.model_selection import GroupKFold
from common import experiment as ex
from common.cohorts import metabolites
from common.model import collate_task_records, new_task_model
from tasks.metabolite_prediction._impl.fit import fit_predict
from tasks.metabolite_prediction._impl.association import associations
NAME='metabolite_prediction'
def prepare(args): ex.prepare(NAME,args,metabolites)
def run(args):
    cfg=ex.settings(NAME,args);out=ex.location(NAME,cfg)
    if cfg['mode']=='associations':
        ex.reuse(NAME,args,'regression');return
    data=torch.load(out/'prepared.pt',map_location='cpu',weights_only=False)
    ctx=ex.context(cfg);device=ex.device(cfg);target=np.asarray(data['y'])
    prediction=np.full(target.shape,np.nan);folds=[]
    for fold,(train,test) in enumerate(GroupKFold(n_splits=5).split(target,groups=data['groups'])):
        if set(np.asarray(data['groups'])[train]) & set(np.asarray(data['groups'])[test]):
            raise ValueError('subject leakage in PRISM fold')
        values,_=fit_predict(data['records'],target,train,test,ctx,'pretrained',device,cfg,
            cfg['seed']+fold,encoder_output=out/'models'/f'fold_{fold}.pt',
            heldout_samples=[data['sample_ids'][i] for i in test])
        prediction[test]=values
        folds.extend(dict(sample_id=data['sample_ids'][i],fold=fold) for i in test)
    if not np.isfinite(prediction).all():raise ValueError('incomplete OOF predictions')
    np.savez_compressed(out/'predictions.npz',values=prediction,indices=np.arange(len(target)),phase=np.repeat('test',len(target)))
    ex.save_table(out/'folds.tsv',folds)
    # A small index, rather than a second set of copied checkpoints.
    torch.save({'base_checkpoint_sha256':ctx['model_asset_sha256'],'folds':5},out/'model.pt')
def summarize(args):
    cfg=ex.settings(NAME,args)
    if cfg['mode']=='regression':ex.regression_summary(NAME,args);return
    out=ex.location(NAME,cfg);base=ex.location(NAME,{**cfg,'mode':'regression'})
    data=torch.load(out/'prepared.pt',map_location='cpu',weights_only=False);ctx=ex.context(cfg)
    state=torch.load(base/'models'/f"fold_{cfg['association_fold']}.pt",map_location='cpu',weights_only=False)
    if state['asset_fingerprints']!=ctx['contract']['asset_fingerprints']:raise ValueError('encoder assets differ')
    selected=[data['sample_ids'].index(s) for s in state['heldout_sample_ids']]
    model,_=new_task_model(ctx,ex.device(cfg),seed=cfg['seed']+cfg['association_fold'])
    missing,unexpected=model.load_state_dict(state['model_state_dict'],strict=False)
    if unexpected or any(not k.startswith(('mtm.','mvm.')) for k in missing):raise ValueError('incomplete encoder')
    model.eval();device=next(model.parameters()).device;vectors={};ablated={};members={}
    with torch.inference_mode():
        for index in selected:
            batch={k:v.to(device) for k,v in collate_task_records(data['records'],[index],cfg['max_len']).items()}
            full=model(batch)['hidden_states'][0].cpu().numpy()
            no_co=model(batch,active_branches=('taxonomy','abundance'))['hidden_states'][0].cpu().numpy()
            for pos,key in enumerate(data['records'][index]['data_taxon_keys']):
                if key not in data['genus_paths']:continue
                vectors.setdefault(key,[]).append(full[pos]);ablated.setdefault(key,[]).append(no_co[pos]);members.setdefault(key,[]).append(index)
    rows=[];sensitivity=[];y=np.asarray(data['y'])
    for key,path in sorted(data['genus_paths'].items()):
        ix=members.get(key,[]);n=len(ix)
        scores=associations(np.asarray(vectors[key]),y[ix]) if n>=cfg['min_association_samples'] else np.full(y.shape[1],np.nan)
        no_co=associations(np.asarray(ablated[key]),y[ix]) if n>=cfg['min_association_samples'] else np.full(y.shape[1],np.nan)
        for name,value,other in zip(data['target_names'],scores,no_co,strict=True):
            rows.append(dict(taxon=path,metabolite=name,distance_correlation_squared_unbiased=value,n_samples=n))
            sensitivity.append(dict(taxon=path,metabolite=name,full_score=value,no_cooccurrence_score=other,delta_full_minus_no_cooccurrence=value-other))
    ex.save_table(out/'associations.tsv',rows);ex.save_table(out/'branch_sensitivity.tsv',sensitivity)
    ex.save_table(out/'metrics.tsv',[dict(metric='heldout_samples',value=len(selected)),dict(metric='genera',value=len(data['genus_paths']))])
