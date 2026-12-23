import numpy as np
import torch
from torch.nn import functional as F
from common import experiment as ex
from common.cohorts import fmt
from common.model import new_task_model,collate_task_records,pooled_hidden,encode_taxonomy_table
from common.reconstruction import masked_log_reconstruction
from common.interaction_response import relative_share_response
from tasks.fmt_reassembly._impl.head import DualHead
from tasks.fmt_reassembly._impl.removal import remove_source
NAME='fmt_reassembly'
def prepare(args):ex.prepare(NAME,args,fmt)
def make_head(ctx,data,cfg):return DualHead(ctx['config'].d_model,len(data['target_names']))
def forward(model,head,data,ix,device,cfg):
    return head(ex.hidden(data,ix,model,device,cfg,0),ex.hidden(data,ix,model,device,cfg,1),
        ex.array(data,'baseline',ix,device),ex.array(data,'donor_abundance',ix,device),ex.array(data,'time',ix,device,torch.long))
def run(args):
    cfg=ex.settings(NAME,args);out=ex.location(NAME,cfg)
    if cfg['mode']!='prediction':
        base=ex.location(NAME,{**cfg,'mode':'prediction'})
        if not (base/'model.pt').is_file():raise FileNotFoundError('run prediction first')
        return
    data=torch.load(out/'prepared.pt',map_location='cpu',weights_only=False);ctx=ex.context(cfg);device=ex.device(cfg)
    teacher,_=new_task_model(ctx,device);teacher.eval()
    for parameter in teacher.parameters():parameter.requires_grad_(False)
    # Targets are used solely as training labels. Encoder inputs remain baseline and matched donor.
    labels=[]
    with torch.inference_mode():
        for start in range(0,len(data['sample_ids']),cfg['batch_size']):
            ix=np.arange(start,min(start+cfg['batch_size'],len(data['sample_ids'])))
            labels.append(ex.hidden(data,ix,teacher,device,cfg,2).cpu().numpy())
    labels=np.concatenate(labels);del teacher
    groups=np.asarray(data['groups'],dtype=str);batches=sorted(set(groups),key=lambda v:int(v) if v.isdigit() else v)
    prediction=np.full(np.asarray(data['y']).shape,np.nan);embedding_error=np.full(len(groups),np.nan);fold_rows=[]
    for fold,batch in enumerate(batches):
        train=np.flatnonzero(groups!=batch);test=np.flatnonzero(groups==batch)
        if not len(train) or not len(test):raise ValueError('empty FMT treatment batch fold')
        if set(groups[train]) & set(groups[test]):raise ValueError('treatment batch leakage')
        if set(np.asarray(data['time'])[train])!=set(range(len(cfg['timepoints']))):raise ValueError('training fold lacks a follow-up week')
        model,_=new_task_model(ctx,device,seed=cfg['seed']+fold);head=make_head(ctx,data,cfg).to(device)
        params=[p for p in list(model.parameters())+list(head.parameters()) if p.requires_grad]
        optimizer=torch.optim.AdamW(params,lr=cfg['learning_rate'],weight_decay=cfg['weight_decay'])
        scale=np.maximum(np.mean(labels[train]**2,axis=0),1e-4).astype(np.float32)
        scale_tensor=torch.as_tensor(scale,device=device);rng=np.random.default_rng(cfg['seed']+fold)
        for epoch in range(cfg['epochs']):
            model.train();head.train();order=rng.permutation(train)
            for start in range(0,len(order),cfg['batch_size']):
                ix=order[start:start+cfg['batch_size']];logits,embedding=forward(model,head,data,ix,device,cfg)
                target=ex.array(data,'y',ix,device);truth=torch.as_tensor(labels[ix],device=device)
                loss=F.kl_div(F.log_softmax(logits,dim=-1),target,reduction='batchmean')+(((embedding-truth)**2)/scale_tensor).mean()
                optimizer.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(list(model.parameters())+list(head.parameters()),1);optimizer.step()
        model.eval();head.eval()
        state=dict(adapter={k:v.detach().cpu() for k,v in model.state_dict().items()},
            head=head.state_dict(),held_out_batch=batch,training_batches=[b for b in batches if b!=batch],
            target_names=data['target_names'],base_checkpoint_sha256=ctx['model_asset_sha256'],embedding_scale=scale)
        (out/'models').mkdir(exist_ok=True);torch.save(state,out/'models'/f'batch_{batch}.pt')
        with torch.no_grad():
            for start in range(0,len(test),cfg['batch_size']):
                ix=test[start:start+cfg['batch_size']];logits,embedding=forward(model,head,data,ix,device,cfg)
                prediction[ix]=torch.softmax(logits,dim=-1).cpu().numpy()
                embedding_error[ix]=np.mean((embedding.cpu().numpy()-labels[ix])**2/scale,axis=1)
        fold_rows.extend(dict(sample_id=data['sample_ids'][i],treatment_batch=batch) for i in test)
    if not np.isfinite(prediction).all():raise ValueError('incomplete leave-batch-out predictions')
    np.savez_compressed(out/'predictions.npz',values=prediction,indices=np.arange(len(groups)),phase=np.repeat('test',len(groups)))
    ex.save_table(out/'embedding_metrics.tsv',[dict(sample_id=s,scaled_embedding_mse=float(e)) for s,e in zip(data['sample_ids'],embedding_error)])
    ex.save_table(out/'folds.tsv',fold_rows);torch.save({'base_checkpoint_sha256':ctx['model_asset_sha256']},out/'model.pt')
def summarize(args):
    cfg=ex.settings(NAME,args)
    if cfg['mode']=='prediction':ex.regression_summary(NAME,args,composition=True);return
    base=ex.location(NAME,{**cfg,'mode':'prediction'});out=ex.location(NAME,cfg)
    data=torch.load(base/'prepared.pt',map_location='cpu',weights_only=False);ctx=ex.context(cfg);device=ex.device(cfg)
    people=[r for r in data['rows'] if r['participant_id']==cfg['case_participant']]
    if not people or len({r['group'] for r in people})!=1 or len({r['donor_id'] for r in people})!=1:raise ValueError('case has inconsistent fold or donor')
    first=people[0];batch=first['group'];state=torch.load(base/'models'/f'batch_{batch}.pt',map_location='cpu',weights_only=False)
    if state['held_out_batch']!=batch or batch in state['training_batches'] or state['base_checkpoint_sha256']!=ctx['model_asset_sha256'] or state['target_names']!=data['target_names']:raise ValueError('case model mismatch')
    model,_=new_task_model(ctx,device);model.load_state_dict(state['adapter'],strict=False);model.eval()
    paths=data['target_names'];from tasks.fmt_reassembly._impl.data import silva_path
    features=[silva_path(p) for p in paths];record_index={s:i for i,s in enumerate(data['record_ids'])}
    if cfg['mode']=='network':
        follow=next((r for r in people if cfg['timepoints'][r['time']]=='Week 26'),None)
        if follow is None:raise ValueError('case lacks week 26')
        states=[('donor_pool',first['donor_id']),('recipient_baseline',first['baseline_id']),('recipient_followup',follow['sample_id'])]
        edges=[];reconstructions=[]
        for label,sample in states:
            original=data['raw_values'][record_index[sample]];record=data['records'][record_index[sample]]
            full,logs=masked_log_reconstruction(model,record,device);keys=record['data_taxon_keys']
            paths_by_key={}
            for i,path in enumerate(features):
                resolution=ctx['resolver'].resolve_text(path,source='SILVA',feature_key=f'GutBugs:feature:{i}')
                if resolution.data_trusted_depth==6:
                    key=str(resolution.data_taxon_key)
                    if key in paths_by_key and paths_by_key[key]!=i:raise ValueError('ambiguous genus token')
                    paths_by_key[key]=i
            for pos,key in enumerate(keys):
                if key in paths_by_key:reconstructions.append(dict(state=label,sample_id=sample,taxon=features[paths_by_key[key]],observed=float(original[paths_by_key[key]]),reconstructed=float(full[key])))
            for source_key in keys:
                if source_key not in paths_by_key:continue
                source=paths_by_key[source_key];removed=remove_source(original,source)
                retained_records,_=encode_taxonomy_table([sample+'::retained'],features,removed[None,:],'GutBugs',ctx,max_len=cfg['max_len'])
                if set(retained_records[0]['data_taxon_keys'])!=set(keys)-{source_key}:raise ValueError('removal changed unrelated tokens')
                retained,_=masked_log_reconstruction(model,retained_records[0],device)
                for target_key in keys:
                    if target_key==source_key or target_key not in paths_by_key:continue
                    target=paths_by_key[target_key]
                    if paths[source].split('.')[-1] not in cfg['focal_genera'] and paths[target].split('.')[-1] not in cfg['focal_genera']:continue
                    u,v,response,issue=relative_share_response(full,retained,target_key,[key for key in keys if key!=source_key])
                    if issue:raise ValueError(issue)
                    edges.append(dict(state=label,sample_id=sample,source=features[source],target=features[target],response=response))
        ex.save_table(out/'network.tsv',edges);ex.save_table(out/'reconstruction.tsv',reconstructions)
        ex.save_table(out/'metrics.tsv',[dict(metric='states',value=3),dict(metric='directed_edges',value=len(edges))])
    else:
        from tasks.keystoneness._impl.attention import PerformerAttentionCollector,member_importance
        from tasks.keystoneness._impl.metrics import components_from_named_gates
        rows=[];selected=[(0,first['baseline_id'])]+[(int(cfg['timepoints'][r['time']].split()[-1]),r['sample_id']) for r in people if cfg['timepoints'][r['time']] in ('Week 6','Week 26')]
        if {week for week,_ in selected}!={0,6,26}:raise ValueError('attention requires baseline, week 6 and week 26')
        with torch.inference_mode(),PerformerAttentionCollector(model) as collector:
            for week,sample in selected:
                rec=data['records'][record_index[sample]];batch_inputs={k:v.to(device) for k,v in collate_task_records([rec],[0],cfg['max_len']).items()}
                collector.matrices.clear();output=model(batch_inputs);valid=batch_inputs['input_mask'].bool() & batch_inputs['token_ids'].ne(0)
                k=member_importance(collector.matrices,batch_inputs['input_mask'],batch_inputs['token_ids']).cpu().numpy();gates=output['gate_weights'].cpu().numpy();branches=tuple(model.fusion.branch_names)
                components=components_from_named_gates(k,gates,branches,valid.cpu().numpy())
                key_pos={key:i for i,key in enumerate(rec['data_taxon_keys'])}
                for genus in cfg['focal_genera']:
                    positions=[i for i,p in enumerate(paths) if p.split('.')[-1]==genus]
                    if len(positions)!=1:raise ValueError('ambiguous focal genus')
                    i=positions[0];key=str(ctx['resolver'].resolve_text(features[i],source='SILVA',feature_key=f'GutBugs:feature:{i}').data_taxon_key);pos=key_pos.get(key)
                    rows.append(dict(sample_id=sample,week=week,genus=genus,K=np.nan if pos is None else float(k[0,pos]),**{f'C_{branch}':np.nan if pos is None else float(components[branch][0,pos]) for branch in branches}))
        ex.save_table(out/'attention.tsv',rows);ex.save_table(out/'metrics.tsv',[dict(metric='genus_states',value=len(rows))])
