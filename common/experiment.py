from __future__ import annotations
import copy,json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import GroupShuffleSplit
from common.io import source_root,task_root
from common.model import load_task_context,new_task_model,collate_task_records,pooled_hidden

def settings(name,args):
    path=Path(args.config).resolve() if getattr(args,'config',None) else task_root(name)/'config.json'
    cfg=json.loads(path.read_text())
    cfg['seed']=int(args.seed if args.seed is not None else cfg.get('seed',42))
    cfg['mode']=getattr(args,'mode',None) or cfg['default_mode']
    if cfg['mode'] not in cfg['modes']: raise ValueError('unsupported mode: '+cfg['mode'])
    for key in ('device','epochs','batch_size','learning_rate'):
        if getattr(args,key,None) is not None: cfg[key]=getattr(args,key)
    return cfg

def location(name,cfg):
    return task_root(name)/'outputs'/cfg['mode']/f"seed_{cfg['seed']}"

def context(cfg):
    return load_task_context(source_root(),cfg.get('model_contract','downstream/robust_representations/model_contract.json'))

def resource(value):
    path=Path(value)
    return path if path.is_absolute() else source_root()/path

def table(path):
    return pd.read_csv(path,sep='\t' if str(path).endswith('.tsv') else ',',dtype=str,keep_default_na=False)

def save_table(path,frame):
    path.parent.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(frame).to_csv(path,sep='\t',index=False)

def partitions(groups,seed):
    groups=np.asarray(groups,dtype=str)
    if len(set(groups))<5: raise ValueError('need at least five independent groups')
    fitval,test=next(GroupShuffleSplit(n_splits=1,test_size=.2,random_state=seed).split(groups,groups=groups))
    fit,val=next(GroupShuffleSplit(n_splits=1,test_size=.25,random_state=seed).split(fitval,groups=groups[fitval]))
    result={'fit':fitval[fit].tolist(),'validation':fitval[val].tolist(),'test':test.tolist()}
    check_partitions(result,groups)
    return result

def check_partitions(split,groups):
    names=('fit','validation','test')
    flat=[int(i) for key in names for i in split[key]]
    if len(flat)!=len(set(flat)) or not flat or min(flat)<0 or max(flat)>=len(groups):
        raise ValueError('invalid or overlapping split indices')
    for i,a in enumerate(names):
        if not split[a]: raise ValueError('empty partition: '+a)
        for b in names[i+1:]:
            if {str(groups[j]) for j in split[a]} & {str(groups[j]) for j in split[b]}:
                raise ValueError('group leakage between '+a+' and '+b)

def validate_bundle(data):
    ids=list(map(str,data['sample_ids']))
    if not ids or len(set(ids))!=len(ids): raise ValueError('sample identities must be unique')
    if len(data['groups'])!=len(ids): raise ValueError('group axis differs')
    for key in ('y','membership','baseline','donor_abundance','time'):
        if key in data and (len(data[key])!=len(ids) or not np.isfinite(np.asarray(data[key],dtype=float)).all()):
            raise ValueError('invalid sample-aligned array: '+key)
    if 'row_records' in data:
        for indices in data['row_records']:
            if len(indices)!=len(ids) or min(indices)<0 or max(indices)>=len(data['records']):
                raise ValueError('record index axis differs')
    elif len(data['records'])!=len(ids): raise ValueError('record axis differs')
    if 'split' in data: check_partitions(data['split'],data['groups'])

def prepare(name,args,loader):
    cfg=settings(name,args)
    if cfg.get('input_bundle'):
        data=torch.load(resource(cfg['input_bundle']),map_location='cpu',weights_only=False)
    else: data=loader(cfg,context(cfg))
    validate_bundle(data)
    out=location(name,cfg);out.mkdir(parents=True,exist_ok=True)
    torch.save(data,out/'prepared.pt')
    print(name+' prepared samples='+str(len(data['sample_ids'])),flush=True)

def inputs(data,indices,model,device,cfg,slot=0):
    selected=np.asarray(data.get('row_records',[list(range(len(data['sample_ids'])))])[slot])[indices]
    batch=collate_task_records(data['records'],selected,int(cfg.get('max_len',512)))
    return {k:v.to(device) for k,v in batch.items()}

def hidden(data,indices,model,device,cfg,slot=0):
    return pooled_hidden(model,inputs(data,indices,model,device,cfg,slot))

def array(data,key,indices,device,dtype=torch.float32):
    return torch.as_tensor(np.asarray(data[key])[indices],dtype=dtype,device=device)

def fit(name,args,make_head,forward,loss):
    cfg=settings(name,args);out=location(name,cfg)
    data=torch.load(out/'prepared.pt',map_location='cpu',weights_only=False);validate_bundle(data)
    split=data.get('split') or partitions(data['groups'],cfg['seed'])
    check_partitions(split,data['groups'])
    ctx=context(cfg)
    device=torch.device(('cuda' if torch.cuda.is_available() else 'cpu') if cfg['device']=='auto' else cfg['device'])
    model,_=new_task_model(ctx,device,seed=cfg['seed'])
    head=make_head(ctx,data,cfg).to(device)
    params=[p for p in list(model.parameters())+list(head.parameters()) if p.requires_grad]
    optimizer=torch.optim.AdamW(params,lr=cfg['learning_rate'],weight_decay=cfg['weight_decay'])
    rng=np.random.default_rng(cfg['seed']);batch_size=int(cfg['batch_size'])
    if batch_size<1 or int(cfg['epochs'])<1: raise ValueError('epochs and batch_size must be positive')
    best=None;best_loss=float('inf');history=[]
    for epoch in range(int(cfg['epochs'])):
        model.train();head.train();train_loss=[]
        order=rng.permutation(split['fit'])
        for start in range(0,len(order),batch_size):
            ix=order[start:start+batch_size]
            prediction=forward(model,head,data,ix,device,cfg)
            value=loss(prediction,data,ix,device,cfg)
            if not torch.isfinite(value): raise ValueError('nonfinite training loss')
            optimizer.zero_grad(set_to_none=True);value.backward()
            torch.nn.utils.clip_grad_norm_(params,1.0);optimizer.step();train_loss.append(float(value.detach()))
        model.eval();head.eval();validation=[]
        with torch.no_grad():
            for start in range(0,len(split['validation']),batch_size):
                ix=np.asarray(split['validation'][start:start+batch_size])
                value=loss(forward(model,head,data,ix,device,cfg),data,ix,device,cfg)
                validation.extend([float(value)]*len(ix))
        score=float(np.mean(validation))
        if not np.isfinite(score): raise ValueError('nonfinite validation loss')
        history.append(dict(epoch=epoch+1,train_loss=float(np.mean(train_loss)),validation_loss=score))
        if score<best_loss:
            best_loss=score
            selected={k:v.detach().cpu().clone() for k,v in model.state_dict().items() if k.startswith('fusion.') or 'lora_' in k}
            best={'adapter':selected,'head':copy.deepcopy(head.cpu().state_dict())}
            head.to(device)
    artifact={**best,'split':split,'settings':cfg,'base_checkpoint_sha256':ctx['model_asset_sha256']}
    torch.save(artifact,out/'model.pt')
    save_table(out/'training.tsv',history)
    # Restore serialized state before producing held-out predictions.
    restored=torch.load(out/'model.pt',map_location='cpu',weights_only=False)
    model.load_state_dict(restored['adapter'],strict=False);head.load_state_dict(restored['head']);head.to(device)
    model.eval();head.eval();predictions=[];axes=[]
    with torch.no_grad():
        for phase in ('validation','test'):
            for start in range(0,len(split[phase]),batch_size):
                ix=np.asarray(split[phase][start:start+batch_size])
                values=forward(model,head,data,ix,device,cfg)
                if isinstance(values,tuple): values=values[0]
                if not torch.isfinite(values).all(): raise ValueError('nonfinite prediction')
                predictions.append(values.cpu().numpy());axes.extend((int(i),phase) for i in ix)
    values=np.concatenate(predictions)
    np.savez_compressed(out/'predictions.npz',values=values,indices=np.asarray([i for i,p in axes]),phase=np.asarray([p for i,p in axes]))
    save_table(out/'prediction_index.tsv',[dict(sample_id=data['sample_ids'][i],group=data['groups'][i],phase=p) for i,p in axes])
    print(name+' fitted/restored/predicted',flush=True)

def regression_summary(name,args,composition=False):
    from sklearn.metrics import mean_absolute_error,mean_squared_error
    cfg=settings(name,args);out=location(name,cfg);data=torch.load(out/'prepared.pt',map_location='cpu',weights_only=False)
    with np.load(out/'predictions.npz') as bundle:
        keep=bundle['phase']=='test';ix=bundle['indices'][keep];pred=bundle['values'][keep]
    truth=np.asarray(data['y'])[ix]
    metrics=[dict(metric='MAE',value=float(mean_absolute_error(truth,pred))),dict(metric='MSE',value=float(mean_squared_error(truth,pred)))]
    if composition:
        if not np.allclose(pred.sum(axis=1),1,atol=1e-5) or np.any(pred<0): raise ValueError('invalid predicted composition')
        metrics.append(dict(metric='Bray-Curtis',value=float(np.mean(np.abs(truth-pred).sum(axis=1)/(truth+pred).sum(axis=1)))))
    save_table(out/'metrics.tsv',metrics)
    names=data.get('target_names',[str(i) for i in range(pred.shape[1])])
    save_table(out/'predictions.tsv',[dict(sample_id=data['sample_ids'][int(i)],target=names[j],observed=float(truth[n,j]),predicted=float(pred[n,j])) for n,i in enumerate(ix) for j in range(pred.shape[1])])


def restore(name,args):
    cfg=settings(name,args);out=location(name,cfg);data=torch.load(out/'prepared.pt',map_location='cpu',weights_only=False)
    state=torch.load(out/'model.pt',map_location='cpu',weights_only=False);ctx=context(cfg)
    if state['base_checkpoint_sha256']!=ctx['model_asset_sha256']: raise ValueError('base checkpoint differs from fitted model')
    device=torch.device(('cuda' if torch.cuda.is_available() else 'cpu') if cfg['device']=='auto' else cfg['device'])
    model,_=new_task_model(ctx,device,seed=cfg['seed']);model.load_state_dict(state['adapter'],strict=False);model.eval()
    return cfg,out,data,state,ctx,model,device

def reuse(name,args,source_mode):
    import shutil
    cfg=settings(name,args);out=location(name,cfg);base=location(name,{**cfg,'mode':source_mode})
    if not (base/'model.pt').is_file(): raise FileNotFoundError('run '+source_mode+' before '+cfg['mode'])
    current=torch.load(out/'prepared.pt',map_location='cpu',weights_only=False)
    original=torch.load(base/'prepared.pt',map_location='cpu',weights_only=False)
    if current['sample_ids']!=original['sample_ids'] or not np.array_equal(current['y'],original['y']):
        raise ValueError('analysis inputs differ from fitted inputs')
    for name in ('prepared.pt','model.pt','predictions.npz','prediction_index.tsv'):
        shutil.copy2(base/name,out/name)
