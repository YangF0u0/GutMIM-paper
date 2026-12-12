import numpy as np
import pandas as pd
import torch
from common import experiment as ex
from common.cohorts import temporal
from model.community_ecology.heads import TemporalProjectionHead
def prepare(args): ex.prepare('temporal_dynamics',args,temporal)
def make_head(ctx,data,cfg): return TemporalProjectionHead(ctx['config'].d_model,32,len(data['stage_names']),len(data['phenotype_names']))
def forward(model,head,data,ix,device,cfg):
    values=head(ex.hidden(data,ix,model,device,cfg))
    return torch.cat([values['age_months'][:,None],values['stage_logits'],values['phenotype_logits']],dim=1)
def loss(pred,data,ix,device,cfg):
    y=ex.array(data,'y',ix,device);n=len(data['stage_names'])
    age=torch.nn.functional.mse_loss(pred[:,0]/cfg['age_scale'],y[:,0]/cfg['age_scale'])
    stage=torch.nn.functional.cross_entropy(pred[:,1:n+1],y[:,1].long())
    phenotype=torch.nn.functional.cross_entropy(pred[:,n+1:],y[:,2].long())
    return stage if cfg['mode'] in ('stage','transition') else age+phenotype
def run(args): ex.fit('temporal_dynamics',args,make_head,forward,loss)
def summarize(args):
    from sklearn.metrics import accuracy_score,mean_absolute_error
    cfg=ex.settings('temporal_dynamics',args);out=ex.location('temporal_dynamics',cfg);data=torch.load(out/'prepared.pt',weights_only=False)
    with np.load(out/'predictions.npz') as b:
        keep=b['phase']=='test';ix=b['indices'][keep];p=b['values'][keep]
    y=np.asarray(data['y'])[ix];n=len(data['stage_names']);rows=[]
    if cfg['mode']=='development':
        metrics=[dict(metric='age_MAE',value=float(mean_absolute_error(y[:,0],p[:,0]))),dict(metric='phenotype_accuracy',value=float(accuracy_score(y[:,2],p[:,n+1:].argmax(axis=1))))]
    else: metrics=[dict(metric='stage_accuracy',value=float(accuracy_score(y[:,1],p[:,1:n+1].argmax(axis=1))))]
    for j,i in enumerate(ix): rows.append(dict(sample_id=data['sample_ids'][i],subject_id=data['groups'][i],age_months=y[j,0],predicted_age=p[j,0],stage=int(y[j,1]),predicted_stage=int(p[j,1:n+1].argmax()),phenotype=int(y[j,2]),predicted_phenotype=int(p[j,n+1:].argmax())))
    ex.save_table(out/'metrics.tsv',metrics);ex.save_table(out/'predictions.tsv',rows)
    if cfg['mode']=='transition':
        frame=pd.DataFrame(rows);pairs=[]
        for subject,part in frame.groupby('subject_id'):
            part=part.sort_values(['age_months','sample_id']);values=part.to_dict('records')
            for a,b in zip(values,values[1:]): pairs.append(dict(subject_id=subject,from_sample=a['sample_id'],to_sample=b['sample_id'],observed_change=int(a['stage']!=b['stage']),predicted_change=int(a['predicted_stage']!=b['predicted_stage'])))
        if not pairs: raise ValueError('transition mode needs repeated visits in held-out subjects')
        ex.save_table(out/'transitions.tsv',pairs)
