import numpy as np
import torch
from common import experiment as ex
from common.cohorts import community
from common.model import encode_taxonomy_table,new_task_model
from model.community_ecology.heads import MembershipCompositionHead
def prepare(args): ex.prepare('community_reconstruction',args,community)
def make_head(ctx,data,cfg): return MembershipCompositionHead(ctx['config'].d_model,len(data['target_names']),optimized=True)
def forward(model,head,data,ix,device,cfg): return head(ex.hidden(data,ix,model,device,cfg),ex.array(data,'membership',ix,device))
def loss(pred,data,ix,device,cfg): return torch.nn.functional.kl_div(pred.clamp_min(1e-12).log(),ex.array(data,'y',ix,device),reduction='batchmean')
def run(args):
    cfg=ex.settings('community_reconstruction',args)
    if cfg['mode']!='composition': ex.reuse('community_reconstruction',args,'composition')
    else: ex.fit('community_reconstruction',args,make_head,forward,loss)
def summarize(args):
    ex.regression_summary('community_reconstruction',args,composition=True)
    cfg=ex.settings('community_reconstruction',args)
    if cfg['mode']!='interactions': return
    out=ex.location('community_reconstruction',cfg);data=torch.load(out/'prepared.pt',weights_only=False)
    ctx=ex.context(cfg);device=torch.device('cpu');model,_=new_task_model(ctx,device,seed=cfg['seed'])
    state=torch.load(out/'model.pt',weights_only=False);model.load_state_dict(state['adapter'],strict=False)
    head=make_head(ctx,data,cfg);head.load_state_dict(state['head']);model.eval();head.eval()
    names=data['target_names'];base=np.ones((len(names)+1,len(names)),dtype=bool)
    for i in range(len(names)): base[i+1,i]=False
    records,_=encode_taxonomy_table([str(i) for i in range(len(base))],data['feature_names'],base.astype(float),'virtual_assemblies',ctx)
    virtual=dict(sample_ids=list(map(str,range(len(base)))),records=records,membership=base)
    with torch.no_grad(): predicted=forward(model,head,virtual,np.arange(len(base)),device,cfg).numpy()
    edges=[]
    for i,source in enumerate(names):
        remaining=predicted[0].copy();remaining[i]=0;remaining/=remaining.sum()
        for j,target in enumerate(names):
            if i!=j: edges.append(dict(source=source,target=target,response=float(predicted[i+1,j]-remaining[j])))
    ex.save_table(out/'interactions.tsv',edges)
