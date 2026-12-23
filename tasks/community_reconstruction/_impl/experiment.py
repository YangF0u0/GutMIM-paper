import copy
import numpy as np
import torch
from common import experiment as ex
from common.cohorts import community
from common.community import load_topology_distance,predict_membership_compositions
from common.model import new_task_model,encode_taxonomy_table
from tasks.community_reconstruction._impl.head import MembershipCompositionHead
from tasks.community_reconstruction._impl.contexts import build_contexts
from tasks.community_reconstruction._impl.scoring import score_multibackground
NAME='community_reconstruction'
def prepare(args):ex.prepare(NAME,args,community)
def make_head(ctx,data,cfg):return MembershipCompositionHead(ctx['config'].d_model,len(data['target_names']),optimized=True)
def forward(model,head,data,ix,device,cfg):return head(ex.hidden(data,ix,model,device,cfg),ex.array(data,'membership',ix,device).bool())
def run(args):
    cfg=ex.settings(NAME,args)
    if cfg['mode']=='interactions':ex.reuse(NAME,args,'composition');return
    out=ex.location(NAME,cfg);data=torch.load(out/'prepared.pt',map_location='cpu',weights_only=False)
    ctx=ex.context(cfg);device=ex.device(cfg);split=data['split'];ex.check_partitions(split,data['groups'])
    model,_=new_task_model(ctx,device,seed=cfg['seed']);model.active_branches=('taxonomy','cooccurrence')
    head=make_head(ctx,data,cfg).to(device);distance,_=load_topology_distance(ex.resource(cfg['topology']),data['target_names'])
    distance=torch.as_tensor(distance,dtype=torch.float32,device=device)
    params=[p for p in model.parameters() if p.requires_grad];head_params=list(head.parameters())
    optimizer=torch.optim.AdamW([{'params':params,'lr':cfg['adapter_learning_rate']},{'params':head_params,'lr':cfg['head_learning_rate']}],weight_decay=cfg['weight_decay'])
    rng=np.random.default_rng(cfg['seed']);best=None;best_score=float('inf');stale=0;history=[]
    for epoch in range(cfg['epochs']):
        model.train();head.train();order=rng.permutation(split['fit'])
        for start in range(0,len(order),cfg['batch_size']):
            ix=order[start:start+cfg['batch_size']];pred=forward(model,head,data,ix,device,cfg);truth=ex.array(data,'y',ix,device)
            loss=-(truth*pred.clamp_min(1e-8).log()).sum(1).mean()+cfg['bray_loss_weight']*.5*(truth-pred).abs().sum(1).mean()
            if epoch>=cfg['phylogeny_warmup_epochs']:loss=loss+cfg['phylogeny_loss_weight']*head.phylogeny_loss(distance,cfg['phylogeny_margin'])
            optimizer.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(params+head_params,1.0);optimizer.step()
        model.eval();head.eval()
        with torch.no_grad():
            val=np.asarray(split['validation']);pred=forward(model,head,data,val,device,cfg).cpu().numpy()
        score=float(.5*np.abs(np.asarray(data['y'])[val]-pred).sum(1).mean());history.append(dict(epoch=epoch+1,validation_bray_curtis=score))
        if np.isfinite(score) and score<best_score:
            best_score=score;stale=0;best=dict(adapter={k:v.detach().cpu().clone() for k,v in model.state_dict().items()},head=copy.deepcopy(head.cpu().state_dict()));head.to(device)
        else:stale+=1
        if stale>=cfg['patience']:break
    if best is None:raise ValueError('no finite validation model')
    torch.save({**best,'split':split,'settings':cfg,'base_checkpoint_sha256':ctx['model_asset_sha256']},out/'model.pt')
    model.load_state_dict(best['adapter'],strict=False);head.load_state_dict(best['head']);head.to(device)
    predictions=predict_membership_compositions(model,head,data['records'],data['membership'],device,max_len=cfg['max_len'],batch_size=cfg['batch_size'])
    ix=np.asarray(split['validation']+split['test']);np.savez_compressed(out/'predictions.npz',values=predictions[ix],indices=ix,phase=np.asarray(['validation']*len(split['validation'])+['test']*len(split['test'])))
    ex.save_table(out/'training.tsv',history)
def summarize(args):
    ex.regression_summary(NAME,args,composition=True);cfg=ex.settings(NAME,args)
    if cfg['mode']!='interactions':return
    cfg,out,data,state,ctx,model,device=ex.restore(NAME,args);model.active_branches=('taxonomy','cooccurrence')
    head=make_head(ctx,data,cfg).to(device);head.load_state_dict(state['head']);head.eval()
    codes=data['target_names'];measured={frozenset(c for c,v in zip(codes,row) if v) for row in data['membership']}
    contexts,requests=build_contexts({'sampling':cfg['sampling']},codes,measured)
    counts=contexts.groupby(['source_taxon','target_taxon','retained_richness']).size()
    expected=len(codes)*(len(codes)-1)*len(cfg['sampling']['retained_richness'])
    if len(counts)!=expected or not counts.eq(cfg['sampling']['contexts_per_pair_richness']).all():raise ValueError('insufficient unmeasured interaction contexts')
    membership=np.asarray([[c in key.split('|') for c in codes] for key in requests.member_set],dtype=bool)
    records,_=encode_taxonomy_table(requests.request_id.tolist(),data['feature_names'],membership.astype(float),'Gut15_BHI',ctx,max_len=cfg['max_len'])
    values=predict_membership_compositions(model,head,records,membership,device,max_len=cfg['max_len'],batch_size=cfg['batch_size'])
    lookup={r:dict(zip(codes,v)) for r,v in zip(requests.request_id,values)}
    _,edges=score_multibackground(contexts,lookup,'GutMIM',cfg['seed'],codes,cfg['sampling']['retained_richness'])
    if not np.isfinite(edges.score).all():raise ValueError('incomplete directed responses')
    ex.save_table(out/'interactions.tsv',edges[['source_taxon','target_taxon','score']].rename(columns={'source_taxon':'source','target_taxon':'target','score':'response'}))
