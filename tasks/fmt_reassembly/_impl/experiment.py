import numpy as np
import torch
from common import experiment as ex
from common.cohorts import fmt
from tasks.fmt_reassembly._impl.head import DualHead
def prepare(args):
    ex.prepare('fmt_reassembly',args,fmt)
    cfg=ex.settings('fmt_reassembly',args);out=ex.location('fmt_reassembly',cfg)
    data=torch.load(out/'prepared.pt',weights_only=False);split=data.get('split') or ex.partitions(data['groups'],cfg['seed']);data['split']=split
    ctx=ex.context(cfg);device=torch.device('cpu')
    from common.model import new_task_model
    teacher,_=new_task_model(ctx,device,seed=cfg['seed']);teacher.eval();values=[]
    with torch.no_grad():
        for start in range(0,len(data['sample_ids']),cfg['batch_size']):
            ix=np.arange(start,min(start+cfg['batch_size'],len(data['sample_ids'])))
            values.append(ex.hidden(data,ix,teacher,device,cfg,2).numpy())
    data['teacher']=np.concatenate(values)
    data['teacher_scale']=np.maximum(np.mean(data['teacher'][split['fit']]**2,axis=0),1e-4)
    torch.save(data,out/'prepared.pt')
def make_head(ctx,data,cfg): return DualHead(ctx['config'].d_model,len(data['target_names']))
def forward(model,head,data,ix,device,cfg):
    a=ex.hidden(data,ix,model,device,cfg,0);b=ex.hidden(data,ix,model,device,cfg,1)
    logits,embedding=head(a,b,ex.array(data,'baseline',ix,device),ex.array(data,'donor_abundance',ix,device),ex.array(data,'time',ix,device,torch.long))
    return torch.softmax(logits,dim=1),embedding
def loss(pred,data,ix,device,cfg):
    probability,embedding=pred
    kl=torch.nn.functional.kl_div(probability.clamp_min(1e-12).log(),ex.array(data,'y',ix,device),reduction='batchmean')
    scale=torch.as_tensor(data['teacher_scale'],device=device)
    return kl+(((embedding-ex.array(data,'teacher',ix,device))**2)/scale).mean()
def run(args):
    cfg=ex.settings('fmt_reassembly',args)
    if cfg['mode']!='prediction': ex.reuse('fmt_reassembly',args,'prediction')
    else: ex.fit('fmt_reassembly',args,make_head,forward,loss)
def summarize(args):
    ex.regression_summary('fmt_reassembly',args,composition=True)
    if ex.settings('fmt_reassembly',args)['mode']!='prediction': analyze_model(args)


def analyze_model(args):
    from tasks.keystoneness._impl.attention import PerformerAttentionCollector,member_importance
    from tasks.keystoneness._impl.metrics import components_from_named_gates
    from common.reconstruction import masked_log_reconstruction
    cfg,out,data,state,ctx,model,device=ex.restore('fmt_reassembly',args)
    rows=[]
    for i in state['split']['test'][:cfg['analysis_samples']]:
        record=data['records'][data['row_records'][2][i]];keys=record['data_taxon_keys']
        if cfg['mode']=='attention':
            batch=ex.inputs(data,np.asarray([i]),model,device,cfg,2)
            with torch.inference_mode(),PerformerAttentionCollector(model) as collector:
                output=model(batch);valid=batch['input_mask']&batch['token_ids'].ne(0)
                k=member_importance(collector.matrices,batch['input_mask'],batch['token_ids']).cpu().numpy()
                gates=output['gate_weights'].cpu().numpy();branches=tuple(model.fusion.branch_names)
                components=components_from_named_gates(k,gates,branches,valid.cpu().numpy())
            for j,key in enumerate(keys): rows.append(dict(sample_id=data['sample_ids'][i],taxon_key=key,K=float(k[0,j]),**{'C_'+s:float(components[s][0,j]) for s in branches}))
        else:
            base,_=masked_log_reconstruction(model,record,device);n=len(keys)
            if n<4: continue
            for position,source in enumerate(keys[:cfg['analysis_taxa']]):
                keep=[j for j in range(n) if j!=position]
                reduced={k:([v[j] for j in keep] if isinstance(v,list) and len(v)==n else v) for k,v in record.items()}
                values=np.asarray(reduced['abund_vals']);reduced['abund_vals']=(values-values.mean()).tolist()
                perturbed,_=masked_log_reconstruction(model,reduced,device)
                for target in keys:
                    if target!=source:
                        from common.interaction_response import relative_share_response
                        retained_members=[key for key in keys if key!=source]
                        _,_,response,issue=relative_share_response(base,perturbed,target,retained_members)
                        if not issue: rows.append(dict(sample_id=data['sample_ids'][i],source=source,target=target,response=response))
    if not rows: raise ValueError('no eligible analysis records')
    ex.save_table(out/('attention.tsv' if cfg['mode']=='attention' else 'network.tsv'),rows)
