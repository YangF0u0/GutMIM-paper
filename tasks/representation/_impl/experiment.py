import numpy as np
import torch
from common import experiment as ex
from common.cohorts import representation
from common.model import new_task_model
def prepare(args): ex.prepare('representation',args,representation)
def run(args):
    cfg=ex.settings('representation',args);out=ex.location('representation',cfg);data=torch.load(out/'prepared.pt',weights_only=False)
    ctx=ex.context(cfg);device=torch.device(('cuda' if torch.cuda.is_available() else 'cpu') if cfg['device']=='auto' else cfg['device'])
    model,_=new_task_model(ctx,device,seed=cfg['seed']);model.eval();vectors=[];gate_rows=[];token_rows=[]
    with torch.no_grad():
        for start in range(0,len(data['sample_ids']),cfg['batch_size']):
            ix=np.arange(start,min(start+cfg['batch_size'],len(data['sample_ids'])))
            batch=ex.inputs(data,ix,model,device,cfg);result=model(batch);mask=batch['input_mask'].bool()
            hidden=result['hidden_states'];vectors.append(((hidden*mask[:,:,None]).sum(1)/mask.sum(1,keepdim=True).clamp_min(1)).cpu().numpy())
            gates=result['gate_weights'].cpu().numpy();keys=model.fusion.branch_names
            for row,i in enumerate(ix):
                valid=mask[row].cpu().numpy()
                gate_rows.append(dict(sample_id=data['sample_ids'][i],**{name:float(gates[row,valid,j].mean()) for j,name in enumerate(keys)}))
                if cfg['mode']=='context':
                    for position in np.flatnonzero(valid):
                        token_rows.append(dict(sample_id=data['sample_ids'][i],position=int(position),**{f'hidden_{j}':float(v) for j,v in enumerate(hidden[row,position].cpu())}))
    np.save(out/'embeddings.npy',np.concatenate(vectors));ex.save_table(out/'gates.tsv',gate_rows)
    if token_rows: ex.save_table(out/'contextual_tokens.tsv',token_rows)
    if cfg['mode']=='robustness': robustness(model,data,device,cfg,out)
def summarize(args):
    from sklearn.decomposition import PCA
    cfg=ex.settings('representation',args);out=ex.location('representation',cfg);data=torch.load(out/'prepared.pt',weights_only=False);x=np.load(out/'embeddings.npy')
    if len(x)<2 or not np.isfinite(x).all(): raise ValueError('embedding analysis needs at least two finite samples')
    coordinates=PCA(n_components=min(2,*x.shape)).fit_transform(x)
    ex.save_table(out/'projection.tsv',[dict(sample_id=s,PC1=float(coordinates[i,0]),PC2=float(coordinates[i,1]) if coordinates.shape[1]>1 else 0) for i,s in enumerate(data['sample_ids'])])
    ex.save_table(out/'metrics.tsv',[dict(metric='samples',value=len(x)),dict(metric='embedding_dimension',value=x.shape[1]),dict(metric='mean_embedding_norm',value=float(np.linalg.norm(x,axis=1).mean()))])
    if cfg['mode']=='reconstruction': reconstruction(args)


def robustness(model,data,device,cfg,out):
    from common.model import pooled_hidden
    generator=torch.Generator(device=device).manual_seed(cfg['seed']);rows=[]
    with torch.no_grad():
        for i in range(min(len(data['sample_ids']),cfg['analysis_samples'])):
            batch=ex.inputs(data,np.asarray([i]),model,device,cfg);base=pooled_hidden(model,batch)
            mask=batch['input_mask'];noise=torch.randn(batch['abund_vals'].shape,device=device,generator=generator)*cfg['noise_scale']
            noise=noise*mask;noise-=noise.sum(1,keepdim=True)/mask.sum(1,keepdim=True).clamp_min(1)
            changed=dict(batch);changed['abund_vals']=batch['abund_vals']+noise*mask
            other=pooled_hidden(model,changed)
            cosine=torch.nn.functional.cosine_similarity(base,other).item()
            rows.append(dict(sample_id=data['sample_ids'][i],cosine_similarity=cosine,embedding_distance=float(torch.linalg.vector_norm(base-other))))
    ex.save_table(out/'robustness.tsv',rows)

def reconstruction(args):
    from common.reconstruction import masked_log_reconstruction
    cfg=ex.settings('representation',args);out=ex.location('representation',cfg);data=torch.load(out/'prepared.pt',weights_only=False)
    ctx=ex.context(cfg);device=torch.device('cpu');model,_=new_task_model(ctx,device,seed=cfg['seed']);model.eval();rows=[]
    for i,record in enumerate(data['records'][:cfg['analysis_samples']]):
        probability,values=masked_log_reconstruction(model,record,device)
        for key,truth,pred in zip(record['data_taxon_keys'],record['abund_vals'],values): rows.append(dict(sample_id=data['sample_ids'][i],taxon_key=key,observed_clr=float(truth),predicted_clr=float(pred)))
    ex.save_table(out/'masked_reconstruction.tsv',rows)
