import copy
import numpy as np
import pandas as pd
import torch
from common import experiment as ex
from common.cohorts import representation
from common.model import new_task_model
from common.tokens import TokenDataset,collate_tokens
from common.views import read_jsonl,infer_views,cosine_similarity
from tasks.representation._impl.metrics import neighbors,score_neighborhood,candidate_field,rng_for
NAME='representation'
def prepare(args):
    cfg=ex.settings(NAME,args);out=ex.location(NAME,cfg);out.mkdir(parents=True,exist_ok=True)
    if cfg['mode'] in ('ecology','robustness'):
        key='ecological_cases' if cfg['mode']=='ecology' else 'technical_cases'
        if not ex.resource(cfg[key]).is_file():raise FileNotFoundError(cfg[key])
    elif cfg['mode']=='reconstruction':
        if not ex.resource(cfg['validation_token_manifest']).is_file():raise FileNotFoundError(cfg['validation_token_manifest'])
    else:ex.prepare(NAME,args,representation)
def run(args):
    cfg=ex.settings(NAME,args);out=ex.location(NAME,cfg);ctx=ex.context(cfg);device=ex.device(cfg)
    model,_=new_task_model(ctx,device);model.eval()
    for parameter in model.parameters():parameter.requires_grad_(False)
    if cfg['mode']=='ecology':return ecology(model,ctx,cfg,out)
    if cfg['mode']=='robustness':return robustness(model,ctx,cfg,out)
    if cfg['mode']=='reconstruction':return reconstruction(model,cfg,out)
    data=torch.load(out/'prepared.pt',map_location='cpu',weights_only=False);vectors=[];gate_rows=[];token_rows=[]
    with torch.inference_mode():
        for start in range(0,len(data['sample_ids']),cfg['batch_size']):
            ix=np.arange(start,min(start+cfg['batch_size'],len(data['sample_ids'])))
            batch=ex.inputs(data,ix,model,device,cfg);result=model(batch);mask=batch['input_mask'].bool();hidden=result['hidden_states']
            if cfg['mode']=='context':
                positions=[data['records'][i]['data_taxon_keys'].index(data['context_target'][i]) for i in ix]
                vectors.append(torch.stack([hidden[row,pos] for row,pos in enumerate(positions)]).cpu().numpy())
            else:
                vectors.append(((hidden*mask[:,:,None]).sum(1)/mask.sum(1,keepdim=True).clamp_min(1)).cpu().numpy())
            gates=result['gate_weights'].cpu().numpy();keys=model.fusion.branch_names
            for row,i in enumerate(ix):
                valid=mask[row].cpu().numpy()
                gate_rows.append(dict(sample_id=data['sample_ids'][i],**{name:float(gates[row,valid,j].mean()) for j,name in enumerate(keys)}))
                if cfg['mode']=='context':
                    for pos,key in enumerate(data['records'][i]['data_taxon_keys']):
                        if key!=data['context_target'][i]:continue
                        token_rows.append(dict(sample_id=data['sample_ids'][i],taxon_key=key,**{f'hidden_{j}':float(v) for j,v in enumerate(hidden[row,pos].cpu())}))
    np.save(out/'embeddings.npy',np.concatenate(vectors));ex.save_table(out/'gates.tsv',gate_rows)
    if token_rows:ex.save_table(out/'contextual_tokens.tsv',token_rows)
def summarize(args):
    cfg=ex.settings(NAME,args)
    if cfg['mode'] not in ('embedding','context'):return
    from sklearn.decomposition import PCA
    out=ex.location(NAME,cfg);data=torch.load(out/'prepared.pt',map_location='cpu',weights_only=False);x=np.load(out/'embeddings.npy')
    coordinates=PCA(n_components=min(2,*x.shape)).fit_transform(x)
    ex.save_table(out/'projection.tsv',[dict(sample_id=s,PC1=float(coordinates[i,0]),PC2=float(coordinates[i,1]) if coordinates.shape[1]>1 else 0) for i,s in enumerate(data['sample_ids'])])
    ex.save_table(out/'metrics.tsv',[dict(metric='samples',value=len(x)),dict(metric='embedding_dimension',value=x.shape[1])])
def ecology(model,ctx,cfg,out):
    cases=read_jsonl(ex.resource(cfg['ecological_cases']));ids=[str(r['sample_id']) for r in cases]
    if len(ids)!=len(set(ids)):raise ValueError('duplicate ecological samples')
    vector_map=infer_views(model,[r['view'] for r in cases],ctx,cfg);x=np.asarray([vector_map[r['view']['view_id']] for r in cases]);x/=np.linalg.norm(x,axis=1,keepdims=True)
    index={s:i for i,s in enumerate(ids)};rows=[]
    for label_type in ('label_site','label_compartment'):
        labels=[str(r[label_type]) for r in cases]
        for i,r in enumerate(cases):
            if labels[i].strip().lower() in ('','na','n/a','unknown','not_assessed'):continue
            candidates=[str(s) for s in r.get(candidate_field(label_type),r.get('candidate_sample_ids',[]))]
            if len(candidates)!=len(set(candidates)) or any(s not in index or s==ids[i] for s in candidates):raise ValueError('invalid ecological candidates')
            positions=[index[s] for s in candidates]
            if any(cases[j]['independent_unit_id']==r['independent_unit_id'] or cases[j].get('category','gut_main')!=r.get('category','gut_main') for j in positions):raise ValueError('ecological unit leakage')
            metric=score_neighborhood(i,positions,neighbors(x,i,positions,cfg['neighbor_k']),labels,cfg['neighbor_k'])
            if metric['status']=='ok':rows.append(dict(sample_id=ids[i],label_type=label_type,label=labels[i],category=r.get('category','gut_main'),enrichment=metric['enrichment']))
    if not rows:raise ValueError('no estimable ecological neighborhoods')
    ex.save_table(out/'ecology.tsv',rows)
    ex.save_table(out/'metrics.tsv',[dict(metric=label,value=float(np.mean([r['enrichment'] for r in rows if r['label_type']==label]))) for label in sorted({r['label_type'] for r in rows})])
def robustness(model,ctx,cfg,out):
    cases=read_jsonl(ex.resource(cfg['technical_cases']));rows=[];points={}
    for case in cases:
        case_id=str(case['case_id']);reference=copy.deepcopy(case['reference_view']);reference['view_id']=case_id+'|reference';views=[reference];conditions=[]
        for sigma in cfg['abundance_log_noise_sd']:
            view=copy.deepcopy(reference);rng=rng_for(case_id,f'abundance:{sigma}',cfg['seed'])
            for row in view['rows']:row['abundance_raw']=float(row['abundance_raw'])*float(np.exp(rng.normal(0,float(sigma))))
            condition=f'abundance_noise_{sigma}';view['view_id']=case_id+'|'+condition;views.append(view);conditions.append((view,condition))
        for fraction in cfg['member_dropout_fraction']:
            view=copy.deepcopy(reference);rng=rng_for(case_id,f'dropout:{fraction}',cfg['seed']);keep=rng.random(len(view['rows']))>=float(fraction)
            if not keep.any():keep[int(np.argmax([r['abundance_raw'] for r in view['rows']]))]=True
            view['rows']=[r for r,k in zip(view['rows'],keep) if k];condition=f'member_dropout_{fraction}';view['view_id']=case_id+'|'+condition;views.append(view);conditions.append((view,condition))
        for kind in ('annotation_views','assay_views'):
            for part in case.get(kind,[]):
                condition='taxonomy_'+part['condition'] if kind=='annotation_views' else 'dna_reference_'+part['laboratory']+'|'+part['workflow']
                view=copy.deepcopy(part['view']);view['view_id']=case_id+'|'+condition;views.append(view);conditions.append((view,condition))
        vectors=infer_views(model,views,ctx,cfg)
        for view,condition in conditions:
            vector=vectors[view['view_id']];ref=vectors[reference['view_id']]
            rows.append(dict(sample_id=case_id,independent_unit_id=str(case['independent_unit_id']),condition=condition,
                independence_group=case.get('independence_status','unverified'),cosine_similarity=cosine_similarity(ref,vector),embedding_distance=float(np.linalg.norm(ref-vector))))
            points.setdefault((condition,case.get('independence_status','unverified')),[]).append(dict(vector=vector,unit=str(case['independent_unit_id']),composition=str(case['composition_id'])))
    frame=pd.DataFrame(rows);units=frame.groupby(['independent_unit_id','condition','independence_group'],as_index=False).cosine_similarity.mean()
    ex.save_table(out/'robustness.tsv',frame);ex.save_table(out/'unit_stability.tsv',units)
    retrieval=[]
    for (condition,exposure),items in sorted(points.items()):
        correct=[]
        for point in items:
            candidates=[other for other in items if other['unit']!=point['unit']]
            if not any(other['composition']==point['composition'] for other in candidates):continue
            ranked=sorted(candidates,key=lambda other:(-cosine_similarity(point['vector'],other['vector']),other['unit'],other['composition']))
            correct.append(int(ranked[0]['composition']==point['composition']))
        if correct:retrieval.append(dict(condition=condition,independence_group=exposure,same_composition_top1_accuracy=float(np.mean(correct)),n_units=len(correct)))
    if retrieval:ex.save_table(out/'composition_retrieval.tsv',retrieval)
    ex.save_table(out/'metrics.tsv',[dict(metric=condition,independence_group=exposure,value=float(part.cosine_similarity.mean())) for (condition,exposure),part in units.groupby(['condition','independence_group'])])
def reconstruction(model,cfg,out):
    from common.objectives import fixed_mask,fixed_joint_masks,build_corruption_view,taxonomy_stats,abundance_stats
    dataset=TokenDataset(ex.resource(cfg['validation_token_manifest']),'validation');rows=[];loss_rows=[];accuracy_rows=[];device=next(model.parameters()).device
    with torch.inference_mode():
        for start in range(0,len(dataset),cfg['batch_size']):
            items=dataset.items[start:start+cfg['batch_size']];batch=collate_tokens(items,cfg['max_len']);ids=batch['sample_ids']
            specifications=[('mtm',fixed_mask(batch['input_mask'],ids,cfg['mtm_mask_ratio'],seed=cfg['eval_seed'],view='mtm')),('mvm',fixed_mask(batch['input_mask'],ids,cfg['mvm_mask_ratio'],seed=cfg['eval_seed'],view='mvm'))]
            specifications.extend(('joint',mask) for mask in fixed_joint_masks(batch['input_mask'],ids,seed=cfg['eval_seed'],max_targets=4))
            for view_name,mask in specifications:
                view=build_corruption_view(batch,view_name,mask);inputs={k:v.to(device) for k,v in view.model_inputs.items()};targets={k:v.to(device) for k,v in view.targets.items()};output=model(inputs)
                if view_name in ('mtm','joint'):
                    stats=taxonomy_stats(output['taxonomy_logits'],targets,output['taxonomy_path_head'],positions=output['taxonomy_positions'],candidate_masks=output['taxonomy_candidate_masks'],compute_accuracy=True)
                    for i,sample in enumerate(ids):
                        if stats['sample_counts'][i]>0:loss_rows.append(dict(sample_id=sample,objective=view_name+'_taxonomy',loss=float(stats['sample_sums'][i]/stats['sample_counts'][i])))
                    positions=output['taxonomy_positions'];head=output['taxonomy_path_head']
                    truth=targets['task_node_id'][positions[:,0],positions[:,1]].long()
                    depths=targets['data_trusted_depth'][positions[:,0],positions[:,1]].long()
                    complete=torch.nonzero(depths.eq(6) & head.leaf_nodes.index_select(0,truth),as_tuple=False).flatten()
                    if complete.numel():
                        logits=output['taxonomy_logits'].index_select(0,complete);legal=output['taxonomy_candidate_masks'].index_select(0,complete);truth=truth.index_select(0,complete)
                        paths,decoded_depths,scores=head.decode_topk(logits,k=5,candidate_mask=legal)
                        top1=decoded_depths[:,0].eq(6) & paths[:,0,5].eq(truth)
                        top5=(scores.isfinite() & decoded_depths.eq(6) & paths[:,:,5].eq(truth[:,None])).any(1)
                        for j,pos in enumerate(complete.tolist()):
                            i,column=positions[pos].tolist();accuracy_rows.append(dict(sample_id=ids[i],taxon_key=items[i]['data_taxon_keys'][column],objective=view_name,top1_correct=int(top1[j]),top5_correct=int(top5[j])))
                if view_name in ('mvm','joint'):
                    stats=abundance_stats(output['abundance_prediction'],targets,cfg['huber_delta'])
                    for i,sample in enumerate(ids):
                        if stats['sample_counts'][i]>0:loss_rows.append(dict(sample_id=sample,objective=view_name+'_abundance',loss=float(stats['sample_sums'][i]/stats['sample_counts'][i])))
                    for i,pos in torch.nonzero(targets['mvm_valid_mask'],as_tuple=False).tolist():
                        rows.append(dict(sample_id=ids[i],taxon_key=items[i]['data_taxon_keys'][pos],objective=view_name,
                            observed_clr=float(targets['mvm_target'][i,pos]),predicted_clr=float(output['abundance_prediction'][i,pos])))
    ex.save_table(out/'masked_reconstruction.tsv',rows)
    losses=pd.DataFrame(loss_rows).groupby(['sample_id','objective'],as_index=False).loss.mean()
    ex.save_table(out/'sample_losses.tsv',losses)
    metrics=[dict(metric=name,value=float(part.loss.mean())) for name,part in losses.groupby('objective')]
    if accuracy_rows:
        accuracy=pd.DataFrame(accuracy_rows);ex.save_table(out/'taxonomy_reconstruction.tsv',accuracy)
        metrics.extend(dict(metric=name+'_filtered_top'+str(k),value=float(part['top'+str(k)+'_correct'].mean())) for name,part in accuracy.groupby('objective') for k in (1,5))
    ex.save_table(out/'metrics.tsv',metrics)
