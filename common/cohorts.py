from __future__ import annotations
import csv
import numpy as np
import pandas as pd
import torch
from common.experiment import resource,table
from common.model import encode_taxonomy_table

def transfer(cfg,ctx):
    mode=cfg['mode'];source=resource(cfg['sources'][mode]);seed=str(cfg['seed'])
    data=torch.load(source/'runs/prepared_inputs.pt',map_location='cpu',weights_only=False)
    manifest_path=source/('tables/process/split_manifest.json' if mode=='cohort' else 'runs/split_manifest.json')
    import json
    manifest=json.loads(manifest_path.read_text());ids=list(map(str,data['sample_ids']));index={s:i for i,s in enumerate(ids)}
    if mode=='cohort':
        matches=[s for s in manifest['splits'] if s['scope']==cfg['cohort_scope'] and s['source_cohort']==cfg['source_cohort'] and s['test_cohort']==cfg['target_cohort']]
        if len(matches)!=1: raise ValueError('source/target cohort pair not present in prepared split manifest')
        split=matches[0];assignment=split['seed_assignments'][seed]
        parts={'fit':assignment['fit_ids'],'validation':assignment['validation_ids'],'test':split['test_ids']}
        y=np.asarray(data['labels'],dtype=float)
        groups=[r['subject_id'] for r in data['metadata']]
    else:
        split=manifest['seed_splits'][seed][cfg['pair_id']]
        parts={k:split[a]+split[b] for k,a,b in [('fit','source_train_ids','reference_train_ids'),('validation','source_validation_ids','reference_validation_ids'),('test','target_test_ids','reference_test_ids')]}
        positive=set(split['source_train_ids']+split['source_validation_ids']+split['target_test_ids'])
        y=np.asarray([s in positive for s in ids],dtype=float)
        # Original cross-disease prepared inputs use sample-level independent units.
        meta=data.get('metadata')
        groups=[r.get('subject_id',r.get('global_unit_id',ids[i])) for i,r in enumerate(meta)] if isinstance(meta,list) and meta and isinstance(meta[0],dict) else ids
    return dict(sample_ids=ids,groups=groups,records=data['records'],y=y[:,None],split={k:[index[s] for s in v] for k,v in parts.items()},target_names=['case_probability'])

def metabolites(cfg,ctx):
    base=resource(cfg['data_root'])
    def matrix(path):
        frame=pd.read_csv(path,index_col=0);return list(map(str,frame.columns)),list(map(str,frame.index)),frame.to_numpy(dtype=float).T
    ids,taxa,x=matrix(base/'microbiome_PRISM.csv');other,peaks,raw=matrix(base/'metabolome_PRISM.csv')
    if ids!=other: raise ValueError('microbiome and metabolome sample axes differ')
    annotations=table(base/'metabolome_annotation.csv')['Metabolomic Feature'].tolist()
    from tasks.metabolite_prediction._impl.taxonomy import map_prism_taxa,silva_path
    mapped=map_prism_taxa(taxa,ctx['pool']);features=[silva_path(v) if v else taxa[i] for i,v in enumerate(mapped)]
    transformed=np.log1p(raw);transformed-=transformed.mean(axis=1,keepdims=True)
    index={p:i for i,p in enumerate(peaks)};y=transformed[:,[index[a] for a in annotations]]
    groups=ids
    if cfg.get('subject_map'):
        frame=table(resource(cfg['subject_map']));mapping=dict(zip(frame.sample_id,frame.subject_id));groups=[mapping[s] for s in ids]
    records,_=encode_taxonomy_table(ids,features,x,'PRISM',ctx,max_len=cfg['max_len'])
    genus_paths={}
    for i,mapped_path in enumerate(mapped):
        if not mapped_path:continue
        resolved=ctx['resolver'].resolve_text(features[i],source='SILVA',feature_key=f'PRISM:feature:{i}')
        if not resolved.confirmed or resolved.data_trusted_depth!=6:raise ValueError('invalid mapped PRISM genus')
        genus_paths[str(resolved.data_taxon_key)]=';'.join(resolved.matched_path)
    if len(ids)!=155 or len(peaks)!=8848 or len(annotations)!=466 or len(set(annotations))!=466:
        raise ValueError('PRISM requires 155 samples, all 8848 peaks and 466 distinct annotated targets')
    return dict(sample_ids=ids,groups=groups,records=records,y=y,target_names=annotations,genus_paths=genus_paths)

def temporal(cfg,ctx):
    from common.cocoa import load_prepared_inputs
    metadata,counts,taxonomy=load_prepared_inputs(resource(cfg['prepared_root']))
    ids=metadata.sample_id.astype(str).tolist();groups=metadata.subject_id.astype(str).tolist()
    source=table(resource(cfg['prepared_root'])/'inputs/cocoa/source_counts.csv')
    if source.sample_id.astype(str).tolist()!=ids:raise ValueError('COCOA source axis mismatch')
    features=source.columns[1:].tolist();x=source.iloc[:,1:].to_numpy(dtype=float)
    records,_=encode_taxonomy_table(ids,features,x,'COCOA',ctx,max_len=cfg['max_len'])
    stages=list(cfg['state_order']);phenotypes=list(cfg['phenotype_order'])
    reference=table(resource(cfg['state_labels'])).set_index('sample_id')
    if not reference.index.is_unique: raise ValueError('duplicate state reference samples')
    stage=np.asarray([stages.index(str(reference.loc[s,'gmt_label'])) for s in ids])
    phenotype=np.asarray([phenotypes.index(s) for s in metadata.phenotype.astype(str)])
    y=np.column_stack([metadata.age_months.to_numpy(dtype=float),stage,phenotype])
    import json
    manifest=json.loads(resource(cfg['split_manifest'].format(seed=cfg['seed'])).read_text())
    index={s:i for i,s in enumerate(ids)}
    split={name:[index[s] for s in manifest['splits'][key]['sample_ids']] for name,key in [('fit','train'),('validation','validation'),('test','test')]}
    return dict(sample_ids=ids,groups=groups,records=records,y=y,split=split,stage_names=stages,phenotype_names=phenotypes,target_names=['age_months','state','phenotype'],metadata=metadata,reference=reference.reset_index(),feature_names=features,raw_values=x)

def community(cfg,ctx):
    from common.community import load_bhi_observations,encode_bhi_membership
    frame,features,y,membership=load_bhi_observations(resource(cfg['abundance']),resource(cfg['taxonomy']),cfg['strain_codes'])
    ids=frame.assembly_id.tolist()
    records=encode_bhi_membership(ctx,ids,features,membership,max_len=cfg['max_len'])
    plan=table(resource(cfg['split_table'].format(seed=cfg['seed']))).set_index('assembly_id')
    if not plan.index.is_unique: raise ValueError('duplicate assembly split rows')
    split={name:[i for i,s in enumerate(ids) if plan.loc[s,'split']==key] for name,key in [('fit','train'),('validation','validation'),('test','test')]}
    return dict(sample_ids=ids,groups=ids,records=records,y=y,split=split,membership=membership,target_names=cfg['strain_codes'],feature_names=features)

def fmt(cfg,ctx):
    from tasks.fmt_reassembly._impl.data import load_gutbugs_genus,fmt_longitudinal_rows
    from tasks.fmt_reassembly._impl.donors import build_donor_mapping,recipient_pool_map
    base=resource(cfg['data_root']);metadata=list(csv.DictReader((base/'gutbugs_sampledata.tsv').open(),delimiter='\t'))
    vectors,features=load_gutbugs_genus(base/'gutbugs_metaphlan_table.tsv')
    pools,audit,matches=build_donor_mapping(metadata,vectors);recipient_pool=recipient_pool_map(matches)
    times=list(cfg['timepoints']);rows=[]
    for person in fmt_longitudinal_rows(metadata,vectors,'FMT'):
        for t in times:
            sid=person['sample_ids'][t]
            if sid is None: continue
            donor=recipient_pool[person['participant_id']]
            rows.append(dict(sample_id=sid,participant_id=person['participant_id'],group=person['treatment_batch'],baseline_id=person['sample_ids']['Baseline'],donor_id=donor,target=person['vectors'][t],baseline=person['vectors']['Baseline'],donor=pools[donor],time=times.index(t)))
    allids=list(sorted(vectors))+list(sorted(pools));matrix=np.stack([vectors[s] if s in vectors else pools[s] for s in allids])
    from tasks.fmt_reassembly._impl.data import silva_path
    records,_=encode_taxonomy_table(allids,[silva_path(f) for f in features],matrix,'GutBugs',ctx,max_len=cfg['max_len']);index={s:i for i,s in enumerate(allids)}
    return dict(sample_ids=[r['sample_id'] for r in rows],groups=[r['group'] for r in rows],records=records,
        row_records=[[index[r[k]] for r in rows] for k in ('baseline_id','donor_id','sample_id')],
        baseline=np.stack([r['baseline'] for r in rows]),donor_abundance=np.stack([r['donor'] for r in rows]),
        time=np.asarray([r['time'] for r in rows]),y=np.stack([r['target'] for r in rows]),target_names=features,rows=rows,record_ids=allids,raw_values=matrix)

def representation(cfg,ctx):
    if cfg['mode']=='context':return context_selection(cfg,ctx)
    from common.abundance import read_abundance_matrix
    ids,features,x=read_abundance_matrix(resource(cfg['abundance']),cfg.get('sample_column','Sample'))
    records,_=encode_taxonomy_table(ids,features,x,'representation',ctx,max_len=cfg['max_len'])
    return dict(sample_ids=ids,groups=ids,records=records)


def context_selection(cfg,ctx):
    """Read the fixed sample/target selection without importing research code."""
    import json
    metadata=table(resource(cfg['context_samples']))
    if metadata.empty or metadata.sample_id.duplicated().any() or metadata.target_taxon_key.nunique()!=1:
        raise ValueError('context selection requires unique samples and one fixed target')
    manifest_path=resource(cfg['context_token_manifest'])
    manifest=json.loads(manifest_path.read_text())
    wanted=set(metadata.sample_id.astype(str));found={}
    # Load only one declared shard at a time, and stop once the selection is covered.
    for value in manifest['shards']:
        shard=__import__('pathlib').Path(value)
        if not shard.is_absolute():shard=manifest_path.parent/shard
        entries=torch.load(shard,map_location='cpu',weights_only=False)
        for record in entries:
            sample=str(record['sample_id'])
            if sample in wanted:
                if sample in found:raise ValueError('duplicate selected sample in token shards')
                found[sample]=record
        del entries
        if set(found)==wanted:break
    if set(found)!=wanted:raise ValueError('selected context samples are missing from token shards')
    ids=metadata.sample_id.astype(str).tolist();targets=metadata.target_taxon_key.astype(str).tolist()
    records=[found[sample] for sample in ids]
    for record,target in zip(records,targets,strict=True):
        if len(record['token_ids'])>cfg['max_len'] or target not in record['data_taxon_keys']:
            raise ValueError('context target is outside the canonical top-k input')
        pos=record['data_taxon_keys'].index(target);co_id=ctx['cooccurrence_map'].get(target,0)
        if (record['token_ids'][pos]!=1 or record['data_taxon_ids'][pos]!=ctx['vocabulary'].data_taxon_id_by_key.get(target,0)
                or record['data_residual_ids'][pos]!=ctx['vocabulary'].residual_id(target)
                or record['cooccurrence_id'][pos]!=co_id or not record['co_available'][pos]
                or co_id not in ctx['cooccurrence_available']):
            raise ValueError('context target differs from the frozen model identity or co-occurrence prior')
    groups=metadata.subject_id.astype(str).tolist() if 'subject_id' in metadata else ids
    return dict(sample_ids=ids,groups=groups,records=records,context_target=targets)
