"""Exercise native cohort adapters and the new experiment modes in a temporary copy."""
from __future__ import annotations
import ast,importlib.util,json,os,subprocess,sys,tempfile
from pathlib import Path
from types import SimpleNamespace

def fixture(paper,research,work):
    spec=importlib.util.spec_from_file_location('pilot_fixture',paper/'validation/smoke.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    tree=ast.parse((paper/'validation/smoke.py').read_text())
    original=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='validate')
    stop=next(i for i,n in enumerate(original.body) if isinstance(n,ast.ImportFrom) and n.module=='tasks.keystoneness')
    function=ast.FunctionDef(name='build_fixture',args=original.args,body=original.body[:stop]+ast.parse('return clone,context,samples,features,counts,records').body,decorator_list=[],returns=None,type_comment=None)
    code=ast.fix_missing_locations(ast.Module(body=[function],type_ignores=[]))
    exec(compile(code,'<synthetic fixture>','exec'),module.__dict__)
    return module.build_fixture(paper,research,work)

def run_checks(paper,research,work,tasks=None,modes=None):
    import numpy as np
    import pandas as pd
    import torch
    clone,context,samples,features,counts,records=fixture(paper,research,work)
    from common import experiment as ex
    from common.io import arguments
    source=Path(os.environ['GUTMIM_DATA_ROOT'])
    def dump(path,value):
        path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(value))
    def save(path,frame,**kwargs):
        path.parent.mkdir(parents=True,exist_ok=True);pd.DataFrame(frame).to_csv(path,index=False,**kwargs)
    from common.options import resolve_options, OPTIONS
    options={}
    def settings(name):
        cfg=resolve_options(name,SimpleNamespace(epochs=1,batch_size=6,device='cpu',analysis_samples=2))
        return name,cfg

    # Native ASD and cross-disease prepared contracts, including group-disjoint splits.
    path,cfg=settings('disease_transfer')
    for mode in cfg['modes']:
        base=source/cfg['sources'][mode];base.joinpath('runs').mkdir(parents=True)
        payload=dict(sample_ids=samples,records=records,labels=[i%2 for i in range(30)],metadata=[dict(subject_id=s) for s in samples])
        torch.save(payload,base/'runs/prepared_inputs.pt')
        fit=samples[:12];val=samples[12:18];test=samples[18:]
        if mode=='cohort':
            doc={'splits':[dict(scope='single_cohort_transfer',source_cohort=cfg['source_cohort'],test_cohort=cfg['target_cohort'],seed_assignments={'42':dict(fit_ids=fit,validation_ids=val)},test_ids=test)]}
            dump(base/'tables/process/split_manifest.json',doc)
        else:
            split=dict(source_train_ids=fit[1::2],reference_train_ids=fit[::2],source_validation_ids=val[1::2],reference_validation_ids=val[::2],target_test_ids=test[1::2],reference_test_ids=test[::2])
            dump(base/'runs/split_manifest.json',{'seed_splits':{'42':{cfg['pair_id']:split}}})
    options[path]=cfg

    path,cfg=settings('metabolite_prediction');base=source/cfg['data_root'];base.mkdir(parents=True)
    prism_ids=['prism_'+str(i) for i in range(155)];rng=np.random.default_rng(42)
    taxa=['_'.join(f.split('__')[-1].split())+'_species' for f in features]
    pd.DataFrame(rng.uniform(1,100,(20,155)),index=taxa,columns=prism_ids).to_csv(base/'microbiome_PRISM.csv')
    peaks=['peak_'+str(i) for i in range(8848)]
    pd.DataFrame(rng.uniform(0,10,(8848,155)),index=peaks,columns=prism_ids).to_csv(base/'metabolome_PRISM.csv')
    save(base/'metabolome_annotation.csv',{'Metabolomic Feature':peaks[:466]});options[path]=cfg

    path,cfg=settings('temporal_dynamics');base=source/cfg['prepared_root']/'inputs/cocoa'
    cocoa_ids=[f'cocoa_{i}_{visit}' for i in range(36) for visit in range(4)]
    age=[6,12,24,36]*36;visits=cfg['stage_order']*36
    metadata=dict(sample_id=cocoa_ids,subject_id=['child_'+str(i//4) for i in range(144)],age_months=age,
        visit_label=visits,phenotype=[cfg['phenotype_order'][(i//4)%3] for i in range(144)])
    save(base/'cohort_metadata.csv',metadata)
    save(source/cfg['state_labels'],dict(sample_id=cocoa_ids,gmt_label=[cfg['state_order'][i%2] for i in range(144)]))
    dump(source/cfg['split_manifest'].format(seed=42),{'splits':{name:{'sample_ids':part} for name,part in [('train',cocoa_ids[:96]),('validation',cocoa_ids[96:120]),('test',cocoa_ids[120:])]}})
    values=rng.integers(5,100,(144,20));frame=pd.DataFrame(values,columns=['f'+str(i) for i in range(20)]);frame.insert(0,'sample_id',cocoa_ids)
    save(base/'counts.csv',frame)
    native=pd.DataFrame(values,columns=features);native.insert(0,'sample_id',cocoa_ids);save(base/'source_counts.csv',native)
    save(base/'taxonomy.csv',dict(feature_id=['f'+str(i) for i in range(20)],taxonomy_path=features))
    save(base/'source_taxonomy.csv',dict(source_feature_id=features,feature_id=['f'+str(i) for i in range(20)]));options[path]=cfg

    path,cfg=settings('community_reconstruction');cfg['phylogeny_warmup_epochs']=0;codes=cfg['strain_codes'];rng=np.random.default_rng(42)
    memberships={}
    while len(memberships)<30:
        member=rng.random(15)>.4
        if member.sum()<3: continue
        memberships['-'.join(c for c,m in zip(codes,member) if m)]=member
    frames=[]
    for i,(assembly,member) in enumerate(memberships.items()):
        abundance=member*rng.uniform(.1,1,15);abundance/=abundance.sum()
        frames.append(dict(sample_id='assembly_'+str(i),assembly_id=assembly,**dict(zip(codes,abundance))))
    save(source/cfg['abundance'],frames)
    save(source/cfg['taxonomy'],dict(strain_code=codes,paper_species=['Species '+str(i) for i in range(15)],model_taxonomy=features[:15]));options[path]=cfg
    save(source/cfg['split_table'].format(seed=42),[dict(assembly_id=assembly,split='train' if i<18 else 'validation' if i<24 else 'test') for i,assembly in enumerate(sorted(memberships))],sep='\t')

    topology={'edges':[['root',code] for code in codes]}
    topology['edges']=[['root','internal'],['internal',codes[0]]]+[['root',code] for code in codes[1:]]
    dump(source/cfg['topology'],topology)

    path,cfg=settings('fmt_reassembly');base=source/cfg['data_root'];base.mkdir(parents=True)
    meta=[];vectors={}
    for batch in range(6):
        donor=f'D{batch}';sid=donor+'_donor'
        meta.append(dict(Sample_ID=sid,Participant_ID=donor,Timepoint='Baseline',Sex='F',Treatment_batch='batch_'+str(batch),Participant_type='Donor',Treatment='FMT'))
        vectors[sid]=rng.dirichlet(np.ones(20))
        for person in range(2):
            participant=f'R{batch}{person}'
            for t,time in enumerate(['Baseline']+cfg['timepoints']):
                sid=participant+'_'+str(t);vectors[sid]=rng.dirichlet(np.ones(20))
                meta.append(dict(Sample_ID=sid,Participant_ID=participant,Timepoint=time,Sex='F',Treatment_batch='batch_'+str(batch),Participant_type='Recipient',Treatment='FMT'))
    save(base/'gutbugs_sampledata.tsv',meta,sep='\t')
    pd.DataFrame({sid+'.relative_abundance':v for sid,v in vectors.items()},index=['|'.join(f.split('; ')) for f in features]).to_csv(base/'gutbugs_metaphlan_table.tsv',sep='\t')
    cfg['case_participant']='R00';cfg['focal_genera']=[f.split('__')[-1] for f in features[:2]];options[path]=cfg

    path,cfg=settings('representation');cfg['abundance']='fixtures/representation.csv';frame=pd.DataFrame(counts,columns=features);frame.insert(0,'Sample',samples);save(source/cfg['abundance'],frame);options[path]=cfg

    from common.tokens import encode_sample
    def raw_view(record,view_id):
        result=[]
        for j,key in enumerate(record['data_taxon_keys']):
            row=dict(sample_id=record['sample_id'],source_id='synthetic',split='validation',
                data_taxon_key=key,data_taxon_id=record['data_taxon_ids'][j],data_residual_id=record['data_residual_ids'][j],
                data_trusted_depth=record['data_trusted_depth'][j],reference_anchor_id=record['reference_anchor_id'][j],
                reference_match_depth=record['reference_match_depth'][j],task_node_id=record['task_node_id'][j],abundance_raw=float(np.exp(record['abund_vals'][j])))
            for rank,k in zip(('domain','phylum','class','order','family','genus'),range(6)):
                row['taxonomy_'+rank+'_id']=record['taxonomy_ids'][j][k];row['taxonomy_'+rank+'_mask']=int(record['taxonomy_level_mask'][j][k])
            result.append(row)
        return dict(view_id=view_id,rows=result)
    def jsonl(path,rows):path.parent.mkdir(parents=True,exist_ok=True);path.write_text(''.join(json.dumps(r)+'\n' for r in rows))
    ecology=[];technical=[]
    for i,record in enumerate(records):
        candidates=[samples[j] for j in range(30) if j!=i]
        ecology.append(dict(sample_id=samples[i],independent_unit_id=samples[i],category='gut_main',label_site='site_'+str(i%2),label_compartment='layer_'+str(i%3),candidate_sample_ids=candidates,view=raw_view(record,samples[i])))
        technical.append(dict(case_id=samples[i],independent_unit_id=samples[i],composition_id='composition_'+str(i%3),reference_view=raw_view(record,samples[i]),annotation_views=[dict(condition='taxonomy',view=raw_view(record,samples[i]+'|annotation'))],assay_views=[dict(laboratory='lab',workflow='assay',view=raw_view(record,samples[i]+'|assay'))]))
    jsonl(source/cfg['ecological_cases'],ecology);jsonl(source/cfg['technical_cases'],technical)
    shard=source/'fixtures/validation.pt';shard.parent.mkdir(exist_ok=True)
    validation_records=[dict(r,split='validation') for r in records];torch.save(validation_records,shard)
    from gutmim.taxonomy import IDENTITY_CONTRACT
    dump(source/cfg['validation_token_manifest'],dict(schema='guttum.token_build.data_identity',identity_contract=IDENTITY_CONTRACT,max_len=512,shards=[str(shard)]))
    eligible=[key for key in records[0]['data_taxon_keys'] if context['cooccurrence_map'].get(key,0) in context['cooccurrence_available']]
    assert eligible,'fixture requires one target with a registered co-occurrence prior'
    save(source/cfg['context_samples'],dict(sample_id=samples,subject_id=samples,target_taxon_key=[eligible[0]]*len(samples)),sep='\t')


    spec=importlib.util.spec_from_file_location('paper_cli',clone/'run.py');cli=importlib.util.module_from_spec(spec);spec.loader.exec_module(cli)
    checks=[]
    names=('disease_transfer','metabolite_prediction','temporal_dynamics','community_reconstruction','fmt_reassembly','representation')
    if tasks is not None:names=tuple(name for name in names if name in tasks)
    for name in names:
        cfg=options[name]
        for mode in cfg['modes']:
            if modes is not None and mode not in modes:continue
            for stage in ('prepare','run','summarize'):
                flags=[]
                for flag,keys,default in OPTIONS[name]:
                    value=cfg
                    for key in keys:value=value.get(key) if isinstance(value,dict) else None
                    if value is not None:
                        flags.extend(['--'+flag,*map(str,value if isinstance(value,list) else [value])])
                with arguments([name,'--stage',stage,'--mode',mode,'--seed','42',*flags]): cli.main()
            out=clone/'outputs'/name/mode/'seed_42';metrics=pd.read_csv(out/'metrics.tsv',sep='\t')
            assert len(metrics)>0 and np.isfinite(metrics.value.to_numpy()).all()
            assert (out/'model.pt').is_file() if name not in ('representation','fmt_reassembly') or mode=='prediction' else True
            if name=='community_reconstruction' and mode=='interactions': assert len(pd.read_csv(out/'interactions.tsv',sep='\t'))==210
            if name=='temporal_dynamics' and mode=='transition': assert len(pd.read_csv(out/'transitions.tsv',sep='\t'))>0
            extra={('metabolite_prediction','associations'):'associations.tsv',('fmt_reassembly','network'):'network.tsv',('fmt_reassembly','attention'):'attention.tsv',('representation','reconstruction'):'masked_reconstruction.tsv',('representation','robustness'):'robustness.tsv'}.get((name,mode))
            if name=='representation' and mode=='context':
                tokens=pd.read_csv(out/'contextual_tokens.tsv',sep='\t');assert len(tokens)==len(samples) and tokens.taxon_key.nunique()==1
            if extra:
                frame=pd.read_csv(out/extra,sep='\t');assert len(frame)>0
                if name=='fmt_reassembly' and mode=='attention': assert np.allclose(frame.K,frame[['C_cooccurrence','C_taxonomy','C_abundance']].sum(axis=1))
            checks.append(dict(task=name,mode=mode,status='passed',native_cohort_adapter=True))
            print('mode_passed '+name+'/'+mode,flush=True)
    burden=source/'fixtures/burden.tsv';labels=resolve_options('disease_classification')['labels']
    selection=table=__import__('pandas').read_csv(clone/'tasks/disease_classification/inputs/burden_samples.tsv',sep='\t')
    burden_rows=[dict(method='GutMIM-FT',seed=seed,sample_id=row.sample_id,label=label,y_true=int(j<row.burden),prediction=int(j<row.burden-1)) for row in selection.itertuples() for seed in (42,43,44) for j,label in enumerate(labels)]
    save(burden,burden_rows,sep='\t')
    clinical=source/'fixtures/clinical.tsv'
    save(clinical,[dict(sample_id=s,subject_id=s,genus_key='genus_'+str(j),abundance=float(counts[i,j]),C_cooccurrence=float(counts[i,j]/counts[i].sum()),auc_glucose=float(i),phenotype_class='group_'+str(i%5)) for i,s in enumerate(samples) for j in range(20)],sep='\t')
    for name,mode,inputfile in [('disease_classification','burden',burden),('keystoneness','clinical',clinical)]:
        if tasks is not None and name not in tasks:continue
        if modes is not None and mode not in modes:continue
        for stage in ('prepare','run','summarize'):
            with arguments([name,'--stage',stage,'--mode',mode,'--input',str(inputfile)]): cli.main()
        result=clone/'outputs'/name/mode/('burden_summary.tsv' if mode=='burden' else 'associations.tsv')
        assert len(pd.read_csv(result,sep='\t'))>0
        checks.append(dict(task=name,mode=mode,status='passed',native_cohort_adapter=True))
        print('mode_passed '+name+'/'+mode,flush=True)
    assert not any(name=='model' or name.startswith('model.') for name in sys.modules), 'private model source was imported'
    return dict(status='passed',mode_checks=checks,model='random small public GutMIM backbone with frozen priors',data='synthetic native-format cohort fixtures',real_cohort_training=False,plots_executed=False,github_operations=False)

def main():
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model-dir',type=Path)
    parser.add_argument('--modes',nargs='+')
    parser.add_argument('--tasks',nargs='+',choices=['disease_classification','disease_transfer','metabolite_prediction','temporal_dynamics','community_reconstruction','fmt_reassembly','representation','keystoneness'])
    args=parser.parse_args()
    if args.model_dir is not None:os.environ['GUTMIM_MODEL_DIR']=str(args.model_dir.expanduser().resolve())
    if 'GUTMIM_MODEL_DIR' not in os.environ:parser.error('provide --model-dir')
    paper=Path(__file__).resolve().parents[1];research=Path(os.environ['GUTMIM_MODEL_DIR'])
    from importlib.util import spec_from_file_location,module_from_spec
    spec=spec_from_file_location('old_smoke',paper/'validation/smoke.py');old=module_from_spec(spec);spec.loader.exec_module(old)
    before=old.snapshot(paper);report={'status':'failed'}
    try:
        with tempfile.TemporaryDirectory(prefix='gutmim_remaining_smoke_') as directory: report=run_checks(paper,research,Path(directory),args.tasks,args.modes)
    finally:
        report['temporary_copy_removed']=True
        report['pilot_source_unchanged']=old.snapshot(paper)==before
        target=paper/'outputs/validation/remaining_runtime_checks.json'
        target.parent.mkdir(parents=True,exist_ok=True)
        target.write_text(json.dumps(report,indent=2)+'\n')
    assert report['pilot_source_unchanged'];print('remaining_smoke=passed',flush=True)

if __name__=='__main__': main()
