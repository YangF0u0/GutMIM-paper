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

def run_checks(paper,research,work):
    import numpy as np
    import pandas as pd
    import torch
    clone,context,samples,features,counts,records=fixture(paper,research,work)
    from common import experiment as ex
    from common.io import arguments
    source=Path(os.environ['GUTMIM_RESEARCH_ROOT'])
    def dump(path,value):
        path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(value))
    def save(path,frame,**kwargs):
        path.parent.mkdir(parents=True,exist_ok=True);pd.DataFrame(frame).to_csv(path,index=False,**kwargs)
    def settings(name):
        path=clone/'tasks'/name/'config.json';cfg=json.loads(path.read_text());cfg.update(epochs=1,batch_size=6,device='cpu');cfg['analysis_samples']=2;return path,cfg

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
    dump(path,cfg)

    path,cfg=settings('metabolite_prediction');base=source/cfg['data_root'];base.mkdir(parents=True)
    taxa=[f'Genus{i}_species' for i in range(len(features))]
    pd.DataFrame(counts.T,index=taxa,columns=samples).rename_axis('# Feature / Sample').to_csv(base/'microbiome_PRISM.csv')
    targets=np.log1p(counts[:,:4])
    pd.DataFrame(targets.T,index=['peak_'+str(i) for i in range(4)],columns=samples).rename_axis('# Feature / Sample').to_csv(base/'metabolome_PRISM.csv')
    save(base/'metabolome_annotation.csv',{'Metabolomic Feature':['peak_'+str(i) for i in range(4)]});dump(path,cfg)

    path,cfg=settings('temporal_dynamics');base=source/cfg['prepared_root']/'inputs/cocoa'
    metadata=dict(sample_id=samples,subject_id=['child_'+str(i//5) for i in range(30)],age_months=[6+6*(i%4) for i in range(30)],visit_label=[cfg['stage_order'][i%4] for i in range(30)],phenotype=[cfg['phenotype_order'][i%3] for i in range(30)])
    save(base/'cohort_metadata.csv',metadata)
    save(source/cfg['state_labels'],dict(sample_id=samples,gmt_label=[cfg['state_order'][i%2] for i in range(30)]))
    dump(source/cfg['split_manifest'].format(seed=42),{'splits':{name:{'sample_ids':part} for name,part in [('train',samples[:15]),('validation',samples[15:20]),('test',samples[20:])]}})
    frame=pd.DataFrame(counts,columns=['f'+str(i) for i in range(20)]);frame.insert(0,'sample_id',samples)
    save(base/'counts.csv',frame);save(base/'source_counts.csv',frame)
    save(base/'taxonomy.csv',dict(feature_id=['f'+str(i) for i in range(20)],taxonomy_path=features))
    save(base/'source_taxonomy.csv',dict(source_feature_id=['f'+str(i) for i in range(20)],feature_id=['f'+str(i) for i in range(20)]));dump(path,cfg)

    path,cfg=settings('community_reconstruction');codes=cfg['strain_codes'];rng=np.random.default_rng(42)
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
    save(source/cfg['taxonomy'],dict(strain_code=codes,paper_species=['Species '+str(i) for i in range(15)],model_taxonomy=features[:15]));dump(path,cfg)
    save(source/cfg['split_table'].format(seed=42),[dict(assembly_id=assembly,split='train' if i<18 else 'validation' if i<24 else 'test') for i,assembly in enumerate(sorted(memberships))],sep='\t')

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
    dump(path,cfg)

    path,cfg=settings('representation');cfg['abundance']='fixtures/representation.csv';frame=pd.DataFrame(counts,columns=features);frame.insert(0,'Sample',samples);save(source/cfg['abundance'],frame);dump(path,cfg)

    spec=importlib.util.spec_from_file_location('paper_cli',clone/'run.py');cli=importlib.util.module_from_spec(spec);spec.loader.exec_module(cli)
    checks=[]
    names=('disease_transfer','metabolite_prediction','temporal_dynamics','community_reconstruction','fmt_reassembly','representation')
    for name in names:
        cfg=json.loads((clone/'tasks'/name/'config.json').read_text())
        for mode in cfg['modes']:
            for stage in ('prepare','run','summarize'):
                with arguments([stage,'--task',str(clone/'tasks'/name),'--mode',mode,'--seed','42','--device','cpu']): cli.main()
            out=clone/'tasks'/name/'outputs'/mode/'seed_42';metrics=pd.read_csv(out/'metrics.tsv',sep='\t')
            assert len(metrics)>0 and np.isfinite(metrics.value.to_numpy()).all()
            assert (out/'model.pt').is_file() if name!='representation' else (out/'embeddings.npy').is_file()
            if name=='community_reconstruction' and mode=='interactions': assert len(pd.read_csv(out/'interactions.tsv',sep='\t'))==210
            if name=='temporal_dynamics' and mode=='transition': assert len(pd.read_csv(out/'transitions.tsv',sep='\t'))>0
            extra={('metabolite_prediction','associations'):'associations.tsv',('fmt_reassembly','network'):'network.tsv',('fmt_reassembly','attention'):'attention.tsv',('representation','reconstruction'):'masked_reconstruction.tsv',('representation','robustness'):'robustness.tsv'}.get((name,mode))
            if extra:
                frame=pd.read_csv(out/extra,sep='\t');assert len(frame)>0
                if name=='fmt_reassembly' and mode=='attention': assert np.allclose(frame.K,frame[['C_cooccurrence','C_taxonomy','C_abundance']].sum(axis=1))
            checks.append(dict(task=name,mode=mode,status='passed',native_cohort_adapter=True))
            print('mode_passed '+name+'/'+mode,flush=True)
    burden=source/'fixtures/burden.tsv'
    save(burden,[dict(seed=42,sample_id=s,label='label_'+str(j),y_true=int((i+j)%3==0),prediction=int((i+j)%4==0)) for i,s in enumerate(samples) for j in range(10)],sep='\t')
    clinical=source/'fixtures/clinical.tsv'
    save(clinical,[dict(sample_id=s,subject_id=s,genus_key='genus_'+str(j),abundance=float(counts[i,j]),C_cooccurrence=float(counts[i,j]/counts[i].sum()),auc_glucose=float(i),phenotype_class='group_'+str(i%5)) for i,s in enumerate(samples) for j in range(20)],sep='\t')
    for name,mode,inputfile in [('disease_classification','burden',burden),('keystoneness','clinical',clinical)]:
        for stage in ('prepare','run','summarize'):
            with arguments([stage,'--task',str(clone/'tasks'/name),'--mode',mode,'--input',str(inputfile)]): cli.main()
        result=clone/'tasks'/name/'outputs'/mode/('burden_summary.tsv' if mode=='burden' else 'associations.tsv')
        assert len(pd.read_csv(result,sep='\t'))>0
        checks.append(dict(task=name,mode=mode,status='passed',native_cohort_adapter=True))
        print('mode_passed '+name+'/'+mode,flush=True)
    return dict(status='passed',mode_checks=checks,model='random small research backbone with registered frozen priors',data='synthetic native-format cohort fixtures',real_cohort_training=False,plots_executed=False,github_operations=False)

def main():
    paper=Path(__file__).resolve().parents[1];research=paper.parent
    from importlib.util import spec_from_file_location,module_from_spec
    spec=spec_from_file_location('old_smoke',paper/'validation/smoke.py');old=module_from_spec(spec);spec.loader.exec_module(old)
    before=old.snapshot(paper);report={'status':'failed'}
    try:
        with tempfile.TemporaryDirectory(prefix='gutmim_remaining_smoke_') as directory: report=run_checks(paper,research,Path(directory))
    finally:
        report['temporary_copy_removed']=True
        report['pilot_source_unchanged']=old.snapshot(paper)==before
        (paper/'manifests/remaining_runtime_checks.json').write_text(json.dumps(report,indent=2)+'\n')
    assert report['pilot_source_unchanged'];print('remaining_smoke=passed',flush=True)

if __name__=='__main__': main()
