import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score,f1_score,mean_absolute_error,roc_auc_score
from common import experiment as ex
from common.cohorts import temporal
from tasks.temporal_dynamics._impl.fit import _fit_gutmim_task
from tasks.temporal_dynamics._impl.readouts import (_class_spec,_validate_joint_probabilities,
    _three_fold_subjects,_development_score,_within_age_ad_score,_fit_health_reference,
    _patient_readout_rows,_clinical_complete_rows,_fit_clinical_logistic,JOINT_CLASS_NAMES)
NAME='temporal_dynamics'
def prepare(args):ex.prepare(NAME,args,temporal)
def run(args):
    cfg=ex.settings(NAME,args)
    if cfg['mode']=='transition':ex.reuse(NAME,args,'stage');return
    out=ex.location(NAME,cfg);data=torch.load(out/'prepared.pt',map_location='cpu',weights_only=False)
    ctx=ex.context(cfg);device=ex.device(cfg);metadata=data['metadata'];split=data['split']
    ex.check_partitions(split,data['groups']);development=cfg['mode']=='development'
    target=_class_spec(metadata)[0] if development else np.asarray(data['y'])[:,1].astype(int)
    width=8 if development else 2
    prediction=np.full((len(target),width),np.nan)
    runs=_three_fold_subjects(metadata,np.asarray(split['fit']),cfg['seed']) if development else []
    runs=[(fit,held,cfg['seed']+i+1,f'training_fold_{i+1}') for i,(fit,held) in enumerate(runs)]
    runs.append((split['fit'],split['validation']+split['test'],cfg['seed'],'final'))
    for fit,held,seed,label in runs:
        # The final model is evaluated on validation/test; training rows use subject OOF models.
        values,_=_fit_gutmim_task('gutmim',metadata,data['feature_names'],data['raw_values'],target,
            fit,split['validation'],task='classification',seed=seed,device=device,
            checkpoint_path=out/'models'/f'{label}.pt',num_classes=width,context=ctx,settings=cfg)
        prediction[held]=values[held]
    keep=np.arange(len(target)) if development else np.asarray(split['validation']+split['test'])
    if not np.isfinite(prediction[keep]).all():raise ValueError('missing COCOA predictions')
    np.savez_compressed(out/'predictions.npz',values=prediction[keep],indices=keep,
        phase=np.asarray(['train' if i in split['fit'] else 'validation' if i in split['validation'] else 'test' for i in keep]))
    torch.save({'base_checkpoint_sha256':ctx['model_asset_sha256']},out/'model.pt')
def summarize(args):
    cfg=ex.settings(NAME,args);out=ex.location(NAME,cfg);data=torch.load(out/'prepared.pt',map_location='cpu',weights_only=False)
    with np.load(out/'predictions.npz') as b:values=b['values'];ix=b['indices'];phase=b['phase']
    if cfg['mode']=='development':return development_readouts(cfg,out,data,values)
    truth=np.asarray(data['y'])[ix,1].astype(int);p=values.argmax(1);test=phase=='test'
    rows=[dict(sample_id=data['sample_ids'][i],subject_id=data['groups'][i],age_months=float(data['y'][i,0]),
        stage=data['stage_names'][truth[j]],predicted_stage=data['stage_names'][p[j]],probability_GMT2=float(values[j,1])) for j,i in enumerate(ix) if test[j]]
    ex.save_table(out/'predictions.tsv',rows)
    ex.save_table(out/'metrics.tsv',[dict(metric='stage_accuracy',value=accuracy_score(truth[test],p[test])),dict(metric='stage_macro_F1',value=f1_score(truth[test],p[test],average='macro',zero_division=0))])
    if cfg['mode']=='transition':
        pairs=[]
        for subject,part in pd.DataFrame(rows).groupby('subject_id'):
            visits=part.sort_values(['age_months','sample_id']).to_dict('records')
            for a,b in zip(visits,visits[1:]):
                pairs.append(dict(subject_id=subject,from_sample=a['sample_id'],to_sample=b['sample_id'],
                    observed_change=int(a['stage']!=b['stage']),predicted_change=int(a['predicted_stage']!=b['predicted_stage'])))
        if not pairs:raise ValueError('no adjacent observed test visits')
        ex.save_table(out/'transitions.tsv',pairs)
def development_readouts(cfg,out,data,p):
    p=_validate_joint_probabilities(p,len(data['sample_ids']));meta=data['metadata'];train=data['split']['fit']
    healthy=meta.phenotype.astype(str).eq('healthy').to_numpy();score=np.asarray([_development_score(x)[0] for x in p])
    refs={subject:_fit_health_reference(score,meta,train,healthy,excluded_subject=subject,
        shrinkage=cfg['calibration_shrinkage'],floor_fraction=cfg['calibration_floor_fraction']) for subject in meta.iloc[train].subject_id.unique()}
    global_ref=_fit_health_reference(score,meta,train,healthy,excluded_subject=None,
        shrinkage=cfg['calibration_shrinkage'],floor_fraction=cfg['calibration_floor_fraction'])
    rows=[]
    for i,item in meta.iterrows():
        split='train' if i in train else 'validation' if i in data['split']['validation'] else 'test'
        ref=(refs[str(item.subject_id)] if split=='train' else global_ref)[str(item.visit_label)]
        deviation=score[i]-ref['center'];z=deviation/ref['scale'] if ref['scale']>0 else np.nan
        rows.append(dict(sample_id=str(item.sample_id),subject_id=str(item.subject_id),split=split,
            fit_scope='training_subject_out_of_fold' if split=='train' else 'outer_'+split,
            age_months=float(item.age_months),visit_label=str(item.visit_label),phenotype=str(item.phenotype),
            predicted_age=float(score[i]),deviation_months=float(deviation),deviation_z=float(z),
            within_age_ad_score=_within_age_ad_score(p[i],str(item.visit_label))))
    frame=pd.DataFrame(rows)
    # Process fields remain internal; plotting tables contain only their useful identifiers/readouts.
    ex.save_table(out/'predictions.tsv',frame.loc[frame.split=='test'].drop(columns=['split','fit_scope']))
    ex.save_table(out/'joint_probabilities.tsv',[dict(sample_id=data['sample_ids'][i],**dict(zip(JOINT_CLASS_NAMES,p[i]))) for i in range(len(p))])
    test=np.asarray(data['split']['test']);target=_class_spec(meta)[0]
    metrics=[dict(metric='joint_accuracy',value=accuracy_score(target[test],p[test].argmax(1))),dict(metric='age_MAE',value=mean_absolute_error(meta.iloc[test].age_months,score[test]))]
    train_people=_patient_readout_rows(frame,data['reference'],split='train',score_scope='training_subject_out_of_fold')
    test_people=_patient_readout_rows(frame,data['reference'],split='test',score_scope='outer_test')
    clinical=[]
    for variant in ('baseline_covariates','current_deviation','history_increment'):
        fitting=train_people.loc[_clinical_complete_rows(train_people,variant)]
        testing=test_people.loc[_clinical_complete_rows(test_people,variant)]
        if fitting.ad_outcome.nunique()<2 or testing.empty:continue
        prob,_=_fit_clinical_logistic(fitting,testing,variant,seed=cfg['seed'],logistic_c=cfg['clinical_logistic_c'],class_weight='balanced')
        clinical.extend(dict(subject_id=r.subject_id,readout=variant,observed=int(r.ad_outcome),probability_ad=float(v)) for r,v in zip(testing.itertuples(),prob))
    if clinical:ex.save_table(out/'clinical_predictions.tsv',clinical)
    ex.save_table(out/'metrics.tsv',metrics)
