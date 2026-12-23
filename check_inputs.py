"""Check Python dependencies and cohort inputs and the public GutMIM bundle before submitting a task."""
import argparse
import importlib.util
import json
import os
from pathlib import Path

PAPER=Path(__file__).resolve().parent
TASKS=('disease_classification','disease_transfer','metabolite_prediction','temporal_dynamics','community_reconstruction','fmt_reassembly','representation','keystoneness')

def required(task,cfg,mode=None):
    if task=='disease_classification':
        base='downstream/disease_phenotyping/multilabel_classification'
        return [base+'/runs/prepared_inputs.pt',base+'/runs/split_manifest.json',base+'/runs/single_label/prepared_inputs.pt','data/eval_data/split_manifest.json','data/eval_data/single_label_tasks.tsv']
    if task=='disease_transfer':
        sources=cfg['sources'];return [s+'/runs/prepared_inputs.pt' for s in sources.values()]+[sources['cohort']+'/tables/process/split_manifest.json',sources['disease']+'/runs/split_manifest.json']
    if task=='metabolite_prediction':return [cfg['data_root']+'/'+s for s in ('microbiome_PRISM.csv','metabolome_PRISM.csv','metabolome_annotation.csv')]
    if task=='temporal_dynamics':return [cfg['prepared_root']+'/inputs/cocoa/'+s for s in ('cohort_metadata.csv','counts.csv','taxonomy.csv','source_counts.csv','source_taxonomy.csv')]+[cfg['state_labels'],cfg['split_manifest'].format(seed=cfg['seed'])]
    if task=='community_reconstruction':return [cfg['abundance'],cfg['taxonomy'],cfg['topology'],cfg['split_table'].format(seed=cfg['seed'])]
    if task=='fmt_reassembly':return [cfg['data_root']+'/'+s for s in ('gutbugs_metaphlan_table.tsv','gutbugs_sampledata.tsv')]
    if task=='representation':
        if mode=='context':return [cfg['context_samples'],cfg['context_token_manifest']]
        keys={'embedding':'abundance','context':'context_samples','ecology':'ecological_cases','robustness':'technical_cases','reconstruction':'validation_token_manifest'}
        return [cfg[keys[mode or cfg['default_mode']]]]
    return ['data/evaluation/T2D_progression/PRJNA541332/'+s for s in ('asv_table.csv','label.csv','PRJNA541332_metadata.csv')]

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--task',choices=TASKS,required=True)
    parser.add_argument('--mode')
    parser.add_argument('--config',type=Path)
    parser.add_argument('--seed',type=int)
    parser.add_argument('--data-root',type=Path,default=Path(os.environ.get('GUTMIM_DATA_ROOT',PAPER.parent)))
    parser.add_argument('--model-dir',type=Path,default=Path(os.environ.get('GUTMIM_MODEL_DIR',PAPER.parent/'GutMIM/pretrained/gutmim')))
    args=parser.parse_args();root=args.data_root;missing=[]
    for module in ('gutmim','torch','numpy','pandas','scipy','sklearn','yaml','einops','performer_pytorch'):
        if importlib.util.find_spec(module) is None:missing.append('Python package: '+module)
    cfg=json.loads((args.config or PAPER/'tasks'/args.task/'config.json').read_text())
    if args.seed is not None:cfg['seed']=args.seed
    if args.mode is not None and args.mode not in cfg.get('modes',{'disease_classification':['burden'],'keystoneness':['clinical']}.get(args.task,[])):parser.error('unsupported task mode')
    paths=required(args.task,cfg,args.mode)
    for relative in ('manifest.json','config.json','processing.json','model.pt','assets/pool.json','assets/nodes.json','assets/vocabulary.json','assets/taxonomy.pt','assets/cooccurrence.pt'):
        if not (args.model_dir/relative).is_file():missing.append('Model asset: '+relative)
    for relative in paths:
        if not (root/relative).is_file():missing.append('Cohort input: '+relative)
    if missing:
        for message in missing:print('MISSING '+message)
        raise SystemExit(1)
    print(args.task+': Python dependencies and required cohort inputs are available.')

if __name__=='__main__':main()
