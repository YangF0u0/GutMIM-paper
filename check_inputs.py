"""Check Python dependencies and cohort inputs and the public GutMIM bundle before running a task."""
import argparse
import importlib.util
import os
from pathlib import Path

from common.options import add_task_arguments, resolve_options
from run import TASKS

PAPER=Path(__file__).resolve().parent

def required(task,cfg,mode=None):
    if cfg.get('input_bundle'):return [cfg['input_bundle']]
    if task=='disease_classification':
        keys=('single_label_inputs','single_label_splits','single_label_tasks') if cfg.get('label_mode')=='single' else ('prepared_inputs','split_manifest')
        return [cfg[key] for key in keys]
    if task=='disease_transfer':
        mode=mode or cfg['default_mode'];source=cfg['sources'][mode]
        return [source+'/runs/prepared_inputs.pt',source+('/tables/process/split_manifest.json' if mode=='cohort' else '/runs/split_manifest.json')]
    if task=='metabolite_prediction':return [cfg['data_root']+'/'+s for s in ('microbiome_PRISM.csv','metabolome_PRISM.csv','metabolome_annotation.csv')]
    if task=='temporal_dynamics':return [cfg['prepared_root']+'/inputs/cocoa/'+s for s in ('cohort_metadata.csv','counts.csv','taxonomy.csv','source_counts.csv','source_taxonomy.csv')]+[cfg['state_labels'],cfg['split_manifest'].format(seed=cfg['seed'])]
    if task=='community_reconstruction':return [cfg['abundance'],cfg['taxonomy'],cfg['topology'],cfg['split_table'].format(seed=cfg['seed'])]
    if task=='fmt_reassembly':return [cfg['data_root']+'/'+s for s in ('gutbugs_metaphlan_table.tsv','gutbugs_sampledata.tsv')]
    if task=='representation':
        if mode=='context':return [cfg['context_samples'],cfg['context_token_manifest']]
        keys={'embedding':'abundance','context':'context_samples','ecology':'ecological_cases','robustness':'technical_cases','reconstruction':'validation_token_manifest'}
        return [cfg[keys[mode or cfg['default_mode']]]]
    return [cfg[key] for key in ('abundance','labels')] + [cfg['clinical']]

def build_parser(argv=None):
    import sys
    values = list(sys.argv[1:] if argv is None else argv)
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--task',choices=TASKS,required=True)
    parser.add_argument('--mode')
    parser.add_argument('--seed',type=int)
    parser.add_argument('--data-root',type=Path,default=Path(os.environ.get('GUTMIM_DATA_ROOT',Path.cwd())))
    parser.add_argument('--model-dir',type=Path,default=Path(os.environ.get('GUTMIM_MODEL_DIR',PAPER.parent/'GutMIM/pretrained/gutmim')))
    parser.add_argument('--label-mode', choices=('single','multilabel'), default='multilabel')
    selected=argparse.ArgumentParser(add_help=False)
    selected.add_argument('--task',choices=TASKS)
    task,_=selected.parse_known_args(values)
    if task.task:add_task_arguments(parser,task.task)
    return parser

def main(argv=None):
    parser=build_parser(argv)
    args=parser.parse_args(argv);root=args.data_root;missing=[]
    for module in ('gutmim','torch','numpy','pandas','scipy','sklearn','yaml','einops','performer_pytorch'):
        if importlib.util.find_spec(module) is None:missing.append('Python package: '+module)
    cfg=resolve_options(args.task,args);cfg['label_mode']=args.label_mode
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
