"""Run the paper experiments with the installed GutMIM package."""
import argparse
import importlib
import os
from pathlib import Path
import shutil
import subprocess
import sys
from common.options import add_task_arguments

TASKS=('disease_classification','disease_transfer','metabolite_prediction','community_reconstruction','temporal_dynamics','fmt_reassembly','representation','keystoneness')

def build_parser(argv=None):
    values = list(sys.argv[1:] if argv is None else argv)
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('task',choices=TASKS)
    parser.add_argument('--stage',choices=['all','prepare','run','summarize','plot'],default='all')
    parser.add_argument('--model',type=Path)
    parser.add_argument('--data-root',type=Path)
    parser.add_argument('--output',type=Path)
    parser.add_argument('--mode')
    parser.add_argument('--seed',type=int)
    parser.add_argument('--label-mode',choices=['single','multilabel'],default='multilabel')
    parser.add_argument('--input')
    if values and values[0] in TASKS:
        add_task_arguments(parser, values[0])
    return parser

def main(argv=None):
    parser = build_parser(argv)
    args = parser.parse_args(argv)
    for key,value in [('GUTMIM_MODEL_DIR',args.model),('GUTMIM_DATA_ROOT',args.data_root),('GUTMIM_OUTPUT_DIR',args.output)]:
        if value is not None:os.environ[key]=str(value.expanduser().resolve())
    from common.io import task_root,output_root,config
    if args.stage=='plot':
        executable=shutil.which('Rscript')
        if executable is None:parser.error('plotting requires Rscript')
        env=dict(os.environ,GUTMIM_TASK_OUTPUT=str(output_root(args.task)))
        if args.task=='disease_classification':env['GUTMIM_TASK_MODE']=args.mode or ''
        command=[executable,str(task_root(args.task)/'plot.R')]
        if args.task not in ('disease_classification','keystoneness'):
            cfg=config(args.task,args);command.extend([args.mode or cfg['default_mode'],str(args.seed if args.seed is not None else cfg['seed'])])
        subprocess.run(command,check=True,env=env)
        return
    if args.task in ('disease_classification','keystoneness'):
        allowed={None,'burden'} if args.task=='disease_classification' else {None,'clinical'}
        if args.mode not in allowed:parser.error('unsupported analysis mode')
    classification=args.task=='disease_classification' and args.mode is None
    if classification and args.seed is not None and args.seed not in config(args.task,args)['seeds']:parser.error('seed is absent from the paper protocol')
    if args.input and not (args.task=='disease_classification' and args.mode=='burden' or args.task=='keystoneness' and args.mode=='clinical'):parser.error('--input is for burden or clinical analysis')
    module=importlib.import_module('tasks.'+args.task+'.pipeline')
    if args.stage!='all':
        getattr(module,args.stage)(args)
        return
    selected_seed=args.seed
    module.prepare(args)
    if classification:
        seeds=[selected_seed] if selected_seed is not None else config(args.task,args)['seeds']
        for seed in seeds:
            args.seed=seed;module.run(args)
        if selected_seed is not None:
            print('Per-seed predictions: '+str(output_root(args.task)))
            print('Use --stage summarize after all configured seeds finish.')
            return
    else:module.run(args)
    module.summarize(args)
    print('Results: '+str(output_root(args.task)))

if __name__=='__main__':main()
