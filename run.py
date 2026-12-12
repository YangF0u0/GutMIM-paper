import argparse,importlib
from common.io import task_root,source_root
def main():
    p=argparse.ArgumentParser()
    p.add_argument('stage',choices=['prepare','run','summarize'])
    p.add_argument('--task',required=True)
    p.add_argument('--seed',type=int)
    p.add_argument('--label-mode',choices=['single','multilabel'],default='multilabel')
    p.add_argument('--input')
    p.add_argument('--config')
    p.add_argument('--mode')
    p.add_argument('--device',choices=['auto','cpu','cuda'])
    p.add_argument('--epochs',type=int)
    p.add_argument('--batch-size',type=int)
    p.add_argument('--learning-rate',type=float)
    a=p.parse_args()
    task=__import__('pathlib').Path(a.task).resolve().name
    if task not in {'temporal_dynamics', 'disease_classification', 'community_reconstruction', 'representation', 'metabolite_prediction', 'disease_transfer', 'fmt_reassembly', 'keystoneness'}:p.error('unknown task')
    if __import__('pathlib').Path(a.task).resolve()!=task_root(task).resolve():p.error('task path must point inside this pilot')
    if a.seed is not None and a.seed not in __import__('common.io',fromlist=['config']).config('disease_classification')['seeds'] and task=='disease_classification':p.error('seed not in paper protocol')
    if task in {'disease_classification','keystoneness'}:
        allowed={None,'burden'} if task=='disease_classification' else {None,'clinical'}
        if a.mode not in allowed:p.error('unsupported analysis mode; classification uses --label-mode for single/multilabel')
        if any(getattr(a,key) is not None for key in ('config','device','epochs','batch_size','learning_rate')):p.error('these overrides apply to the six new experiment tasks')
    if a.input is not None and not (task=='disease_classification' and a.mode=='burden' or task=='keystoneness' and a.mode=='clinical'):p.error('--input is for burden or clinical analysis; other inputs belong in --config')
    source_root()
    module=importlib.import_module('tasks.'+task+'.pipeline')
    getattr(module,a.stage)(a)
if __name__=='__main__':main()
