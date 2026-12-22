"""Check Python dependencies and existing research inputs before submitting a task."""
import argparse
import importlib.util
import json
import os
from pathlib import Path

PAPER=Path(__file__).resolve().parent
TASKS=('disease_classification','disease_transfer','metabolite_prediction','temporal_dynamics','community_reconstruction','fmt_reassembly','representation','keystoneness')

def required(task,cfg):
    if task=='disease_classification':
        base='downstream/disease_phenotyping/multilabel_classification'
        return [base+'/runs/prepared_inputs.pt',base+'/runs/split_manifest.json',base+'/runs/single_label/prepared_inputs.pt','data/eval_data/split_manifest.json','data/eval_data/single_label_tasks.tsv']
    if task=='disease_transfer':
        sources=cfg['sources'];return [s+'/runs/prepared_inputs.pt' for s in sources.values()]+[sources['cohort']+'/tables/process/split_manifest.json',sources['disease']+'/runs/split_manifest.json']
    if task=='metabolite_prediction':return [cfg['data_root']+'/'+s for s in ('microbiome_PRISM.csv','metabolome_PRISM.csv','metabolome_annotation.csv')]
    if task=='temporal_dynamics':return [cfg['prepared_root']+'/inputs/cocoa/'+s for s in ('cohort_metadata.csv','counts.csv','taxonomy.csv','source_counts.csv','source_taxonomy.csv')]+[cfg['state_labels'],cfg['split_manifest'].format(seed=cfg['seed'])]
    if task=='community_reconstruction':return [cfg['abundance'],cfg['taxonomy'],cfg['split_table'].format(seed=cfg['seed'])]
    if task=='fmt_reassembly':return [cfg['data_root']+'/'+s for s in ('gutbugs_metaphlan_table.tsv','gutbugs_sampledata.tsv')]
    if task=='representation':return [cfg['abundance']]
    return ['data/evaluation/T2D_progression/PRJNA541332/'+s for s in ('asv_table.csv','label.csv','PRJNA541332_metadata.csv')]

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--task',choices=TASKS,required=True)
    parser.add_argument('--research-root',type=Path,default=Path(os.environ.get('GUTMIM_RESEARCH_ROOT',PAPER.parent)))
    args=parser.parse_args();root=args.research_root;missing=[]
    for module in ('torch','numpy','pandas','scipy','sklearn','yaml','einops','performer_pytorch'):
        if importlib.util.find_spec(module) is None:missing.append('Python package: '+module)
    cfg=json.loads((PAPER/'tasks'/args.task/'config.json').read_text())
    paths=['model/task_adaptation.py','downstream/robust_representations/model_contract.json']+required(args.task,cfg)
    contract=root/'downstream/robust_representations/model_contract.json'
    if contract.is_file():
        data=json.loads(contract.read_text())
        for key in ('checkpoint','config','taxonomy_pool_manifest','taxonomy_asset','data_task_vocabulary','cooccurrence_asset','cooccurrence_corpus_manifest'):
            if key in data:paths.append(data[key])
    for relative in paths:
        if not (root/relative).is_file():missing.append('Research input: '+relative)
    if missing:
        for message in missing:print('MISSING '+message)
        raise SystemExit(1)
    print(args.task+': Python dependencies and required research inputs are available.')

if __name__=='__main__':main()
