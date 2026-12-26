from common.io import output_root
import json
from pathlib import Path
import pandas as pd
from common.io import source_root, task_root, config, read_tsv, invoke, sha256_file, input_path
TASK = task_root('disease_classification')
SOURCE = source_root() / 'downstream/disease_phenotyping/multilabel_classification'

def prepare(args):
    if getattr(args, 'mode', None) == 'burden':
        from tasks.disease_classification._impl.burden import prepare as action
        return action(args)
    cfg = config('disease_classification', args)
    keys = ('single_label_inputs', 'single_label_splits', 'single_label_tasks') if getattr(args, 'label_mode', 'multilabel') == 'single' else ('prepared_inputs', 'split_manifest')
    for key in keys:
        if not input_path(cfg[key]).is_file():
            raise FileNotFoundError(input_path(cfg[key]))

def run(args):
    if getattr(args, 'mode', None) == 'burden':
        from tasks.disease_classification._impl.burden import run as action
        action(args)
        return None
    cfg = config('disease_classification', args)
    if args.seed is None:
        raise ValueError('specify a seed from the paper protocol')
    if args.label_mode == 'multilabel':
        from tasks.disease_classification._impl.training import main
        invoke(lambda: main(cfg), ['--method', 'GutMIM-FT', '--seed', args.seed, '--prepared-inputs', input_path(cfg['prepared_inputs']), '--split-manifest', input_path(cfg['split_manifest']), '--output-root', output_root('disease_classification') / 'models/multilabel'])
    else:
        from tasks.disease_classification._impl.single_label import run_task
        table = input_path(cfg['single_label_tasks'])
        jobs = [r for r in read_tsv(table) if r['method'] == 'GutMIM-FT' and int(r['seed']) == args.seed]
        if not jobs:
            raise ValueError('no locked single-label tasks for selected seed')
        for job in jobs:
            run_task(job, table, config_values=cfg)

def summarize(args):
    cfg = config('disease_classification', args)
    if getattr(args, 'mode', None) == 'burden':
        from tasks.disease_classification._impl.burden import summarize as action
        return action(args)
    if args.label_mode == 'single':
        from tasks.disease_classification._impl.data import stable_slug, write_tsv
        from common.metrics import binary_oof_metrics, macro_mean
        frozen = task_root('disease_classification').parents[1] / 'figures/source_data'
        templates = [r for r in read_tsv(frozen / 'fig03a_single_label_per_disease_metrics.tsv') if r['method'] == 'GutMIM-FT']
        macros = [r for r in read_tsv(frozen / 'fig03a_single_label_macro_summary.tsv') if r['method'] == 'GutMIM-FT']
        per = []
        values = {}
        split = json.loads(input_path(cfg['single_label_splits']).read_text())
        for row in templates:
            row = dict(row)
            seed = int(row['seed'])
            disease = row['disease']
            if pd.notna(pd.to_numeric(row['auroc'], errors='coerce')):
                root = output_root('disease_classification') / 'models/single_label' / stable_slug(disease) / 'GutMIM-FT' / f'seed_{seed}'
                manifest = json.loads((root / 'run_manifest.json').read_text())
                pred = root / 'predictions.tsv'
                if sha256_file(pred) != manifest['prediction_sha256']:
                    raise ValueError('OOF prediction hash mismatch')
                records = read_tsv(pred)
                expected = {str(s) for fold in split['diseases'][disease]['folds'] for s in fold['test_ids']}
                if len(records) != len(expected) or {r['sample_id'] for r in records} != expected:
                    raise ValueError('OOF coverage differs from locked split')
                truth = [int(r['y_true']) for r in records]
                score = [float(r['score']) for r in records]
                row.update(binary_oof_metrics(truth, score))
                values[disease, seed] = (row['auroc'], row['average_precision'])
            per.append(row)
        for row in macros:
            seed = int(row['seed'])
            axis = [d for (d, s) in values if s == seed]
            pairs = [values[d, seed] for d in axis]
            row['single_label_macro_auroc'] = macro_mean([v[0] for v in pairs])
            row['single_label_macro_average_precision'] = macro_mean([v[1] for v in pairs])
        out = output_root('disease_classification') / 'tables'
        out.mkdir(parents=True, exist_ok=True)
        from common.plot_tables import export_table
        export_table(out / 'single_label_per_disease_metrics.tsv', per)
        export_table(out / 'single_label_macro_summary.tsv', macros)
        return
    from tasks.disease_classification._impl.metrics import load_multilabel_context, validate_method_run, write_tsv, MODELS
    from tasks.disease_classification._impl.summary import compute_per_disease_and_summary
    context = load_multilabel_context(config_values=cfg)
    rows = []
    for seed in cfg['seeds']:
        rows.extend(validate_method_run('GutMIM-FT', seed, context, MODELS / 'GutMIM-FT' / f'seed_{seed}')['rows'])
    frame = pd.DataFrame(rows)
    for column in ('seed', 'fold', 'label_index', 'y_true', 'score', 'threshold', 'prediction'):
        frame[column] = pd.to_numeric(frame[column], errors='raise')
    (per, summary, _, _, radar, _) = compute_per_disease_and_summary(frame, context, 'pilot OOF')
    out = output_root('disease_classification') / 'tables'
    out.mkdir(parents=True, exist_ok=True)
    from common.plot_tables import export_table
    for (name, values) in [('multilabel_per_disease_metrics.tsv', per), ('multilabel_summary.tsv', summary), ('multilabel_radar_metrics.tsv', radar)]:
        export_table(out / name, values)
