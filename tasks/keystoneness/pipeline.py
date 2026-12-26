from common.io import output_root
from common.io import task_root, invoke, config, input_path
TASK = task_root('keystoneness')

def prepare(args):
    if getattr(args, 'mode', None) == 'clinical':
        from tasks.keystoneness._impl.clinical import prepare as action
        return action(args)
    from tasks.keystoneness._impl.prepare_impl import main
    cfg = config('keystoneness', args)
    values = ['--output-dir', output_root('keystoneness') / 'prepared/t2d/prepared_full_cohort']
    for key in ('abundance', 'labels', 'clinical', 'biosample'):
        values.extend(['--' + key, input_path(cfg[key])])
    for key in ('sample_column', 'patient_column'):
        values.extend(['--' + key.replace('_', '-'), cfg[key]])
    invoke(main, values)

def run(args):
    if getattr(args, 'mode', None) == 'clinical':
        from tasks.keystoneness._impl.clinical import run as action
        return action(args)
    from tasks.keystoneness._impl.training import main as train
    from tasks.keystoneness._impl.scoring import main as score
    checkpoint = output_root('keystoneness') / 'models/t2d_full_cohort_five_class.pt'
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    prepared = output_root('keystoneness') / 'prepared/t2d/prepared_full_cohort'
    cfg = config('keystoneness', args)
    invoke(lambda: train(cfg), ['--input-dir', prepared, '--output', checkpoint, '--device', cfg['device']])
    invoke(score, ['--input-dir', prepared, '--checkpoint', checkpoint, '--device', cfg['device'], '--output', output_root('keystoneness') / 'results/sample_taxon_scores.tsv'])

def summarize(args):
    if getattr(args, 'mode', None) == 'clinical':
        from tasks.keystoneness._impl.clinical import summarize as action
        return action(args)
    from tasks.keystoneness._impl.aggregation import main as aggregate
    from tasks.keystoneness._impl.direction import main as direction
    from tasks.keystoneness._impl.decomposition import main as decompose
    invoke(aggregate)
    invoke(direction)
    invoke(decompose)
    from common.plot_tables import export_analysis
    export_analysis(output_root('keystoneness') / 'results/analysis', output_root('keystoneness') / 'tables')
