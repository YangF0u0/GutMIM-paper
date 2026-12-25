from common.io import output_root
from common.io import source_root, task_root
PROJECT_ROOT = source_root()
ANALYSIS_ROOT = PROJECT_ROOT / 'downstream/keystoneness_mechanisms'
DATA_ROOT = output_root('keystoneness') / 'prepared'
GUTMIM_ARTIFACTS = output_root('keystoneness') / 'results'
RESULTS_DISCOVERY = output_root('keystoneness') / 'results/analysis/discovery'
RESULTS_BRANCHES = output_root('keystoneness') / 'results/analysis/branches'
