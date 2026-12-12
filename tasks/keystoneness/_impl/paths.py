from common.io import source_root,task_root
PROJECT_ROOT=source_root()
ANALYSIS_ROOT=PROJECT_ROOT/"downstream/keystoneness_mechanisms"
DATA_ROOT=task_root("keystoneness")/"outputs/prepared"
GUTMIM_ARTIFACTS=task_root("keystoneness")/"outputs/results"
RESULTS_DISCOVERY=task_root("keystoneness")/"outputs/results/analysis/discovery"
RESULTS_BRANCHES=task_root("keystoneness")/"outputs/results/analysis/branches"
