"""Minimal plotting-table exports. Audit metadata belongs outside data tables."""
from pathlib import Path
import csv
SCHEMAS = {'single_label_macro_summary.tsv': ['method', 'seed', 'single_label_macro_auroc', 'single_label_macro_average_precision'], 'single_label_per_disease_metrics.tsv': ['disease', 'method', 'seed', 'auroc', 'average_precision'], 'multilabel_per_disease_metrics.tsv': ['method', 'seed', 'disease', 'auroc', 'average_precision'], 'multilabel_summary.tsv': ['method', 'seed', 'full_ten_label_macro_auroc', 'full_ten_label_macro_average_precision', 'common_axis_macro_auroc', 'common_axis_macro_average_precision'], 'multilabel_radar_metrics.tsv': ['method', 'seed', 'metric', 'value'], 'genus_phenotype_direction.tsv': ['genus_key', 'genus_name', 'phenotype_class', 'rank_biserial', 'S'], 'genus_direction_aligned_decomposition.tsv': ['genus_key', 'genus_name', 'branch', 'segment_value'], 'cooccurrence_background_fitted.tsv': ['background_group', 'standardized_log10_abundance', 'relative_abundance_percent', 'fit', 'ci95_low', 'ci95_high'], 'cooccurrence_background_samples.tsv': ['sample_id', 'relative_abundance_percent', 'homa_ir', 'standardized_log10_abundance', 'background_shannon', 'background_group'], 'cooccurrence_background_statistics.tsv': ['n_low', 'n_high', 'slope_low', 'slope_high', 'slope_difference', 'ci95_low', 'ci95_high', 'interaction_p'], 'abundance_relative_carrier_samples.tsv': ['genus_key', 'genus_name', 'sample_id', 'phenotype_class', 'auc_glucose', 'relative_abundance_percent'], 'escherichia_shigella_relative_glucose_statistics.tsv': ['genus_name', 'analysis', 'n', 'spearman_rho', 'p_value', 'log10_abundance_q1', 'log10_abundance_q3', 'log10_abundance_lower', 'log10_abundance_upper', 'auc_q1', 'auc_q3', 'auc_lower', 'auc_upper'], 'gemella_detection_comparisons.tsv': ['phenotype_class', 'reference_class', 'p_raw', 'p_holm'], 'gemella_detection_rates.tsv': ['phenotype_class', 'genus_name', 'detected_subjects', 'total_subjects', 'detection_rate', 'wilson_low', 'wilson_high'], 'score_agreement_summary.tsv': ['method_a', 'method_b', 'n_shared_qualified_genera', 'spearman_rho', 'p_value'], 'reference_set_summary.tsv': ['method', 'reference_set', 'requested_k', 'intersection_n', 'union_n', 'jaccard', 'hit_fraction'], 'paired_genus_scores.tsv': ['genus_key', 'genus_name', 'method', 'score']}
METHOD_NAMES = {'GutFormer': 'GUT-FORMer', 'PhyloSpec': 'Phylo-Spec', 'Taxa-PA-LR': 'P/A-LR', 'GutMIM-K': 'GutMIM', 'GutMIM-S': 'GutMIM', 'Top-down identification': 'EPI'}

METHOD_NAMES.update({'Gut-Former': 'GUT-FORMer', 'Uncorrected': 'Original', 'MGMAdapter': 'MGM', 'gEPICS-AllowedLeakage': 'gEPICS'})

def schema_name(name):
    name=Path(name).name
    for known in SCHEMAS:
        if name==known or name.endswith('_'+known): return known
    raise ValueError('unregistered plot table: '+name)

def clean_rows(name,rows):
    schema=schema_name(name);columns=SCHEMAS[schema];result=[]
    for original in rows:
        row=dict(original)
        if 'genus_name' in row and row.get('display_name'): row['genus_name']=row['display_name']
        if schema=='reference_set_summary.tsv' and 'method_id' in row: row['method']=row['method_id']
        if schema=='paired_genus_scores.tsv':
            if 'score' in row:
                result.append({column:row[column] for column in columns})
                continue
            for field,method in [('GutMIM_K','GutMIM'),('RF_SHAP','RF-SHAP'),('DKI','DKI')]:
                result.append(dict(genus_key=row['genus_key'],genus_name=row['genus_name'],method=method,score=row[field]))
            continue
        for key in ('method','method_a','method_b'):
            if key in row:row[key]=METHOD_NAMES.get(row[key],row[key])
        result.append({column:row[column] for column in columns})
    return result

def export_table(path,rows):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    rows=clean_rows(path.name,rows)
    with path.open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=SCHEMAS[schema_name(path.name)],delimiter='\t',lineterminator='\n')
        writer.writeheader();writer.writerows(rows)

def export_analysis(source,target):
    for relative in ('discovery/genus_phenotype_direction.tsv','branches/genus_direction_aligned_decomposition.tsv'):
        with (Path(source)/relative).open() as stream: rows=list(csv.DictReader(stream,delimiter='\t'))
        export_table(Path(target)/relative,rows)
