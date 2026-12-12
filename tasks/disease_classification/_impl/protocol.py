from __future__ import annotations
METHODS = ('GutMIM-FT', 'GutMIM-Rand', 'MGM', 'MGM2', 'Waypoint', 'GutFormer', 'DeepPhylo', 'PhyloSpec', 'DeepMicro', 'DeepBiome', 'GIMIC-kNN', 'RF', 'Taxa-PA-LR')
DISPLAY_NAMES = {method: method for method in METHODS}
DISPLAY_NAMES.update({'GutFormer': 'GUT-FORMer', 'PhyloSpec': 'Phylo-Spec', 'Taxa-PA-LR': 'P/A-LR'})
METHOD_COLORS = {'GutMIM-FT': '#D85B4B', 'GutMIM-Rand': '#8B969C', 'MGM': '#8878A8', 'MGM2': '#A99582', 'Waypoint': '#8394B2', 'GutFormer': '#4E8CA3', 'DeepPhylo': '#6F8796', 'PhyloSpec': '#B49B55', 'DeepMicro': '#B78394', 'DeepBiome': '#A4A96F', 'GIMIC-kNN': '#4F918F', 'RF': '#8AA18D', 'Taxa-PA-LR': '#355C7D'}
REUSE_METHODS = ('GutMIM-FT', 'GutMIM-Rand', 'MGM2', 'GutFormer', 'DeepPhylo', 'DeepMicro', 'DeepBiome', 'GIMIC-kNN', 'RF')
RETRAIN_METHODS = ('MGM', 'Waypoint', 'PhyloSpec', 'Taxa-PA-LR')
SEEDS = (42, 43, 44)
RADAR_METRICS = ('LRAP', 'Precision', 'Recall', 'Jaccard', 'Complete detection', 'Exact match')
LOCKED_SPLIT_SHA256 = '023f9e9e8e0720c53fe2cfe530de1e99c51ee433ca1f469ef14123a691c69eab'

def registry_rows():
    return [{'method': method, 'display_name': DISPLAY_NAMES[method], 'display_order': index + 1, 'color': METHOD_COLORS[method]} for index, method in enumerate(METHODS)]
