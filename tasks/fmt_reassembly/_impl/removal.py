import numpy as np

def remove_source(values, source_index):
    original = float(values[source_index])
    if original <= 0 or original >= 1:
        raise ValueError('Only a present non-unit source can be removed')
    result = np.asarray(values, dtype=np.float64).copy()
    result[source_index] = 0.0
    keep = np.ones(len(result), dtype=bool)
    keep[source_index] = False
    result[keep] /= 1.0 - original
    if not np.isclose(result.sum(), 1.0, atol=1e-07) or not np.allclose(result[keep] / result[keep].sum(), values[keep] / values[keep].sum(), atol=1e-07):
        raise ValueError('Removal changed ratios among retained genera')
    return result.astype(np.float32)
