import numpy as np
from scipy.spatial.distance import pdist, squareform


def u_center(distances):
    n = distances.shape[-1]
    if n < 4 or distances.shape[-2] != n:
        raise ValueError('Unbiased distance covariance needs square matrices and at least four samples')
    centered = distances - distances.sum(axis=-1, keepdims=True) / (n - 2) - distances.sum(axis=-2, keepdims=True) / (n - 2) + distances.sum(axis=(-2, -1), keepdims=True) / ((n - 1) * (n - 2))
    diagonal = np.arange(n)
    centered[..., diagonal, diagonal] = 0
    return centered

def associations(x, y):
    n = len(x)
    a = u_center(squareform(pdist(x, metric='euclidean')))
    x_variance = np.sum(a * a) / (n * (n - 3))
    scores = np.full(y.shape[1], np.nan, dtype=np.float64)
    if x_variance <= 1e-14:
        return scores
    for start in range(0, y.shape[1], 32):
        block = y[:, start:start + 32].T
        distances = np.abs(block[:, :, None] - block[:, None, :])
        b = u_center(distances)
        y_variance = np.einsum('kij,kij->k', b, b) / (n * (n - 3))
        covariance = np.einsum('ij,kij->k', a, b) / (n * (n - 3))
        valid = y_variance > 1e-14
        part = scores[start:start + len(block)]
        part[valid] = covariance[valid] / np.sqrt(x_variance * y_variance[valid])
    return scores
