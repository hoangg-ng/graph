"""PCA embedding (Wang et al., arXiv 2411.11448, Eq. 2).

Each day of a sensor is a 288-step curve of its normalised flow, projected on the first k = 8 principal components of
the seen sensors' days. The per-day projections feed identity.WindowIdentity(kind='pca'), which averages them over the
stored days, so the PCA embedding gets the same window training, prior and evaluation windows as NRSI.
"""
import numpy as np


def daily_projections(data, s0, D, spd, mask, k=8):
    """data: normalised model input (T, N, C), channel 0 = flow; days [s0, s0 + D * spd). Returns (D, N, k)."""
    N = data.shape[1]
    Z = data[s0:s0 + D * spd, :, 0].astype(np.float64).reshape(D, spd, N).transpose(0, 2, 1)   # (D, N, 288)
    X = Z[:, mask].reshape(-1, spd); mu5 = X.mean(0)
    _, _, Vt = np.linalg.svd(X - mu5, full_matrices=False)
    return (Z - mu5) @ Vt[:k].T
