"""Correlated sampling through a Gaussian copula."""

import numpy as np
from numpy.typing import ArrayLike
from scipy.special import ndtr

from dcf_engine.core.dcf import FloatArray

_TOLERANCE = 1e-10
_EPS = np.finfo(np.float64).eps


def correlation_factor(matrix: ArrayLike, size: int) -> FloatArray:
    """Validate a correlation matrix and return ``L`` such that ``L @ L.T`` equals it.

    Uses Cholesky when the matrix is positive definite. Perfect correlations make it
    only semi-definite, where Cholesky fails, so those use an eigendecomposition.
    """
    corr = np.asarray(matrix, dtype=np.float64)
    if corr.shape != (size, size):
        raise ValueError(f"correlation matrix must be {size}x{size}, got shape {corr.shape}")
    if not np.isfinite(corr).all():
        raise ValueError("correlation matrix must contain only finite numbers")
    if not np.allclose(corr, corr.T, rtol=0, atol=_TOLERANCE):
        raise ValueError("correlation matrix must be symmetric")
    if not np.allclose(np.diag(corr), 1, rtol=0, atol=_TOLERANCE):
        raise ValueError("correlation matrix must have 1 on the diagonal")
    if (np.abs(corr) > 1 + _TOLERANCE).any():
        raise ValueError("correlations must be between -1 and 1")

    eigenvalues, eigenvectors = np.linalg.eigh(corr)
    if eigenvalues[0] < -_TOLERANCE:
        raise ValueError(
            "correlations contradict each other (the matrix is not positive semi-definite); "
            "move the strongest ones closer to 0"
        )
    if eigenvalues[0] > _TOLERANCE:
        return np.linalg.cholesky(corr)
    return np.asarray(eigenvectors * np.sqrt(np.maximum(eigenvalues, 0)))


def correlated_uniforms(rng: np.random.Generator, factor: FloatArray, n: int) -> FloatArray:
    """Draw ``n`` rows of correlated uniforms, kept strictly between 0 and 1."""
    normals = rng.standard_normal((n, len(factor))) @ factor.T
    return np.asarray(np.clip(ndtr(normals), _EPS, 1 - _EPS))
