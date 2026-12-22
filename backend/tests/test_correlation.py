import numpy as np
import pytest
from numpy.typing import ArrayLike

from dcf_engine.core.correlation import correlated_uniforms, correlation_factor


@pytest.mark.parametrize("rho", [-1.0, -0.999, -0.5, 0.0, 0.7, 1.0])
def test_factor_reproduces_the_matrix(rho: float) -> None:
    matrix = np.array([[1, rho], [rho, 1]])
    factor = correlation_factor(matrix, 2)
    np.testing.assert_allclose(factor @ factor.T, matrix, atol=1e-12)


def test_perfect_correlation_moves_together_or_opposite() -> None:
    rng = np.random.default_rng(0)
    together = correlated_uniforms(rng, correlation_factor([[1, 1], [1, 1]], 2), 1000)
    np.testing.assert_allclose(together[:, 0], together[:, 1], atol=1e-7)
    opposite = correlated_uniforms(rng, correlation_factor([[1, -1], [-1, 1]], 2), 1000)
    np.testing.assert_allclose(opposite[:, 0], 1 - opposite[:, 1], atol=1e-7)


def test_uniforms_are_uniform_and_never_reach_the_ends() -> None:
    uniforms = correlated_uniforms(np.random.default_rng(0), np.array([[100.0]]), 10_000)
    assert uniforms.min() > 0
    assert uniforms.max() < 1
    uniforms = correlated_uniforms(np.random.default_rng(0), np.eye(1), 100_000)
    np.testing.assert_allclose(np.quantile(uniforms, [0.1, 0.5, 0.9]), [0.1, 0.5, 0.9], atol=0.01)


@pytest.mark.parametrize(
    ("matrix", "message"),
    [
        ([[1, 0.9, -0.9], [0.9, 1, 0.9], [-0.9, 0.9, 1]], "contradict"),
        ([[1, 0.5, 0], [0.2, 1, 0], [0, 0, 1]], "symmetric"),
        ([[2, 0, 0], [0, 1, 0], [0, 0, 1]], "diagonal"),
        ([[1, 1.5, 0], [1.5, 1, 0], [0, 0, 1]], "between -1 and 1"),
        ([[1, 0], [0, 1]], "3x3"),
        ([[1, np.nan, 0], [np.nan, 1, 0], [0, 0, 1]], "finite"),
    ],
)
def test_rejects_invalid_matrix(matrix: ArrayLike, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        correlation_factor(matrix, 3)
