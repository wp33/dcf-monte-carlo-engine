import numpy as np
import pytest
from scipy import stats

from dcf_engine.core import Distribution, Normal, Pert, Triangular

U = np.linspace(0.001, 0.999, 999)


@pytest.mark.parametrize("mode", [2.0, 3.0, 5.0], ids=["mode at low", "inside", "mode at high"])
def test_triangular_matches_scipy(mode: float) -> None:
    expected = stats.triang.ppf(U, (mode - 2) / 3, loc=2, scale=3)
    np.testing.assert_allclose(Triangular(2, mode, 5).ppf(U), expected, rtol=1e-12)


@pytest.mark.parametrize("mode", [2.0, 3.0, 5.0], ids=["mode at low", "inside", "mode at high"])
def test_pert_matches_scipy(mode: float) -> None:
    a, b = 1 + 4 * (mode - 2) / 3, 1 + 4 * (5 - mode) / 3
    expected = stats.beta.ppf(U, a, b, loc=2, scale=3)
    np.testing.assert_allclose(Pert(2, mode, 5).ppf(U), expected, rtol=1e-9)


def test_pert_mean_follows_the_textbook_formula() -> None:
    u = (np.arange(200_000) + 0.5) / 200_000
    assert Pert(1, 2, 6).ppf(u).mean() == pytest.approx((1 + 4 * 2 + 6) / 6, abs=1e-4)


def test_pert_with_zero_shape_is_uniform() -> None:
    np.testing.assert_allclose(Pert(0, 0.3, 1, shape=0).ppf(U), U)


def test_normal_matches_scipy() -> None:
    np.testing.assert_allclose(Normal(0.08, 0.02).ppf(U), stats.norm.ppf(U, 0.08, 0.02))


@pytest.mark.parametrize("dist", [Normal(3, 0), Triangular(3, 3, 3), Pert(3, 3, 3)])
def test_no_spread_returns_a_constant(dist: Distribution) -> None:
    assert (dist.ppf(U) == 3).all()


@pytest.mark.parametrize("dist", [Normal(3, 1), Triangular(1, 3, 4), Pert(1, 3, 4)])
def test_most_likely_value(dist: Distribution) -> None:
    assert dist.most_likely == 3


@pytest.mark.parametrize("shape", [Triangular, Pert])
@pytest.mark.parametrize("args", [(2, 1, 3), (1, 4, 3), (3, 2, 1)])
def test_rejects_mode_outside_range(
    shape: type[Triangular] | type[Pert], args: tuple[float, float, float]
) -> None:
    with pytest.raises(ValueError, match="low <= mode <= high"):
        shape(*args)


def test_rejects_bad_parameters() -> None:
    with pytest.raises(ValueError, match="std"):
        Normal(0, -1)
    with pytest.raises(ValueError, match="shape"):
        Pert(0, 1, 2, shape=-1)
    with pytest.raises(ValueError, match="finite"):
        Triangular(0, 1, float("inf"))
