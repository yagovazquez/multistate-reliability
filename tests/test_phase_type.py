"""Phase-type routines against closed-form results."""

import numpy as np
import pytest

from multistate_reliability import (
    density,
    exit_rates,
    kron_sum,
    mean,
    ph_max,
    ph_min,
    reliability,
    variance,
)

EXP_7 = (np.array([1.0]), np.array([[-7.0]]))
EXP_10 = (np.array([1.0]), np.array([[-10.0]]))
HYPO = (np.array([1.0, 0.0]), np.array([[-10.0, 10.0], [0.0, -7.0]]))


def test_exponential_moments():
    assert mean(*EXP_7) == pytest.approx(1 / 7)
    assert variance(*EXP_7) == pytest.approx(1 / 49)


def test_hypoexponential_moments():
    assert mean(*HYPO) == pytest.approx(1 / 10 + 1 / 7)
    assert variance(*HYPO) == pytest.approx(1 / 100 + 1 / 49)


def test_hypoexponential_reliability():
    t = np.linspace(0, 1, 11)
    expected = (10 * np.exp(-7 * t) - 7 * np.exp(-10 * t)) / 3
    np.testing.assert_allclose(reliability(*HYPO, t), expected)


def test_minimum_of_exponentials_is_exponential():
    alpha, T = ph_min(*EXP_7, *EXP_10)
    assert mean(alpha, T) == pytest.approx(1 / 17)


def test_maximum_of_exponentials():
    alpha, T = ph_max(*EXP_7, *EXP_10)
    assert mean(alpha, T) == pytest.approx(1 / 7 + 1 / 10 - 1 / 17)
    expected = 1 - (1 - np.exp(-0.7)) * (1 - np.exp(-1.0))
    assert reliability(alpha, T, 0.1) == pytest.approx(expected)


@pytest.mark.parametrize(
    ("operation", "combine"),
    [
        (ph_min, lambda r, s: r * s),
        (ph_max, lambda r, s: 1 - (1 - r) * (1 - s)),
    ],
)
def test_closure_matches_independent_combination(operation, combine):
    t = np.linspace(0, 1, 21)
    alpha, T = operation(*HYPO, *EXP_7)
    expected = combine(reliability(*HYPO, t), reliability(*EXP_7, t))
    np.testing.assert_allclose(reliability(alpha, T, t), expected, atol=1e-12)


def test_density_integrates_to_distribution_function():
    t = np.linspace(0, 3, 3001)
    alpha, T = ph_max(*HYPO, *HYPO)
    integral = np.trapezoid(density(alpha, T, t), t)
    assert integral == pytest.approx(1 - reliability(alpha, T, 3), abs=1e-6)


def test_kron_sum_adds_exit_rates():
    combined = exit_rates(kron_sum(HYPO[1], EXP_7[1]))
    np.testing.assert_allclose(combined, exit_rates(HYPO[1]) + 7.0)
