"""Structure of the models with and without repairs."""

from itertools import product

import numpy as np
import pytest

from multistate_reliability import exit_rates, kron_sum, mean
from multistate_reliability import repair as rep
from multistate_reliability.pipeline import models

NAMES = {"original": "Original system", "extended": "Extended system"}


def assert_valid_ph(alpha, T, tol=1e-12):
    assert np.all(alpha >= -tol)
    assert alpha.sum() == pytest.approx(1)
    assert np.all(np.diag(T) < 0)
    assert np.all(T - np.diag(np.diag(T)) >= -tol)
    assert np.all(T.sum(axis=1) <= tol)


def generator_by_enumeration(pipes):
    """Generator filled in state by state with the rule of the classical method."""
    states = list(product(*[range(len(rep.LEVELS[j])) for j in pipes]))
    index = {s: i for i, s in enumerate(states)}
    Q = np.zeros((len(states), len(states)))
    for s in states:
        for c, j in enumerate(pipes):
            for f, rate in enumerate(rep.RATES[j][s[c]]):
                if f != s[c] and rate > 0:
                    target = (*s[:c], f, *s[c + 1 :])
                    Q[index[s], index[target]] = rate
    np.fill_diagonal(Q, -Q.sum(axis=1))
    return Q


@pytest.mark.parametrize("name", models())
def test_models_are_valid_phase_type(name):
    assert_valid_ph(*models()[name])


@pytest.mark.parametrize("system", rep.SYSTEMS)
def test_kronecker_generator_matches_state_enumeration(system):
    blocks = rep.SYSTEMS[system]
    _, Q = rep.build_system(blocks)
    np.testing.assert_allclose(Q, generator_by_enumeration([j for b in blocks for j in b]))


@pytest.mark.parametrize("system", rep.SYSTEMS)
def test_performance_is_minimum_of_block_flows(system):
    blocks = rep.SYSTEMS[system]
    g, _ = rep.build_system(blocks)
    states = product(*[rep.LEVELS[j] for b in blocks for j in b])
    np.testing.assert_allclose(g, [min(s[0] + s[1], sum(s[2:])) for s in states])


@pytest.mark.parametrize("system", rep.SYSTEMS)
def test_stationary_distribution_solves_balance_equations(system):
    s = rep.analyse(rep.SYSTEMS[system])
    np.testing.assert_allclose(s.stationary @ s.generator, 0, atol=1e-10)
    assert s.stationary.sum() == pytest.approx(1)
    assert np.all(s.stationary > 0)


@pytest.mark.parametrize("system", rep.SYSTEMS)
def test_no_repairs_recovers_the_phase_type_analysis(system):
    s = rep.analyse(rep.SYSTEMS[system])
    assert_valid_ph(s.alpha, s.T)
    failures_only = {j: np.triu(rates) for j, rates in rep.RATES.items()}
    g, Q = rep.build_system(rep.SYSTEMS[system], failures_only)
    alpha, T, _ = rep.time_to_failure(g, Q)
    assert mean(alpha, T) == pytest.approx(mean(*models()[NAMES[system]]))
    # Only failures produce absorption, so repairs leave the exit rates unchanged
    np.testing.assert_allclose(exit_rates(T), exit_rates(s.T))


@pytest.mark.parametrize("system", rep.SYSTEMS)
def test_deficiency_is_unavailability_for_unit_demand(system):
    g, _ = rep.build_system(rep.SYSTEMS[system])
    np.testing.assert_allclose(np.maximum(rep.DEMAND - g, 0), 1 - (g >= rep.DEMAND))


def test_minimum_property_between_blocks_survives_repairs():
    block_12, block_34 = rep.analyse(((1, 2),)), rep.analyse(((3, 4),))
    extended = rep.analyse(rep.SYSTEMS["extended"])
    np.testing.assert_array_equal(extended.T, kron_sum(block_12.T, block_34.T))
    assert extended.mttf <= block_12.mttf
