"""Numbers quoted in the thesis and the README, to the precision at which they are printed."""

import numpy as np
import pytest

from multistate_reliability import repair as rep
from multistate_reliability.pipeline import models, summary


@pytest.mark.parametrize(
    ("name", "order", "mean", "std", "reliability"),
    [
        ("Pipe 1", 1, 0.1429, 0.1429, [0.4966, 0.1738, 0.0302]),
        ("Pipe 2", 1, 0.1000, 0.1000, [0.3679, 0.0821, 0.0067]),
        ("Parallel block 1-2", 3, 0.1840, 0.1415, [0.6818, 0.2416, 0.0367]),
        ("Pipes 3 and 4", 2, 0.2429, 0.1744, [0.7969, 0.3877, 0.0849]),
        ("Parallel block 3-4", 8, 0.3349, 0.1835, [0.9587, 0.6251, 0.1627]),
        ("Original system", 6, 0.1278, 0.0881, [0.5433, 0.0937, 0.0031]),
        ("Extended system", 24, 0.1527, 0.0986, [0.6537, 0.1510, 0.0060]),
    ],
)
def test_without_repairs(name, order, mean, std, reliability):
    s = summary(*models()[name])
    assert s["order"] == order
    assert s["mean"] == pytest.approx(mean, abs=5.1e-5)
    assert s["std"] == pytest.approx(std, abs=5.1e-5)
    np.testing.assert_allclose(s["R"], reliability, atol=5.1e-5)


@pytest.mark.parametrize(
    ("system", "states", "acceptable", "availability", "performance", "mttf"),
    [
        ("original", 12, 6, 0.9879, 3.0462, 0.5673),
        ("extended", 36, 24, 0.9927, 3.1784, 0.8144),
    ],
)
def test_with_repairs(system, states, acceptable, availability, performance, mttf):
    s = rep.analyse(rep.SYSTEMS[system])
    assert len(s.generator) == states
    assert len(s.acceptable) == acceptable
    assert s.availability == pytest.approx(availability, abs=5.1e-5)
    assert s.mean_performance == pytest.approx(performance, abs=5.1e-5)
    assert s.mttf == pytest.approx(mttf, abs=5.1e-5)


@pytest.mark.parametrize(
    ("system", "at_001", "limit"),
    [
        (
            "original",
            [0.0044, 0.0630, 0.0534, 0.0378, 0.8414],
            [0.0121, 0.1033, 0.0737, 0.0530, 0.7578],
        ),
        (
            "extended",
            [0.0028, 0.0631, 0.0002, 0.0401, 0.8937],
            [0.0073, 0.1038, 0.0007, 0.0581, 0.8301],
        ),
    ],
)
def test_performance_distribution(system, at_001, limit):
    s = rep.analyse(rep.SYSTEMS[system])
    for p, expected in (
        (rep.state_distribution(s.generator, 0.01), at_001),
        (s.stationary, limit),
    ):
        computed = [p[s.performance == v].sum() for v in (0, 1.5, 1.8, 2, 3.5)]
        np.testing.assert_allclose(computed, expected, atol=5.1e-5)


def test_blocks_with_repairs():
    assert rep.analyse(((1, 2),)).mttf == pytest.approx(0.8179, abs=5.1e-5)
    assert rep.analyse(((3, 4),)).mttf == pytest.approx(183.9, abs=0.051)
    eigenvalues = np.sort(np.linalg.eigvals(rep.analyse(rep.SYSTEMS["extended"]).generator).real)
    assert eigenvalues[-2] == pytest.approx(-90)


@pytest.mark.parametrize(
    ("blocks", "mttf"),
    [
        (((1, 1, 2), (3, 4)), 7.54),
        (((1, 2), (3, 3, 4)), 0.82),
    ],
)
def test_fifth_pipe_in_each_block(blocks, mttf):
    """Comparison in the README, not in the thesis: a repeated number is an identical copy."""
    assert rep.analyse(blocks).mttf == pytest.approx(mttf, abs=5.1e-3)
