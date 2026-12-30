"""Pipeline system with repairs (rates in years^-1).

The levels of each pipe are ordered from best to worst and the system states
follow the order of the Kronecker product, so the first state is the one in
which every pipe is at its best level.
"""

from dataclasses import dataclass
from functools import reduce

import numpy as np
from scipy.linalg import expm, null_space

from .phase_type import kron_sum, mean

DEMAND = 1.0

LEVELS = {
    1: np.array([1.5, 0.0]),
    2: np.array([2.0, 0.0]),
    3: np.array([4.0, 1.8, 0.0]),
    4: np.array([4.0, 1.8, 0.0]),
}

# Transition rates between levels: failures above the diagonal, repairs below it.
RATES = {
    1: np.array([[0.0, 7.0], [100.0, 0.0]]),
    2: np.array([[0.0, 10.0], [80.0, 0.0]]),
    3: np.array([[0.0, 10.0, 0.0], [110.0, 0.0, 7.0], [0.0, 120.0, 0.0]]),
}
RATES[4] = RATES[3].copy()

# Each system is a series of blocks, and each block a set of pipes in parallel.
SYSTEMS = {
    "original": ((1, 2), (3,)),
    "extended": ((1, 2), (3, 4)),
}


@dataclass(frozen=True)
class RepairableSystem:
    """Generator, stationary measures and time to first failure of a system."""

    performance: np.ndarray  # g, performance of each state
    generator: np.ndarray  # Q
    stationary: np.ndarray  # pi
    availability: float  # stationary availability
    mean_performance: float  # stationary mean performance
    alpha: np.ndarray  # time to first failure ~ PH(alpha, T)
    T: np.ndarray
    acceptable: np.ndarray  # indices of the acceptable states
    mttf: float


def generator(rates):
    """Fill in the diagonal so that every row sums to zero."""
    return rates - np.diag(rates.sum(axis=1))


def build_system(blocks, rates=None):
    """Performance vector g and generator Q of a series of parallel blocks.

    Flows add up within a block and the narrowest block limits the system, so
    g = min over blocks of the sum of levels. Q is the Kronecker sum of the
    generators of the units.
    """
    rates = RATES if rates is None else rates
    pipes = [j for block in blocks for j in block]
    Q = reduce(kron_sum, [generator(rates[j]) for j in pipes])
    levels = [[LEVELS[j] for j in block] for block in blocks]
    flows = [reduce(np.add.outer, block).ravel() for block in levels]
    g = reduce(np.minimum.outer, flows).ravel()
    return g, Q


def stationary_distribution(Q):
    """Limiting distribution: solution of pi Q = 0 with pi e = 1."""
    v = null_space(Q.T)[:, 0]
    return v / v.sum()


def state_distribution(Q, t):
    """p(t) = p(0) exp(Qt), starting from the first state."""
    return expm(Q * t)[0]


def transient_measures(g, Q, times, demand=DEMAND):
    """Availability A(t) and mean performance E[G(t)] at the given times."""
    p = np.array([state_distribution(Q, t) for t in times])
    return p @ (g >= demand).astype(float), p @ g


def time_to_failure(g, Q, demand=DEMAND):
    """PH representation of the time to first failure, and acceptable states.

    Merging the unacceptable states into an absorbing one amounts to restricting
    Q to the acceptable states.
    """
    acceptable = np.flatnonzero(g >= demand)
    alpha = np.zeros(len(acceptable))
    alpha[0] = 1.0
    return alpha, Q[np.ix_(acceptable, acceptable)], acceptable


def analyse(blocks, demand=DEMAND):
    """All the measures of a series of parallel blocks with repairs."""
    g, Q = build_system(blocks)
    pi = stationary_distribution(Q)
    alpha, T, acceptable = time_to_failure(g, Q, demand)
    return RepairableSystem(
        performance=g,
        generator=Q,
        stationary=pi,
        availability=float(pi @ (g >= demand)),
        mean_performance=float(pi @ g),
        alpha=alpha,
        T=T,
        acceptable=acceptable,
        mttf=float(mean(alpha, T)),
    )
