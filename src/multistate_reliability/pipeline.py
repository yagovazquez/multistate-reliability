"""Pipeline system without repairs (rates in years^-1).

The lifetime of the extended system is min{max{X1, X2}, max{X3, X4}} and that
of the original one is min{max{X1, X2}, X3}.
"""

import numpy as np

from .phase_type import mean, ph_max, ph_min, reliability, variance

LAMBDA_1 = 7.0
LAMBDA_2 = 10.0
LAMBDA_3_32 = 10.0  # from level 4 to 1.8
LAMBDA_3_21 = 7.0  # from level 1.8 to 0

TIMES = (0.1, 0.25, 0.5)


def units():
    """Phase-type representations (alpha, T) of the four pipes, by number."""
    pipe_1 = (np.array([1.0]), np.array([[-LAMBDA_1]]))
    pipe_2 = (np.array([1.0]), np.array([[-LAMBDA_2]]))
    pipe_3 = (
        np.array([1.0, 0.0]),
        np.array([[-LAMBDA_3_32, LAMBDA_3_32], [0.0, -LAMBDA_3_21]]),
    )
    pipe_4 = (pipe_3[0].copy(), pipe_3[1].copy())
    return {1: pipe_1, 2: pipe_2, 3: pipe_3, 4: pipe_4}


def models():
    """Units, parallel blocks (maximum) and series systems (minimum)."""
    pipe = units()
    block_12 = ph_max(*pipe[1], *pipe[2])
    block_34 = ph_max(*pipe[3], *pipe[4])
    return {
        "Pipe 1": pipe[1],
        "Pipe 2": pipe[2],
        "Pipes 3 and 4": pipe[3],
        "Parallel block 1-2": block_12,
        "Parallel block 3-4": block_34,
        "Original system": ph_min(*block_12, *pipe[3]),
        "Extended system": ph_min(*block_12, *block_34),
    }


def summary(alpha, T, times=TIMES):
    """Order, mean, standard deviation and R(t) at the given times."""
    return {
        "order": len(T),
        "mean": float(mean(alpha, T)),
        "std": float(np.sqrt(variance(alpha, T))),
        "R": [float(reliability(alpha, T, t)) for t in times],
    }
