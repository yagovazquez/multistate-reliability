"""Phase-type distributions PH(alpha, T).

alpha is the initial probability vector over the transient phases and T is the
phase-type generator. The exit rate vector is t0 = -T e.
"""

from math import factorial

import numpy as np
from scipy.linalg import expm


def exit_rates(T):
    """Vector of absorption rates, t0 = -T e."""
    return -T.sum(axis=1)


def kron_sum(A, B):
    """Kronecker sum of A and B: kron(A, I) + kron(I, B)."""
    return np.kron(A, np.eye(len(B))) + np.kron(np.eye(len(A)), B)


def ph_min(alpha, T, beta, S):
    """Representation of min(X, Y), the lifetime of a series system."""
    return np.kron(alpha, beta), kron_sum(T, S)


def ph_max(alpha, T, beta, S):
    """Representation of max(X, Y), the lifetime of a parallel system.

    Phases are ordered as in the thesis: both active | only Y left | only X left.
    """
    m, n = len(T), len(S)
    t0, s0 = exit_rates(T)[:, None], exit_rates(S)[:, None]
    generator = np.block([
        [kron_sum(T, S), np.kron(t0, np.eye(n)), np.kron(np.eye(m), s0)],
        [np.zeros((n, m * n)), S, np.zeros((n, m))],
        [np.zeros((m, m * n)), np.zeros((m, n)), T],
    ])
    return np.concatenate([np.kron(alpha, beta), np.zeros(n + m)]), generator


def reliability(alpha, T, t):
    """R(t) = alpha exp(Tt) e, for scalar or array t."""
    ones = np.ones(len(T))
    return np.array([alpha @ expm(T * s) @ ones for s in np.atleast_1d(t)]).squeeze()


def density(alpha, T, t):
    """f(t) = alpha exp(Tt) t0, for scalar or array t."""
    t0 = exit_rates(T)
    return np.array([alpha @ expm(T * s) @ t0 for s in np.atleast_1d(t)]).squeeze()


def moment(alpha, T, k):
    """E[X^k] = k! alpha (-T)^{-k} e."""
    U = np.linalg.inv(-T)
    return factorial(k) * alpha @ np.linalg.matrix_power(U, k) @ np.ones(len(T))


def mean(alpha, T):
    """Mean absorption time (MTTF when the variable is a lifetime)."""
    return moment(alpha, T, 1)


def variance(alpha, T):
    """Variance of the absorption time."""
    return moment(alpha, T, 2) - mean(alpha, T) ** 2
