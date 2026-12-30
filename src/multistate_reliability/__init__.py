"""Phase-type and Kronecker-algebra tools for multi-state system reliability."""

from .phase_type import (
    density,
    exit_rates,
    kron_sum,
    mean,
    moment,
    ph_max,
    ph_min,
    reliability,
    variance,
)

__all__ = [
    "density",
    "exit_rates",
    "kron_sum",
    "mean",
    "moment",
    "ph_max",
    "ph_min",
    "reliability",
    "variance",
]
__version__ = "1.0.0"
