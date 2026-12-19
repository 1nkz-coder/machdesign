"""Linear-elastic fracture mechanics.

Stress intensity ``K = beta * sigma * sqrt(pi a)``, critical crack size,
fracture factor of safety and Paris-law fatigue crack growth.
"""

from __future__ import annotations

import math
from typing import Callable, Optional, Union

from scipy.integrate import quad

from .units import accepts_quantities

__all__ = [
    "stress_intensity", "critical_crack_length", "critical_stress", "fracture_safety_factor",
    "paris_growth_rate", "paris_cycles", "BETA",
]

#: Common geometry factors (approximate, for small cracks relative to section).
BETA = {
    "center_crack_infinite_plate": 1.0,
    "edge_crack_semi_infinite_plate": 1.12,
    "penny_crack_embedded": 2 / math.pi,
    "semicircular_surface_crack": 0.73,
}

BetaLike = Union[float, Callable[[float], float]]


def _beta(beta: BetaLike, a: float) -> float:
    return beta(a) if callable(beta) else beta


@accepts_quantities
def stress_intensity(sigma: float, a: float, beta: BetaLike = 1.0) -> float:
    """Mode I stress intensity factor ``K_I = beta sigma sqrt(pi a)`` [Pa*sqrt(m)].

    ``beta`` may be a constant or a function of crack length ``a``.
    """
    return _beta(beta, a) * sigma * math.sqrt(math.pi * a)


@accepts_quantities
def critical_crack_length(KIc: float, sigma: float, beta: float = 1.0) -> float:
    """Crack length at which ``K_I = K_Ic`` for constant ``beta`` [m]."""
    return (KIc / (beta * sigma)) ** 2 / math.pi


@accepts_quantities
def critical_stress(KIc: float, a: float, beta: BetaLike = 1.0) -> float:
    """Nominal stress at which a crack of length ``a`` becomes unstable [Pa]."""
    return KIc / (_beta(beta, a) * math.sqrt(math.pi * a))


@accepts_quantities
def fracture_safety_factor(KIc: float, sigma: float, a: float, beta: BetaLike = 1.0) -> float:
    """``n = K_Ic / K_I``."""
    return KIc / stress_intensity(sigma, a, beta)


@accepts_quantities
def paris_growth_rate(delta_K: float, C: float, m: float) -> float:
    """Crack growth rate ``da/dN = C (delta K)^m``.

    ``C`` must be consistent with SI: ``delta_K`` in Pa*sqrt(m) and ``da/dN``
    in m/cycle. For C given with delta K in MPa*sqrt(m), use
    ``C_SI = C_MPa / (1e6)**m``.
    """
    return C * delta_K**m


@accepts_quantities
def paris_cycles(a_i: float, a_f: float, delta_sigma: float, C: float, m: float,
                 beta: BetaLike = 1.0, *, KIc: Optional[float] = None,
                 sigma_max: Optional[float] = None) -> float:
    """Cycles to grow a crack from ``a_i`` to ``a_f`` under the Paris law.

    If ``KIc`` and ``sigma_max`` are given, ``a_f`` is capped at the critical
    crack length. Uses the closed form for constant ``beta`` (``m != 2``),
    otherwise numerical integration.
    """
    if KIc is not None and sigma_max is not None and not callable(beta):
        a_f = min(a_f, critical_crack_length(KIc, sigma_max, beta))
    if a_f <= a_i:
        return 0.0
    if not callable(beta):
        k = C * (beta * delta_sigma * math.sqrt(math.pi)) ** m
        if abs(m - 2) < 1e-12:
            return math.log(a_f / a_i) / k
        e = 1 - m / 2
        return (a_f**e - a_i**e) / (k * e)

    integrand = lambda a: 1.0 / (C * stress_intensity(delta_sigma, a, beta) ** m)  # noqa: E731
    val, _ = quad(integrand, a_i, a_f, limit=200)
    return val
