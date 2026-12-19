"""Keys and pins for shaft-hub connections.

Parallel (square or rectangular) keys are checked for shear across the key
and for crushing (bearing) on the half of the key height engaged in the shaft
or hub.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Tuple

from .units import accepts_quantities, mm

__all__ = [
    "KeyResult", "parallel_key", "key_length", "metric_key_size", "METRIC_KEYS",
    "shear_pin",
]

#: Parallel key cross-sections ``b x h`` [mm] by shaft diameter range [mm]
#: (DIN 6885-1 / ISO R773 series; checked against published DIN 6885 tables).
METRIC_KEYS = [
    ((6, 8), (2, 2)), ((8, 10), (3, 3)), ((10, 12), (4, 4)), ((12, 17), (5, 5)),
    ((17, 22), (6, 6)), ((22, 30), (8, 7)), ((30, 38), (10, 8)), ((38, 44), (12, 8)),
    ((44, 50), (14, 9)), ((50, 58), (16, 10)), ((58, 65), (18, 11)), ((65, 75), (20, 12)),
    ((75, 85), (22, 14)), ((85, 95), (25, 14)), ((95, 110), (28, 16)),
    ((110, 130), (32, 18)), ((130, 150), (36, 20)), ((150, 170), (40, 22)),
    ((170, 200), (45, 25)), ((200, 230), (50, 28)),
]


@accepts_quantities
def metric_key_size(d: float) -> Tuple[float, float]:
    """Standard parallel key ``(width b, height h)`` [m] for shaft diameter ``d``."""
    dm = d / mm
    for (lo, hi), (b, h) in METRIC_KEYS:
        if lo < dm <= hi:
            return b * mm, h * mm
    raise ValueError("shaft diameter outside the 6-230 mm table")


@dataclass(frozen=True)
class KeyResult:
    force: float
    """Tangential force at the shaft surface [N]."""
    shear_stress: float
    bearing_stress: float
    n_shear: float
    n_bearing: float

    @property
    def n(self) -> float:
        return min(self.n_shear, self.n_bearing)


@accepts_quantities
def parallel_key(T: float, d: float, b: float, h: float, length: float, Sy: float,
                 *, Ssy: float | None = None) -> KeyResult:
    """Factors of safety of a parallel key.

    Parameters
    ----------
    T : transmitted torque [N m]
    d : shaft diameter [m]
    b, h : key width and height [m]
    length : effective key length [m]
    Sy : yield strength of the key (or the weaker of key, shaft, hub) [Pa]
    Ssy : shear yield strength; defaults to ``0.577 Sy`` (distortion energy)
    """
    Ssy = 0.577 * Sy if Ssy is None else Ssy
    F = 2 * T / d
    tau = F / (b * length)
    sig = F / (h / 2 * length)
    return KeyResult(F, tau, sig, Ssy / tau, Sy / sig)


@accepts_quantities
def key_length(T: float, d: float, b: float, h: float, Sy: float, n: float,
               *, Ssy: float | None = None) -> float:
    """Minimum key length for factor of safety ``n`` in shear and bearing [m]."""
    Ssy = 0.577 * Sy if Ssy is None else Ssy
    F = 2 * T / d
    return max(n * F / (b * Ssy), n * F / (h / 2 * Sy))


@accepts_quantities
def shear_pin(T: float, d_shaft: float, d_pin: float, Ssy: float) -> float:
    """Factor of safety of a transverse pin through a shaft and hub (torque only).

    The pin is sheared at the two shaft/hub interfaces; the two shear forces
    ``F`` form a couple with arm ``d_shaft``, so ``F = T / d_shaft``.
    """
    F = T / d_shaft
    tau = F / (math.pi * d_pin**2 / 4)
    return Ssy / tau
