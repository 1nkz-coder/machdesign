"""Shaft couplings.

Rigid flange couplings (bolt shear and bearing), torque capacity of a
friction (clamped) coupling, and Hooke's (Cardan) universal joint kinematics.
"""

from __future__ import annotations

import math
from typing import Dict

import numpy as np

__all__ = [
    "flange_coupling", "friction_coupling_torque", "universal_joint_speed_ratio",
    "universal_joint_fluctuation",
]


def flange_coupling(T: float, n_bolts: int, d_bolt: float, bolt_circle: float,
                    flange_thickness: float, Ssy_bolt: float, Sy_flange: float,
                    *, Sy_bolt: float | None = None) -> Dict[str, float]:
    """Rigid flange coupling with fitted bolts carrying torque in shear.

    Returns the bolt shear stress, bearing stress on the flange, and factors
    of safety (``n_shear``, ``n_bearing``).
    """
    F = 2 * T / (bolt_circle * n_bolts)  # force per bolt
    tau = F / (math.pi * d_bolt**2 / 4)
    sig_b = F / (d_bolt * flange_thickness)
    Syb = Sy_flange if Sy_bolt is None else min(Sy_flange, Sy_bolt)
    return {"F_bolt": F, "tau": tau, "bearing": sig_b, "n_shear": Ssy_bolt / tau,
            "n_bearing": Syb / sig_b}


def friction_coupling_torque(n_bolts: int, preload: float, f: float, r_eff: float) -> float:
    """Torque transmitted by friction in a bolted (clamped) flange: ``n Fi f r``."""
    return n_bolts * preload * f * r_eff


def universal_joint_speed_ratio(theta: float, beta: float) -> float:
    """Output/input speed ratio of a single Hooke joint at input angle ``theta``
    and shaft angle ``beta``: ``cos(beta) / (1 - sin^2(beta) sin^2(theta))``."""
    return math.cos(beta) / (1 - math.sin(beta) ** 2 * math.sin(theta) ** 2)


def universal_joint_fluctuation(beta: float) -> Dict[str, float]:
    """Minimum and maximum speed ratios over a revolution and the total
    fluctuation ``tan(beta) sin(beta)``."""
    th = np.linspace(0, math.pi, 721)
    r = np.array([universal_joint_speed_ratio(t, beta) for t in th])
    return {"min": float(r.min()), "max": float(r.max()),
            "fluctuation": math.tan(beta) * math.sin(beta)}
