"""Flywheels.

Energy fluctuation from a torque-angle curve, required inertia for a speed
fluctuation coefficient, rim and disk inertias, rim sizing and stresses.
"""

from __future__ import annotations

import math
from typing import Dict, Optional, Sequence

import numpy as np

from .stress import rotating_disk

__all__ = [
    "energy_fluctuation", "required_inertia", "speed_fluctuation", "disk_inertia",
    "rim_inertia", "rim_flywheel", "flywheel_stresses", "SPEED_FLUCTUATION",
]

#: Typical coefficients of speed fluctuation ``Cs``.
SPEED_FLUCTUATION = {
    "crushing_machinery": 0.200, "electrical_machinery": 0.003,
    "direct_driven_electrical": 0.002, "engines_with_belt": 0.030,
    "flour_milling": 0.020, "gear_wheel_transmission": 0.020, "hammering": 0.200,
    "machine_tools": 0.030, "paper_making": 0.025, "pumping": 0.033,
    "shearing": 0.033, "spinning": 0.010, "textile": 0.025,
}


def energy_fluctuation(theta: Sequence[float], torque: Sequence[float],
                       load_torque: Optional[float] = None) -> Dict[str, float]:
    """Maximum energy fluctuation over one cycle.

    Parameters
    ----------
    theta : crank angle samples over one cycle [rad], increasing
    torque : driving torque at each sample [N m]
    load_torque : steady load torque; defaults to the cycle mean

    Returns ``dE`` (= E_max - E_min) [J], the mean torque, and the angles of
    maximum and minimum speed.
    """
    th = np.asarray(theta, float)
    T = np.asarray(torque, float)
    Tm = float(np.trapezoid(T, th) / (th[-1] - th[0])) if load_torque is None else load_torque
    E = np.concatenate([[0.0], np.cumsum(0.5 * ((T - Tm)[1:] + (T - Tm)[:-1]) * np.diff(th))])
    return {"dE": float(E.max() - E.min()), "T_mean": Tm,
            "theta_max_speed": float(th[np.argmax(E)]),
            "theta_min_speed": float(th[np.argmin(E)])}


def required_inertia(dE: float, omega: float, Cs: float) -> float:
    """Inertia giving speed-fluctuation coefficient ``Cs`` at mean speed ``omega``:
    ``I = dE / (Cs omega^2)`` [kg m^2]."""
    return dE / (Cs * omega**2)


def speed_fluctuation(dE: float, I: float, omega: float) -> float:
    """Coefficient of speed fluctuation ``(w_max - w_min) / w = dE / (I w^2)``."""
    return dE / (I * omega**2)


def disk_inertia(mass: float, ro: float, ri: float = 0.0) -> float:
    """Inertia of a uniform disk or annulus ``m (ro^2 + ri^2) / 2``."""
    return mass * (ro**2 + ri**2) / 2


def rim_inertia(rho: float, ro: float, ri: float, width: float) -> float:
    """Inertia of a rim of given radii and axial width."""
    return math.pi * rho * width * (ro**4 - ri**4) / 2


def rim_flywheel(I: float, ro: float, width: float, rho: float = 7200.0) -> Dict[str, float]:
    """Inner radius of a rim (spokes neglected) supplying inertia ``I``."""
    ri4 = ro**4 - 2 * I / (math.pi * rho * width)
    if ri4 <= 0:
        raise ValueError("a solid disk of this size cannot supply the inertia")
    ri = ri4**0.25
    mass = rho * math.pi * (ro**2 - ri**2) * width
    return {"ri": ri, "mass": mass, "thickness": ro - ri}


def flywheel_stresses(omega: float, ro: float, ri: float, rho: float = 7200.0,
                      nu: float = 0.26, n_points: int = 201) -> Dict[str, float]:
    """Maximum tangential and radial stresses of a rotating annular disk flywheel."""
    r = np.linspace(max(ri, 1e-9), ro, n_points)
    st, sr = np.array([rotating_disk(x, ri, ro, omega, rho, nu) for x in r]).T
    return {"sigma_t_max": float(st.max()), "sigma_r_max": float(sr.max()),
            "rim_speed": omega * ro}
