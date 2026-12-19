"""Belt drives: flat, V and synchronous (timing) belts.

Flat belts
    Open and crossed drive geometry (wrap angles, length), belt tensions with
    centrifugal effect (capstan/Euler equation), initial tension for a
    torque, developed friction, catenary dip.
V-belts
    Pitch length and centre distance, wedge (effective) friction, tensions,
    and the durability (life in passes and hours) method with section
    constants ``Kb``, ``Kc``, ``K``, ``b``.
Timing belts
    Length, tooth count and teeth in mesh.

SI units unless stated; angles in radians.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Tuple

from .units import ft, inch, lbf, minute

__all__ = [
    "BeltGeometry", "open_belt", "crossed_belt", "belt_tensions",
    "initial_tension_for_torque", "developed_friction", "belt_dip",
    "v_belt_pitch_length", "v_belt_center_distance", "v_belt_effective_friction",
    "V_BELT_SECTIONS", "v_belt_life", "timing_belt",
]


@dataclass(frozen=True)
class BeltGeometry:
    d: float
    D: float
    C: float
    theta_small: float
    """Wrap angle on the small pulley [rad]."""
    theta_large: float
    length: float


def open_belt(d: float, D: float, C: float) -> BeltGeometry:
    """Open belt drive: small pulley ``d``, large ``D``, centre distance ``C``."""
    if D < d:
        d, D = D, d
    a = math.asin((D - d) / (2 * C))
    th_d, th_D = math.pi - 2 * a, math.pi + 2 * a
    L = math.sqrt(4 * C**2 - (D - d) ** 2) + 0.5 * (D * th_D + d * th_d)
    return BeltGeometry(d, D, C, th_d, th_D, L)


def crossed_belt(d: float, D: float, C: float) -> BeltGeometry:
    """Crossed belt drive (both wrap angles equal)."""
    th = math.pi + 2 * math.asin((D + d) / (2 * C))
    L = math.sqrt(4 * C**2 - (D + d) ** 2) + 0.5 * (D + d) * th
    return BeltGeometry(min(d, D), max(d, D), C, th, th, L)


def belt_tensions(Fi: float, f: float, phi: float, *, mass_per_length: float = 0.0,
                  V: float = 0.0) -> Dict[str, float]:
    """Tight- and slack-side tensions at incipient slip.

    ``Fi`` initial tension, ``f`` friction coefficient (use
    :func:`v_belt_effective_friction` for V-belts), ``phi`` wrap angle on the
    governing pulley, centrifugal tension ``Fc = m' V^2``.

    Returns ``F1, F2, Fc`` and the transmittable force ``F1 - F2`` [N].
    """
    Fc = mass_per_length * V**2
    e = math.exp(f * phi)
    F1 = Fc + Fi * 2 * e / (e + 1)
    F2 = Fc + Fi * 2 / (e + 1)
    return {"F1": F1, "F2": F2, "Fc": Fc, "dF": F1 - F2}


def initial_tension_for_torque(T: float, d: float, f: float, phi: float, *,
                               mass_per_length: float = 0.0, V: float = 0.0,
                               n_design: float = 1.0) -> Dict[str, float]:
    """Initial tension needed to transmit torque ``n_design x T`` on pulley
    diameter ``d`` without slipping. Returns ``Fi, F1, F2, Fc``."""
    dF = 2 * n_design * T / d
    e = math.exp(f * phi)
    Fi = dF * (e + 1) / (2 * (e - 1))
    t = belt_tensions(Fi, f, phi, mass_per_length=mass_per_length, V=V)
    return {"Fi": Fi, **t}


def developed_friction(F1: float, F2: float, phi: float, Fc: float = 0.0) -> float:
    """Friction actually developed ``f' = ln((F1 - Fc)/(F2 - Fc)) / phi``
    (must stay below the available friction)."""
    return math.log((F1 - Fc) / (F2 - Fc)) / phi


def belt_dip(C: float, w: float, Fi: float) -> float:
    """Catenary dip ``C^2 w / (8 Fi)`` [m] (``w`` belt weight per length, N/m)."""
    return C**2 * w / (8 * Fi)


# ---------------------------------------------------------------------------
# V-belts
# ---------------------------------------------------------------------------
def v_belt_pitch_length(d: float, D: float, C: float) -> float:
    """Pitch length ``2C + pi(D + d)/2 + (D - d)^2 / (4C)``."""
    return 2 * C + math.pi * (D + d) / 2 + (D - d) ** 2 / (4 * C)


def v_belt_center_distance(Lp: float, d: float, D: float) -> float:
    """Centre distance for pitch length ``Lp`` (inverse of :func:`v_belt_pitch_length`)."""
    A = Lp - math.pi / 2 * (D + d)
    return 0.25 * (A + math.sqrt(A**2 - 2 * (D - d) ** 2))


def v_belt_effective_friction(f: float, groove_angle_deg: float = 36.0) -> float:
    """Effective friction of a wedging belt ``f / sin(beta/2)``."""
    return f / math.sin(math.radians(groove_angle_deg) / 2)


#: V-belt section constants (US customary as published):
#: ``Kb`` [lbf in] bending, ``Kc`` centrifugal (``Fc = Kc (V/1000)^2``, V ft/min),
#: durability ``K`` [lbf] and ``b`` for 10^8-10^9 force peaks, from Shigley's
#: *Mechanical Engineering Design* (Tables 17-16 and 17-17, Gates data). These
#: could not be re-checked against an independent source; verify against the
#: belt manufacturer's data for design.
V_BELT_SECTIONS = {
    "A": {"Kb": 220, "Kc": 0.561, "K": 674, "b": 11.089},
    "B": {"Kb": 576, "Kc": 0.965, "K": 1193, "b": 10.926},
    "C": {"Kb": 1600, "Kc": 1.716, "K": 2038, "b": 11.173},
    "D": {"Kb": 5680, "Kc": 3.498, "K": 4208, "b": 11.105},
    "E": {"Kb": 10850, "Kc": 5.041, "K": 6061, "b": 11.100},
}


def v_belt_centrifugal_tension(section: str, V: float) -> float:
    """Centrifugal tension [N] at belt speed ``V`` [m/s]."""
    Vfpm = V / (ft / minute)
    return V_BELT_SECTIONS[section]["Kc"] * (Vfpm / 1000) ** 2 * lbf


__all__.append("v_belt_centrifugal_tension")


def v_belt_life(section: str, F1: float, F2: float, d_small: float, d_large: float,
                Lp: float, V: float) -> Tuple[float, float]:
    """V-belt durability.

    Peak tensions ``T1 = F1 + Kb/d_small`` and ``T2 = F1 + Kb/d_large``; passes
    ``Np = [(K/T1)^-b + (K/T2)^-b]^-1``; life ``t = Np Lp / (2 V)`` (two peaks
    per pass are already in ``Np``).

    Returns ``(passes, hours)``. ``F2`` is accepted for symmetry but the peak
    forces occur on the tight side.
    """
    s = V_BELT_SECTIONS[section]
    Kb = s["Kb"] * lbf * inch
    T1 = F1 + Kb / d_small
    T2 = F1 + Kb / d_large
    K = s["K"] * lbf
    b = s["b"]
    Np = 1.0 / ((K / T1) ** (-b) + (K / T2) ** (-b))
    if not 1e8 <= Np <= 1e9:
        import warnings

        warnings.warn(f"Np = {Np:.3g} passes is outside the 1e8-1e9 range of the "
                      "durability constants; result is extrapolated", stacklevel=2)
    hours = Np * Lp / V / 3600
    return Np, hours


# ---------------------------------------------------------------------------
# Timing belts
# ---------------------------------------------------------------------------
def timing_belt(pitch: float, N_small: int, N_large: int, C: float) -> Dict[str, float]:
    """Synchronous belt: pitch diameters, length, belt teeth and teeth in mesh
    on the small pulley."""
    d = N_small * pitch / math.pi
    D = N_large * pitch / math.pi
    g = open_belt(d, D, C)
    teeth = g.length / pitch
    in_mesh = N_small * g.theta_small / (2 * math.pi)
    return {"d": d, "D": D, "length": g.length, "belt_teeth": teeth,
            "teeth_in_mesh": in_mesh, "ratio": N_large / N_small}

