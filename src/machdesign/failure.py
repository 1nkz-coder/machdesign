"""Static failure theories.

All theories return a **factor of safety** ``n`` (``n < 1`` predicts failure).
Mohr-type theories are written for the ordered principal stresses
``s1 >= s2 >= s3``; for plane stress the out-of-plane zero principal stress is
included automatically by :func:`ordered_principals`.

Theories
--------
* Maximum shear stress (Tresca), ductile
* Distortion energy (von Mises), ductile
* Ductile Coulomb-Mohr, ductile materials with unequal tension/compression yield
* Maximum normal stress, brittle
* Brittle Coulomb-Mohr, brittle
* Modified Mohr, brittle
"""

from __future__ import annotations

import math
from typing import Literal, Tuple, Union

from .materials import Material
from .stress import StressState, principal_3d, von_mises
from .units import accepts_quantities

__all__ = [
    "ordered_principals", "max_shear_stress", "distortion_energy", "ductile_coulomb_mohr",
    "max_normal_stress", "brittle_coulomb_mohr", "modified_mohr", "static_safety_factor",
]

StateLike = Union[StressState, Tuple[float, float], Tuple[float, float, float]]


def ordered_principals(state: StateLike) -> Tuple[float, float, float]:
    """Return ``(s1, s2, s3)`` descending.

    ``state`` may be a :class:`StressState`, a pair of in-plane principal
    stresses ``(sA, sB)`` (plane stress; a zero third principal is added) or a
    triple of principal stresses.
    """
    if isinstance(state, StressState):
        return principal_3d(state)
    vals = [float(v) for v in state]
    if len(vals) == 2:
        vals.append(0.0)
    if len(vals) != 3:
        raise ValueError("expected a StressState, 2 or 3 principal stresses")
    s = sorted(vals, reverse=True)
    return s[0], s[1], s[2]


def _vm_from_principals(s1: float, s2: float, s3: float) -> float:
    return math.sqrt(0.5 * ((s1 - s2) ** 2 + (s2 - s3) ** 2 + (s3 - s1) ** 2))


def _safe_div(num: float, den: float) -> float:
    return math.inf if den <= 0 else num / den


@accepts_quantities
def max_shear_stress(state: StateLike, Sy: float) -> float:
    """Tresca: ``n = Sy / (s1 - s3)``."""
    s1, _, s3 = ordered_principals(state)
    return _safe_div(Sy, s1 - s3)


@accepts_quantities
def distortion_energy(state: Union[StateLike, float], Sy: float) -> float:
    """von Mises: ``n = Sy / sigma'``.

    ``state`` may also be a precomputed von Mises stress (a float).
    """
    if isinstance(state, (int, float)):
        vm = float(state)
    elif isinstance(state, StressState):
        vm = state.von_mises
    else:
        vm = _vm_from_principals(*ordered_principals(state))
    return _safe_div(Sy, vm)


@accepts_quantities
def ductile_coulomb_mohr(state: StateLike, Syt: float, Syc: float) -> float:
    """Ductile Coulomb-Mohr with tensile and compressive yield strengths."""
    return _coulomb_mohr(state, Syt, Syc)


@accepts_quantities
def brittle_coulomb_mohr(state: StateLike, Sut: float, Suc: float) -> float:
    """Brittle Coulomb-Mohr with ultimate tensile and compressive strengths."""
    return _coulomb_mohr(state, Sut, Suc)


def _coulomb_mohr(state: StateLike, St: float, Sc: float) -> float:
    s1, _, s3 = ordered_principals(state)
    St, Sc = abs(St), abs(Sc)
    if s3 >= 0:  # all tensile
        return _safe_div(St, s1)
    if s1 <= 0:  # all compressive
        return _safe_div(Sc, -s3)
    return 1.0 / (s1 / St - s3 / Sc)


@accepts_quantities
def max_normal_stress(state: StateLike, Sut: float, Suc: float) -> float:
    """Maximum normal stress theory (brittle)."""
    s1, _, s3 = ordered_principals(state)
    n_t = _safe_div(abs(Sut), s1)
    n_c = _safe_div(abs(Suc), -s3)
    return min(n_t, n_c)


@accepts_quantities
def modified_mohr(state: StateLike, Sut: float, Suc: float) -> float:
    """Modified Mohr theory (brittle); recommended for cast irons."""
    s1, _, s3 = ordered_principals(state)
    Sut, Suc = abs(Sut), abs(Suc)
    if s3 >= 0:
        return _safe_div(Sut, s1)
    if s1 <= 0:
        return _safe_div(Suc, -s3)
    if abs(s3) <= s1:
        return Sut / s1
    return 1.0 / ((Suc - Sut) * s1 / (Suc * Sut) - s3 / Suc)


Theory = Literal["auto", "distortion_energy", "max_shear", "ductile_coulomb_mohr",
                 "brittle_coulomb_mohr", "modified_mohr", "max_normal"]


def static_safety_factor(state: StateLike, material: Material,
                         theory: Theory = "auto") -> float:
    """Factor of safety against static failure for ``material``.

    With ``theory="auto"`` ductile materials use distortion energy and brittle
    materials use modified Mohr.
    """
    if theory == "auto":
        theory = "distortion_energy" if material.is_ductile else "modified_mohr"
    if theory in ("distortion_energy", "max_shear", "ductile_coulomb_mohr"):
        if material.Sy is None:
            raise ValueError(f"{material.name} has no yield strength; use a brittle theory")
    Sy = material.Sy if material.Sy is not None else math.nan
    Suc = material.Suc if material.Suc is not None else material.Sut
    if theory == "distortion_energy":
        return distortion_energy(state, Sy)
    if theory == "max_shear":
        return max_shear_stress(state, Sy)
    if theory == "ductile_coulomb_mohr":
        return ductile_coulomb_mohr(state, Sy, Sy)
    if theory == "brittle_coulomb_mohr":
        return brittle_coulomb_mohr(state, material.Sut, Suc)
    if theory == "modified_mohr":
        return modified_mohr(state, material.Sut, Suc)
    if theory == "max_normal":
        return max_normal_stress(state, material.Sut, Suc)
    raise ValueError(f"unknown theory '{theory}'")


# Re-export for convenience
von_mises = von_mises
