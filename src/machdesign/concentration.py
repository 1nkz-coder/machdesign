"""Stress concentration and notch sensitivity.

Provides notch sensitivity (Neuber and Peterson forms), fatigue stress
concentration factors, closed-form theoretical factors ``Kt`` for classic
geometries, first-iteration estimates for shaft design, and the mean-stress
factor ``Kfm`` that accounts for local notch yielding.

Stepped shafts and U-grooved shafts use the polynomial fits to Peterson's
charts published in Pilkey, *Formulas for Stress, Strain, and Structural
Matrices* (2nd ed., Wiley, 2005): ``Kt = C1 + C2 (2h/D) + C3 (2h/D)^2 + C4 (2h/D)^3``
with ``h = (D - d)/2`` and each ``Ci`` a function of ``h/r``.

.. note::
   Finite-element studies (Tipton, Sorem and Rolovic, University of Tulsa;
   SAE 2011-01-0486) found Peterson's shoulder-fillet charts can
   underestimate the peak stress by up to about 20 % in bending and 40 % in
   tension for some geometries. Treat these factors as Peterson-equivalent
   and add margin for critical designs.
"""

from __future__ import annotations

import math
from typing import Literal

from .units import MPa, accepts_quantities, inch, ksi

__all__ = [
    "neuber_constant_sqrt", "notch_sensitivity", "notch_sensitivity_peterson",
    "fatigue_kf", "kt_elliptical_hole", "kt_circular_hole_finite_width",
    "kt_circular_hole_biaxial", "SHAFT_KT_ESTIMATES", "mean_stress_kfm",
    "kt_stepped_shaft", "kt_grooved_shaft",
]


@accepts_quantities
def neuber_constant_sqrt(Sut: float, loading: Literal["bending", "axial", "torsion"] = "bending"
                         ) -> float:
    """Neuber constant ``sqrt(a)`` for steels [sqrt(m)].

    Cubic fit in ``Sut`` (valid for roughly 340 to 1700 MPa) as used in common
    machine design practice. Bending and axial use the same fit.
    """
    S = Sut / ksi  # fit is in kpsi
    if loading == "torsion":
        sa_in = 0.190 - 2.51e-3 * S + 1.35e-5 * S**2 - 2.67e-8 * S**3
    else:
        sa_in = 0.246 - 3.08e-3 * S + 1.51e-5 * S**2 - 2.67e-8 * S**3
    return sa_in * math.sqrt(inch)


@accepts_quantities
def notch_sensitivity(r: float, Sut: float,
                      loading: Literal["bending", "axial", "torsion"] = "bending") -> float:
    """Neuber notch sensitivity ``q = 1 / (1 + sqrt(a)/sqrt(r))`` for steel.

    Parameters
    ----------
    r : notch root radius [m]
    Sut : ultimate tensile strength [Pa]
    """
    if r <= 0:
        return 0.0
    return 1.0 / (1.0 + neuber_constant_sqrt(Sut, loading) / math.sqrt(r))


@accepts_quantities
def notch_sensitivity_peterson(r: float, Sut: float, *, torsion: bool = False) -> float:
    """Peterson notch sensitivity ``q = 1/(1 + a/r)`` for steel,
    ``a = 0.0254 (2079/Sut[MPa])^1.8`` mm (``Sut`` of 0.75x for torsion)."""
    S = Sut / MPa * (0.75 if torsion else 1.0)
    a = 0.0254e-3 * (2079.0 / S) ** 1.8
    return 1.0 / (1.0 + a / r)


def fatigue_kf(Kt: float, q: float) -> float:
    """Fatigue stress concentration factor ``Kf = 1 + q (Kt - 1)``."""
    return 1.0 + q * (Kt - 1.0)


@accepts_quantities
def kt_elliptical_hole(a: float, b: float) -> float:
    """Elliptical hole in an infinite plate under uniaxial tension.

    ``a`` is the semi-axis perpendicular to the load, ``b`` parallel to it:
    ``Kt = 1 + 2 a / b`` (Inglis).
    """
    return 1.0 + 2.0 * a / b


def kt_circular_hole_biaxial(s2_over_s1: float) -> float:
    """Circular hole in an infinite plate under biaxial stress (Kirsch):
    ``Kt = 3 - s2/s1``. 0 is uniaxial (3), 1 equibiaxial (2), -1 pure shear (4)."""
    return 3.0 - s2_over_s1


@accepts_quantities
def kt_circular_hole_finite_width(d: float, W: float) -> float:
    """Central circular hole in a finite-width plate under tension.

    Based on **net-section** nominal stress ``F / ((W - d) t)``
    (Heywood/Howland cubic fit, ``0 <= d/W <= 0.65``).
    """
    x = d / W
    if not 0 <= x <= 0.65:
        raise ValueError("fit valid for 0 <= d/W <= 0.65")
    return 3.00 - 3.13 * x + 3.66 * x**2 - 1.53 * x**3


#: First-iteration estimates for shaft design (bending Kt, torsion Kts, axial Kt).
SHAFT_KT_ESTIMATES = {
    "sharp_shoulder_fillet": {"Kt": 2.7, "Kts": 2.2, "Kt_axial": 3.0, "r_over_d": 0.02},
    "well_rounded_shoulder_fillet": {"Kt": 1.7, "Kts": 1.5, "Kt_axial": 1.9, "r_over_d": 0.1},
    "end_mill_keyseat": {"Kt": 2.14, "Kts": 3.0, "Kt_axial": None, "r_over_d": 0.02},
    "sled_runner_keyseat": {"Kt": 1.7, "Kts": None, "Kt_axial": None, "r_over_d": None},
    "retaining_ring_groove": {"Kt": 5.0, "Kts": 3.0, "Kt_axial": 5.0, "r_over_d": None},
}


@accepts_quantities
def mean_stress_kfm(Kf: float, sigma_a: float, sigma_m: float, Sy: float) -> float:
    """Mean-stress concentration factor accounting for notch yielding.

    * ``Kf |s_max| < Sy``: no yielding, ``Kfm = Kf``
    * ``Kf |s_max| > Sy`` and ``Kf |s_max - s_min| < 2 Sy``:
      ``Kfm = (Sy - Kf s_a) / |s_m|``
    * ``Kf |s_max - s_min| > 2 Sy``: reversed yielding, ``Kfm = 0``
    """
    s_max = abs(sigma_m) + abs(sigma_a)
    if Kf * s_max < Sy:
        return Kf
    if Kf * 2 * abs(sigma_a) > 2 * Sy:
        return 0.0
    if sigma_m == 0:
        return Kf
    return (Sy - Kf * abs(sigma_a)) / abs(sigma_m)


# ---------------------------------------------------------------------------
# Pilkey (Peterson) polynomial fits
# ---------------------------------------------------------------------------
_Coef = tuple  # (a, b, c) meaning a + b sqrt(h/r) + c (h/r)

_STEPPED = {
    "tension": [((0.1, 2.0), [(0.926, 1.157, -0.099), (0.012, -3.036, 0.961),
                               (-0.302, 3.977, -1.744), (0.365, -2.098, 0.878)]),
                ((2.0, 20.0), [(1.200, 0.860, -0.022), (-1.805, -0.346, -0.038),
                                (2.198, -0.486, 0.165), (-0.593, -0.028, -0.106)])],
    "bending": [((0.1, 2.0), [(0.947, 1.206, -0.131), (0.022, -3.405, 0.915),
                               (0.869, 1.777, -0.555), (-0.810, 0.422, -0.260)]),
                ((2.0, 20.0), [(1.232, 0.832, -0.008), (-3.813, 0.968, -0.260),
                                (7.423, -4.868, 0.869), (-3.839, 3.070, -0.600)])],
    "torsion": [((0.25, 4.0), [(0.905, 0.783, -0.075), (-0.437, -1.969, 0.553),
                                (1.557, 1.073, -0.578), (-1.061, 0.171, 0.086)])],
}

_GROOVED = {
    "tension": [((0.1, 2.0), [(0.89, 2.208, -0.094), (-0.923, -6.678, 1.638),
                               (2.893, 6.448, -2.516), (-1.912, -1.944, 0.963)]),
                ((2.0, 50.0), [(1.037, 1.967, 0.002), (-2.679, -2.980, -0.053),
                                (3.090, 2.124, 0.165), (-0.424, -1.153, -0.106)])],
    "bending": [((0.25, 2.0), [(0.594, 2.958, -0.520), (0.422, -10.545, 2.692),
                                (0.501, 14.375, -4.486), (-0.613, -6.573, 2.177)]),
                ((2.0, 50.0), [(0.965, 1.926, 0.0), (-2.773, -4.414, -0.017),
                                (4.785, 4.681, 0.096), (-1.995, -2.241, -0.074)])],
    "torsion": [((0.25, 2.0), [(0.966, 1.056, -0.022), (-0.192, -4.037, 0.674),
                                (0.808, 5.321, -1.231), (-0.567, -2.364, 0.566)]),
                ((2.0, 50.0), [(1.089, 0.924, 0.018), (-1.504, -2.141, -0.047),
                                (2.486, 2.289, 0.091), (-1.056, -1.104, -0.059)])],
}


def _poly_kt(table, loading: str, D: float, d: float, r: float, name: str) -> float:
    if loading not in table:
        raise ValueError("loading must be 'tension', 'bending' or 'torsion'")
    if not 0 < d < D or r <= 0:
        raise ValueError("require 0 < d < D and r > 0")
    h = (D - d) / 2
    x = h / r
    for (lo, hi), coefs in table[loading]:
        if lo <= x <= hi:
            s = math.sqrt(x)
            C = [a + b * s + c * x for a, b, c in coefs]
            u = 2 * h / D
            return C[0] + C[1] * u + C[2] * u**2 + C[3] * u**3
    lo = table[loading][0][0][0]
    hi = table[loading][-1][0][1]
    raise ValueError(f"{name} fit valid for {lo} <= h/r <= {hi} (h = (D-d)/2); got {x:.3g}")


@accepts_quantities
def kt_stepped_shaft(D: float, d: float, r: float,
                     loading: Literal["tension", "bending", "torsion"] = "bending") -> float:
    """Shoulder fillet in a stepped round shaft (Peterson chart fit, Pilkey).

    Nominal stress on the small diameter ``d``: ``4F/(pi d^2)``,
    ``32M/(pi d^3)`` or ``16T/(pi d^3)``.
    """
    return _poly_kt(_STEPPED, loading, D, d, r, "stepped-shaft")


@accepts_quantities
def kt_grooved_shaft(D: float, d: float, r: float,
                     loading: Literal["tension", "bending", "torsion"] = "bending") -> float:
    """U-shaped circumferential groove of radius ``r`` in a round shaft
    (Peterson chart fit, Pilkey). ``d`` is the groove root diameter; nominal
    stress on ``d``."""
    return _poly_kt(_GROOVED, loading, D, d, r, "grooved-shaft")
