"""Stress analysis.

Stress states and transformations, principal stresses, Mohr's circle,
pressure vessels, press/shrink fits, rotating disks, curved beams and Hertzian
contact. All inputs and outputs are SI (Pa, m, N, rad).

Sign convention: tension positive. In-plane shear ``txy`` is positive on the
positive x face acting in the positive y direction.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np

from .units import accepts_quantities

__all__ = [
    "StressState", "MohrCircle", "principal_2d", "principal_3d", "transform_2d",
    "von_mises", "von_mises_2d", "max_shear", "mohr_circle",
    "bending_stress", "torsion_stress", "axial_stress",
    "thin_cylinder", "thick_cylinder", "press_fit_pressure", "press_fit_stresses",
    "rotating_disk", "curved_beam_rectangular_rn", "curved_beam_circular_rn",
    "curved_beam_stress", "hertz_spheres", "hertz_cylinders",
    "HertzSpheres", "HertzCylinders",
]


# ---------------------------------------------------------------------------
# Stress state
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class StressState:
    """General 3-D stress state at a point [Pa]."""

    sx: float = 0.0
    sy: float = 0.0
    sz: float = 0.0
    txy: float = 0.0
    tyz: float = 0.0
    tzx: float = 0.0

    @property
    def tensor(self) -> np.ndarray:
        return np.array([
            [self.sx, self.txy, self.tzx],
            [self.txy, self.sy, self.tyz],
            [self.tzx, self.tyz, self.sz],
        ])

    @property
    def principal(self) -> Tuple[float, float, float]:
        """Principal stresses ``(s1, s2, s3)`` with ``s1 >= s2 >= s3``."""
        return principal_3d(self)

    @property
    def von_mises(self) -> float:
        return von_mises(self.sx, self.sy, self.sz, self.txy, self.tyz, self.tzx)

    @property
    def max_shear(self) -> float:
        s1, _, s3 = self.principal
        return (s1 - s3) / 2

    @property
    def hydrostatic(self) -> float:
        return (self.sx + self.sy + self.sz) / 3

    def __add__(self, other: "StressState") -> "StressState":
        return StressState(self.sx + other.sx, self.sy + other.sy, self.sz + other.sz,
                           self.txy + other.txy, self.tyz + other.tyz, self.tzx + other.tzx)

    def __mul__(self, k: float) -> "StressState":
        return StressState(self.sx * k, self.sy * k, self.sz * k,
                           self.txy * k, self.tyz * k, self.tzx * k)

    __rmul__ = __mul__


@accepts_quantities
def principal_2d(sx: float, sy: float, txy: float) -> Tuple[float, float, float]:
    """In-plane principal stresses for plane stress.

    Returns
    -------
    (s1, s2, theta_p) : the two in-plane principal stresses (``s1 >= s2``)
        and the angle [rad] from the x axis to the direction of ``s1``
        (counter-clockwise positive).
    """
    c = (sx + sy) / 2
    R = math.hypot((sx - sy) / 2, txy)
    theta = 0.5 * math.atan2(2 * txy, sx - sy)
    return c + R, c - R, theta


def principal_3d(state: "StressState | np.ndarray") -> Tuple[float, float, float]:
    """Principal stresses ``(s1, s2, s3)`` of a 3-D stress state, descending."""
    T = state.tensor if isinstance(state, StressState) else np.asarray(state, dtype=float)
    w = np.linalg.eigvalsh(T)
    return float(w[2]), float(w[1]), float(w[0])


@accepts_quantities
def transform_2d(sx: float, sy: float, txy: float, theta: float) -> Tuple[float, float, float]:
    """Stresses on axes rotated counter-clockwise by ``theta`` [rad]."""
    c, s = math.cos(2 * theta), math.sin(2 * theta)
    a, d = (sx + sy) / 2, (sx - sy) / 2
    sxp = a + d * c + txy * s
    syp = a - d * c - txy * s
    txyp = -d * s + txy * c
    return sxp, syp, txyp


@accepts_quantities
def von_mises(sx: float = 0.0, sy: float = 0.0, sz: float = 0.0,
              txy: float = 0.0, tyz: float = 0.0, tzx: float = 0.0) -> float:
    """von Mises (distortion-energy) equivalent stress [Pa]."""
    return math.sqrt(0.5 * ((sx - sy) ** 2 + (sy - sz) ** 2 + (sz - sx) ** 2)
                     + 3 * (txy**2 + tyz**2 + tzx**2))


@accepts_quantities
def von_mises_2d(sx: float, sy: float = 0.0, txy: float = 0.0) -> float:
    """von Mises stress for plane stress: ``sqrt(sx^2 - sx sy + sy^2 + 3 txy^2)``."""
    return math.sqrt(sx**2 - sx * sy + sy**2 + 3 * txy**2)


@accepts_quantities
def max_shear(sx: float, sy: float, txy: float, *, plane_stress: bool = True) -> float:
    """Absolute maximum shear stress.

    For plane stress the out-of-plane principal stress (zero) is included, so
    the result is ``max(|s1-s2|, |s1|, |s2|)/2``.
    """
    s1, s2, _ = principal_2d(sx, sy, txy)
    if plane_stress:
        return max(abs(s1 - s2), abs(s1), abs(s2)) / 2
    return abs(s1 - s2) / 2


@dataclass(frozen=True)
class MohrCircle:
    center: float
    radius: float
    s1: float
    s2: float
    theta_p: float
    """Angle [rad] from x to the ``s1`` direction (CCW)."""
    tau_max_inplane: float
    theta_s: float
    """Angle [rad] from x to the plane of maximum in-plane shear (CCW)."""

    def plot(self, ax=None, sx: Optional[float] = None, sy: Optional[float] = None,
             txy: Optional[float] = None, scale: float = 1e6, unit: str = "MPa"):
        """Draw the circle with matplotlib (``pip install machdesign[plot]``)."""
        import matplotlib.pyplot as plt

        if ax is None:
            _, ax = plt.subplots(figsize=(5, 5))
        t = np.linspace(0, 2 * np.pi, 361)
        ax.plot((self.center + self.radius * np.cos(t)) / scale,
                (self.radius * np.sin(t)) / scale, lw=1.5)
        ax.plot([self.s1 / scale, self.s2 / scale], [0, 0], "o")
        if sx is not None and sy is not None and txy is not None:
            # Shigley convention: plot shear CW positive (downward)
            ax.plot([sx / scale, sy / scale], [-txy / scale, txy / scale], "k--", lw=1)
        ax.axhline(0, color="0.6", lw=0.8)
        ax.axvline(0, color="0.6", lw=0.8)
        ax.set_aspect("equal")
        ax.set_xlabel(f"Normal stress [{unit}]")
        ax.set_ylabel(f"Shear stress [{unit}]")
        ax.invert_yaxis()
        return ax


@accepts_quantities
def mohr_circle(sx: float, sy: float, txy: float) -> MohrCircle:
    """Mohr's circle quantities for a plane stress state."""
    s1, s2, tp = principal_2d(sx, sy, txy)
    R = (s1 - s2) / 2
    return MohrCircle(center=(sx + sy) / 2, radius=R, s1=s1, s2=s2, theta_p=tp,
                      tau_max_inplane=R, theta_s=tp - math.pi / 4)


# ---------------------------------------------------------------------------
# Elementary stresses
# ---------------------------------------------------------------------------
@accepts_quantities
def axial_stress(F: float, A: float) -> float:
    """``F / A`` [Pa]."""
    return F / A


@accepts_quantities
def bending_stress(M: float, c: float, I: float) -> float:
    """``M c / I`` [Pa]."""
    return M * c / I


@accepts_quantities
def torsion_stress(T: float, r: float, J: float) -> float:
    """``T r / J`` [Pa]."""
    return T * r / J


# ---------------------------------------------------------------------------
# Pressure vessels
# ---------------------------------------------------------------------------
@accepts_quantities
def thin_cylinder(p: float, d: float, t: float, *, mean_diameter: bool = False
                  ) -> Tuple[float, float, float]:
    """Thin-walled cylinder with closed ends.

    Parameters
    ----------
    p : internal gauge pressure
    d : inside diameter (or mean diameter if ``mean_diameter``)
    t : wall thickness

    Returns
    -------
    (sigma_t, sigma_l, sigma_r_inner) : hoop, longitudinal and inner radial
        stress. Hoop uses ``p (d + t) / (2 t)`` for the inside diameter
        (``p d / 2t`` for the mean diameter).
    """
    if mean_diameter:
        st = p * d / (2 * t)
        sl = p * d / (4 * t)
    else:
        st = p * (d + t) / (2 * t)
        sl = p * d / (4 * t)
    return st, sl, -p


@accepts_quantities
def thick_cylinder(r: float, ri: float, ro: float, pi: float = 0.0, po: float = 0.0,
                   *, closed_ends: bool = True) -> Tuple[float, float, float]:
    """Lamé solution for a thick-walled cylinder.

    Returns
    -------
    (sigma_t, sigma_r, sigma_l) at radius ``r``. Longitudinal stress is
    ``(pi ri^2 - po ro^2)/(ro^2 - ri^2)`` for closed ends, else zero.
    """
    if not ri <= r <= ro:
        raise ValueError("r must lie between ri and ro")
    k = ro**2 - ri**2
    a = (pi * ri**2 - po * ro**2) / k
    b = ri**2 * ro**2 * (po - pi) / (k * r**2)
    st = a - b
    sr = a + b
    sl = a if closed_ends else 0.0
    return st, sr, sl


@accepts_quantities
def press_fit_pressure(delta: float, R: float, ri: float, ro: float,
                       Ei: float, Eo: float, nui: float, nuo: float) -> float:
    """Interface pressure of a press or shrink fit.

    Parameters
    ----------
    delta : **radial** interference (half the diametral interference) [m]
    R : nominal interface radius [m]
    ri : inner radius of the inner member (0 for a solid shaft) [m]
    ro : outer radius of the outer member (hub) [m]
    Ei, Eo, nui, nuo : elastic constants of inner and outer members
    """
    outer = R / Eo * ((ro**2 + R**2) / (ro**2 - R**2) + nuo)
    inner = R / Ei * ((R**2 + ri**2) / (R**2 - ri**2) - nui)
    return delta / (outer + inner)


@accepts_quantities
def press_fit_stresses(p: float, R: float, ri: float, ro: float) -> dict:
    """Tangential stresses at the interface for interface pressure ``p``.

    Returns a dict with ``sigma_t_inner`` (shaft, at R), ``sigma_t_outer``
    (hub, at R) and the radial stress ``sigma_r = -p``.
    """
    st_i = -p * (R**2 + ri**2) / (R**2 - ri**2)
    st_o = p * (ro**2 + R**2) / (ro**2 - R**2)
    return {"sigma_t_inner": st_i, "sigma_t_outer": st_o, "sigma_r": -p}


# ---------------------------------------------------------------------------
# Rotating disks
# ---------------------------------------------------------------------------
@accepts_quantities
def rotating_disk(r: float, ri: float, ro: float, omega: float, rho: float, nu: float
                  ) -> Tuple[float, float]:
    """Stresses in a thin rotating annular disk (free inner and outer edges).

    For a solid disk use ``ri=0``. Returns ``(sigma_t, sigma_r)`` at radius ``r``.
    """
    k = rho * omega**2 * (3 + nu) / 8
    if ri == 0:
        st = k * (ro**2 - (1 + 3 * nu) / (3 + nu) * r**2)
        sr = k * (ro**2 - r**2)
        return st, sr
    st = k * (ri**2 + ro**2 + ri**2 * ro**2 / r**2 - (1 + 3 * nu) / (3 + nu) * r**2)
    sr = k * (ri**2 + ro**2 - ri**2 * ro**2 / r**2 - r**2)
    return st, sr


# ---------------------------------------------------------------------------
# Curved beams
# ---------------------------------------------------------------------------
@accepts_quantities
def curved_beam_rectangular_rn(ri: float, ro: float) -> float:
    """Neutral-axis radius of a rectangular curved beam: ``h / ln(ro/ri)``."""
    return (ro - ri) / math.log(ro / ri)


@accepts_quantities
def curved_beam_circular_rn(rc: float, R: float) -> float:
    """Neutral-axis radius of a solid circular section of radius ``R`` at centroid radius ``rc``."""
    return R**2 / (2 * (rc - math.sqrt(rc**2 - R**2)))


@accepts_quantities
def curved_beam_stress(M: float, r: float, rn: float, rc: float, A: float,
                       F: float = 0.0) -> float:
    """Normal stress in a curved beam at radius ``r``.

    ``sigma = M (rn - r) / (A e r) + F/A`` with ``e = rc - rn``.
    A positive ``M`` produces tension at the inner fibre (it tends to
    increase curvature).
    """
    e = rc - rn
    return M * (rn - r) / (A * e * r) + F / A


# ---------------------------------------------------------------------------
# Hertzian contact
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class HertzSpheres:
    a: float
    """Contact radius [m]."""
    p_max: float
    """Maximum contact pressure [Pa]."""

    def subsurface(self, z: float, nu: float) -> Tuple[float, float, float, float]:
        """Principal stresses ``(sx, sy, sz, tau_max)`` on the axis at depth ``z``."""
        za = abs(z) / self.a
        if za == 0:
            sx = -self.p_max * (1 + 2 * nu) / 2
            sz = -self.p_max
        else:
            sx = -self.p_max * ((1 - za * math.atan(1 / za)) * (1 + nu) - 1 / (2 * (1 + za**2)))
            sz = -self.p_max / (1 + za**2)
        return sx, sx, sz, abs(sx - sz) / 2


@dataclass(frozen=True)
class HertzCylinders:
    b: float
    """Half-width of the contact band [m]."""
    p_max: float
    """Maximum contact pressure [Pa]."""

    def subsurface(self, z: float, nu: float) -> Tuple[float, float, float, float]:
        """Stresses ``(sx, sy, sz, tau_max)`` at depth ``z`` below the centre line."""
        zb = abs(z) / self.b
        q = math.sqrt(1 + zb**2)
        sx = -2 * nu * self.p_max * (q - zb)
        sy = -self.p_max * ((1 + 2 * zb**2) / q - 2 * zb)
        sz = -self.p_max / q
        s = sorted([sx, sy, sz])
        return sx, sy, sz, (s[2] - s[0]) / 2


@accepts_quantities
def hertz_spheres(F: float, d1: float, d2: float, E1: float, E2: float,
                  nu1: float, nu2: float) -> HertzSpheres:
    """Contact of two spheres. Use ``d2 = float('inf')`` for a flat plate and a
    negative ``d2`` for an internal (concave) surface."""
    inv = 1 / d1 + (0.0 if math.isinf(d2) else 1 / d2)
    comp = (1 - nu1**2) / E1 + (1 - nu2**2) / E2
    a = (3 * F / 8 * comp / inv) ** (1 / 3)
    return HertzSpheres(a=a, p_max=3 * F / (2 * math.pi * a**2))


@accepts_quantities
def hertz_cylinders(F: float, length: float, d1: float, d2: float, E1: float, E2: float,
                    nu1: float, nu2: float) -> HertzCylinders:
    """Contact of two parallel cylinders of ``length``. Use ``d2 = inf`` for a
    flat plate and a negative ``d2`` for a concave surface."""
    inv = 1 / d1 + (0.0 if math.isinf(d2) else 1 / d2)
    comp = (1 - nu1**2) / E1 + (1 - nu2**2) / E2
    b = math.sqrt(2 * F / (math.pi * length) * comp / inv)
    return HertzCylinders(b=b, p_max=2 * F / (math.pi * b * length))
