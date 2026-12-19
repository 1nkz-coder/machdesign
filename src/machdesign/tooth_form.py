"""Involute spur-gear tooth form and the AGMA bending geometry factor ``J``.

The tooth is generated exactly as a rack cutter (hob) produces it: the
involute flank comes from the straight flank of the rack and the root fillet
is the envelope (trochoid) traced by the rounded rack tip. On that geometry:

* the **Lewis form factor** ``Y`` is found with the load at the tooth tip and
  the Lewis parabola inscribed in the tooth (reproduces the classic table);
* the **AGMA geometry factor** ``J`` follows the AGMA 908 method for spur
  gears: load at the highest point of single tooth contact (HPSTC), critical
  section where the Lewis parabola is tangent to the fillet, radial
  compressive component included, and the Dolan-Broghamer stress
  concentration factor ``Kf = H + (sF/rF)^L (sF/hF)^M`` with ``rF`` the
  minimum fillet radius of curvature.

Everything is computed for module 1 (results are dimensionless).

.. note::
   Standard full-depth teeth, no profile shift, no undercut checks beyond a
   warning. Verify critical designs against AGMA 908 tabulated values.
"""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np

__all__ = ["ToothForm", "lewis_y_computed", "agma_j_factor", "agma_j_factor_helical",
           "JResult"]


def _inv(a: float) -> float:
    return math.tan(a) - a


@dataclass
class ToothForm:
    """A rack-generated spur gear tooth (module 1).

    Parameters
    ----------
    N : number of teeth
    phi_deg : pressure angle
    addendum : gear addendum (1.0 full depth)
    dedendum : gear dedendum = rack addendum (1.25 standard)
    tip_radius : rack (hob) tip radius; standard about 0.25-0.38
    """

    N: float
    phi_deg: float = 20.0
    addendum: float = 1.0
    dedendum: float = 1.25
    tip_radius: float = 0.25
    n_fillet: int = 2000

    def __post_init__(self) -> None:
        self.phi = math.radians(self.phi_deg)
        self.R = self.N / 2
        self.rb = self.R * math.cos(self.phi)
        self.ra = self.R + self.addendum
        rho = self.tip_radius
        vc = self.dedendum - rho
        uc = math.pi / 4 - vc * math.tan(self.phi) - rho / math.cos(self.phi)
        if uc < -1e-12:
            raise ValueError("tip radius too large for this rack (full-round limit exceeded)")
        self._uc, self._vc = uc, vc
        self.theta_c = math.pi / 2 - math.pi / self.N  # tooth centreline angle
        self._fillet = self._generate_fillet()

    # -- involute flank -------------------------------------------------------
    def half_angle(self, r: float) -> float:
        """Half angular tooth thickness at radius ``r`` (involute region)."""
        a = math.acos(min(1.0, self.rb / r))
        return math.pi / (2 * self.N) + _inv(self.phi) - _inv(a)

    # -- fillet (trochoid envelope) -----------------------------------------
    def _generate_fillet(self) -> np.ndarray:
        R, uc, vc, rho = self.R, self._uc, self._vc, self.tip_radius
        psi = np.linspace(0.0, 1.2 * math.pi / self.N + 0.6, self.n_fillet)
        # rack tip centre in gear frame (gear rotates clockwise by psi, rack moves +x)
        px = uc + R * psi
        py = np.full_like(psi, R - vc)
        cx = px * np.cos(psi) - py * np.sin(psi)
        cy = px * np.sin(psi) + py * np.cos(psi)
        dpx = np.full_like(psi, R)
        dcx = dpx * np.cos(psi) - px * np.sin(psi) - py * np.cos(psi)
        dcy = dpx * np.sin(psi) + px * np.cos(psi) - py * np.sin(psi)
        nrm = np.hypot(dcx, dcy)
        nx, ny = dcy / nrm, -dcx / nrm
        fx, fy = cx + rho * nx, cy + rho * ny
        # tooth coordinates: half thickness s and height y along the centreline
        r = np.hypot(fx, fy)
        dth = self.theta_c - np.arctan2(fy, fx)
        s = r * np.sin(np.abs(dth))
        y = r * np.cos(dth)
        # The fillet runs from the root (psi = 0) up to where it meets the
        # involute flank; beyond that the flank, not the tip, bounds the tooth.
        s_inv = np.array([ri * math.sin(self.half_angle(ri)) if ri >= self.rb else np.inf
                          for ri in r])
        diff = np.where(np.isfinite(s_inv), s - s_inv, np.inf)
        meet = np.nonzero(diff <= 1e-4)[0]
        if len(meet):
            end = int(meet[0])
        else:  # tangency between samples: take the closest approach
            end = int(np.argmin(diff))
        end = max(end, 2)
        return np.column_stack([s[: end + 1], y[: end + 1]])

    @property
    def min_fillet_radius(self) -> float:
        """Minimum fillet radius of curvature (AGMA 908):
        ``rho + (b - rho)^2 / (R + b - rho)`` with ``b`` the dedendum."""
        b, rho = self.dedendum, self.tip_radius
        return rho + (b - rho) ** 2 / (self.R + b - rho)

    @property
    def root_radius(self) -> float:
        return self.R - self.dedendum

    @property
    def form_radius(self) -> float:
        """Radius where the fillet meets the involute (lowest active flank point)."""
        f = self._fillet
        return float(np.hypot(f[-1, 0], f[-1, 1]))

    @property
    def undercut(self) -> bool:
        """True if the rack tip line passes below the generating limit (``N`` too small)."""
        return (self.dedendum - self.tip_radius * (1 - math.sin(self.phi))
                > self.R * math.sin(self.phi) ** 2 + 1e-9)

    def fillet_points(self) -> np.ndarray:
        """Fillet as ``(half_thickness, height)`` in tooth coordinates (module 1)."""
        return self._fillet.copy()

    # -- load geometry ----------------------------------------------------------
    def load_geometry(self, rL: float) -> Tuple[float, float]:
        """Load angle ``phi_L`` and height ``y_L`` where the load line crosses the
        tooth centreline, for a normal load applied on the flank at radius ``rL``."""
        beta = self.half_angle(rL)
        alpha = math.acos(self.rb / rL)
        phiL = alpha - beta
        yL = rL * math.cos(beta) - rL * math.sin(beta) * math.tan(phiL)
        return phiL, yL

    def critical_section(self, yL: float) -> Tuple[float, float, float]:
        """Lewis-parabola critical section: returns ``(sF, hF, rF)`` - full
        thickness, height from the load point, fillet radius of curvature."""
        f = self._fillet
        s, y = f[:, 0], f[:, 1]
        h = yL - y
        ok = s > 1e-6
        k = int(np.argmax(np.where(ok, h / np.maximum(s, 1e-12) ** 2, -np.inf)))
        sF, hF = 2 * s[k], h[k]
        # radius of curvature from three neighbouring points
        i0, i2 = max(k - 5, 0), min(k + 5, len(s) - 1)
        rF = _circle_radius(f[i0], f[k], f[i2])
        return float(sF), float(hF), float(rF)


def _circle_radius(p1, p2, p3) -> float:
    a = math.dist(p1, p2)
    b = math.dist(p2, p3)
    c = math.dist(p1, p3)
    area2 = abs((p2[0] - p1[0]) * (p3[1] - p1[1]) - (p3[0] - p1[0]) * (p2[1] - p1[1]))
    if area2 == 0:
        return math.inf
    return a * b * c / (2 * area2)


def lewis_y_computed(N: int, phi_deg: float = 20.0, tip_radius: float = 0.25) -> float:
    """Lewis form factor from the generated tooth (load at the tip, Lewis
    parabola, no radial component): ``Y = sF^2 / (6 hF)``."""
    t = ToothForm(N, phi_deg, tip_radius=tip_radius)
    _, yL = t.load_geometry(t.ra)
    sF, hF, _ = t.critical_section(yL)
    return sF**2 / (6 * hF)


@dataclass(frozen=True)
class JResult:
    J: float
    Y: float
    Kf: float
    sF: float
    hF: float
    rF: float
    phiL_deg: float
    rL: float
    """Load radius (HPSTC), module 1."""


def agma_j_factor(N: int, N_mate: Optional[int], phi_deg: float = 20.0, *,
                  tip_radius: float = 0.25, addendum: float = 1.0,
                  load_at_tip: bool = False) -> JResult:
    """AGMA bending geometry factor ``J`` for a standard spur gear.

    Parameters
    ----------
    N : teeth on the gear being rated
    N_mate : teeth on the mating gear (``None`` for a rack)
    tip_radius : hob tip radius (module 1)
    load_at_tip : apply the load at the tip instead of the HPSTC (for gears
        of poor accuracy where load sharing cannot be relied on)
    """
    t = ToothForm(N, phi_deg, addendum=addendum, tip_radius=tip_radius)
    if t.undercut:
        warnings.warn(f"{N}-tooth gear is undercut; J is approximate", stacklevel=2)
    phi = math.radians(phi_deg)
    pb = math.pi * math.cos(phi)
    if load_at_tip:
        rL = t.ra
    else:
        # HPSTC: one base pitch from where the mate's tip circle crosses the line of action
        R1 = N / 2
        if N_mate is None:
            Z_mate = addendum / math.sin(phi)  # rack: distance from pitch point to start
            Z_start = R1 * math.sin(phi) - Z_mate
        else:
            R2 = N_mate / 2
            ra2, rb2 = R2 + addendum, R2 * math.cos(phi)
            C = R1 + R2
            Z_start = C * math.sin(phi) - math.sqrt(ra2**2 - rb2**2)
        Z_L = Z_start + pb
        rL = math.hypot(t.rb, Z_L)
        rL = min(rL, t.ra)
    phiL, yL = t.load_geometry(rL)
    sF, hF, _ = t.critical_section(yL)
    rF = t.min_fillet_radius
    Y = 1.0 / ((math.cos(phiL) / math.cos(phi)) * (6 * hF / sF**2 - math.tan(phiL) / sF))
    Kf = _kf(phi, sF, hF, rF)
    return JResult(Y / Kf, Y, Kf, sF, hF, rF, math.degrees(phiL), rL)


def _kf(phi_n: float, sF: float, hF: float, rF: float) -> float:
    """AGMA 908 stress correction factor (Dolan-Broghamer form); the
    exponent constants are rounded to two decimals as the standard requires."""
    H = round(0.331 - 0.436 * phi_n, 2)
    L = round(0.324 - 0.492 * phi_n, 2)
    M = round(0.261 + 0.545 * phi_n, 2)
    return H + (sF / rF) ** L * (sF / hF) ** M


def agma_j_factor_helical(N: int, N_mate: int, helix_deg: float, phi_n_deg: float = 20.0,
                          *, face_contact_ratio: float = 2.0, tip_radius: float = 0.25,
                          addendum: float = 1.0) -> JResult:
    """AGMA 908 bending geometry factor ``J`` for a conventional helical gear
    (face contact ratio > 1).

    Method: the tooth is analysed on the virtual spur gear
    (``n = N / cos^3(psi)``, normal module 1, normal pressure angle), loaded at
    the tip; ``Y = K_psi / [cos(phi_L)/cos(phi_n) (6 hF / (sF^2 C_h) - tan(phi_L)/sF)]``
    with ``K_psi = cos^2(psi)`` and helical factor
    ``C_h = 1 / (1 - sqrt(w/100 (1 - w/100)))``, ``w = atan(tan psi sin phi_n)`` [deg];
    ``J = Y / (Kf m_N)`` with load-sharing ratio ``m_N = F / L_min``.

    ``face_contact_ratio`` sets the face width (``F = m_F p_x``); the AGMA
    charts correspond to large or integer face contact ratios.
    """
    if face_contact_ratio <= 1:
        raise ValueError("conventional helical method needs face contact ratio > 1")
    psi = math.radians(helix_deg)
    phin = math.radians(phi_n_deg)
    n_v = N / math.cos(psi) ** 3
    t = ToothForm(max(int(round(n_v)), 5), phi_n_deg, addendum=addendum,
                  tip_radius=tip_radius)
    # exact (non-integer) virtual tooth count for the load geometry
    t.N = n_v
    t.R, t.rb = n_v / 2, n_v / 2 * math.cos(phin)
    t.ra = t.R + addendum
    t.theta_c = math.pi / 2 - math.pi / n_v
    t._fillet = t._generate_fillet()
    phiL, yL = t.load_geometry(t.ra)
    sF, hF, _ = t.critical_section(yL)
    rF = t.min_fillet_radius
    w = math.degrees(math.atan(math.tan(psi) * math.sin(phin)))
    Ch = 1.0 / (1.0 - math.sqrt(w / 100 * (1 - w / 100)))
    K_psi = math.cos(psi) ** 2
    Y = K_psi / ((math.cos(phiL) / math.cos(phin))
                 * (6 * hF / (sF**2 * Ch) - math.tan(phiL) / sF))
    # load sharing ratio from the actual (transverse) mesh, normal module 1
    phit = math.atan(math.tan(phin) / math.cos(psi))
    mt = 1 / math.cos(psi)
    r1, r2 = N * mt / 2, N_mate * mt / 2
    rb1, rb2 = r1 * math.cos(phit), r2 * math.cos(phit)
    Z = (math.sqrt((r1 + addendum) ** 2 - rb1**2) + math.sqrt((r2 + addendum) ** 2 - rb2**2)
         - (r1 + r2) * math.sin(phit))
    pb_t = math.pi * mt * math.cos(phit)
    m_p = Z / pb_t
    px = math.pi / math.sin(psi)
    F = face_contact_ratio * px
    psib = math.asin(math.sin(psi) * math.cos(phin))
    na = face_contact_ratio % 1.0
    nr = m_p % 1.0
    if na <= 1 - nr:
        Lmin = (m_p * F - na * nr * px) / math.cos(psib)
    else:
        Lmin = (m_p * F - (1 - na) * (1 - nr) * px) / math.cos(psib)
    mN = F / Lmin
    Kf = _kf(phin, sF, hF, rF)
    return JResult(Y / (Kf * mN), Y, Kf, sF, hF, rF, math.degrees(phiL), t.ra)
