"""Hydrodynamic journal bearings.

* Petroff (lightly loaded, concentric) friction torque and coefficient.
* Sommerfeld number.
* Raimondi-Boyd performance of a full (360 deg) journal bearing with
  ``l/d = 1``, interpolated in ``log S``: minimum film thickness,
  eccentricity, attitude angle, friction variable, flow variables and
  pressure ratio.
* Ocvirk short-bearing closed-form solution (good for ``l/d <= 0.5``).
* Temperature rise from an energy balance, and an iterative solver for the
  effective film temperature with a user viscosity-temperature function.

SI units: viscosity in Pa*s, speed ``N`` in **rev/s**, unit load ``P = W/(l d)``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np
from scipy.optimize import brentq

__all__ = [
    "sommerfeld", "petroff_torque", "petroff_friction_coefficient",
    "RaimondiBoyd", "raimondi_boyd", "OcvirkResult", "ocvirk", "ocvirk_eccentricity",
    "temperature_rise", "solve_film_temperature", "RB_TABLE_LD1",
]


def sommerfeld(mu: float, N: float, P: float, r: float, c: float) -> float:
    """Sommerfeld number ``S = (r/c)^2 mu N / P`` (``N`` in rev/s)."""
    return (r / c) ** 2 * mu * N / P


def petroff_torque(mu: float, N: float, r: float, length: float, c: float) -> float:
    """Petroff friction torque ``4 pi^2 mu N r^3 l / c`` [N m]."""
    return 4 * math.pi**2 * mu * N * r**3 * length / c


def petroff_friction_coefficient(mu: float, N: float, P: float, r: float, c: float) -> float:
    """Petroff friction coefficient ``f = 2 pi^2 (mu N / P)(r / c)``."""
    return 2 * math.pi**2 * mu * N / P * r / c


# Raimondi-Boyd, full journal, l/d = 1:
# eps, h0/c, S, phi [deg], (r/c) f, Q/(r c N l), Qs/Q, P/p_max
RB_TABLE_LD1 = np.array([
    [0.10, 0.90, 1.33, 79.5, 26.4, 3.37, 0.150, 0.540],
    [0.20, 0.80, 0.631, 74.02, 12.8, 3.59, 0.280, 0.529],
    [0.40, 0.60, 0.264, 63.10, 5.79, 3.99, 0.497, 0.484],
    [0.60, 0.40, 0.121, 50.58, 3.22, 4.33, 0.680, 0.415],
    [0.80, 0.20, 0.0446, 36.24, 1.70, 4.62, 0.842, 0.313],
    [0.90, 0.10, 0.0188, 26.45, 1.05, 4.74, 0.919, 0.247],
    [0.97, 0.03, 0.00474, 15.47, 0.514, 4.82, 0.973, 0.152],
])


@dataclass(frozen=True)
class RaimondiBoyd:
    S: float
    eccentricity: float
    h0_over_c: float
    attitude_deg: float
    friction_var: float
    """``(r/c) f``."""
    flow_var: float
    """``Q / (r c N l)``."""
    side_flow_ratio: float
    """``Qs / Q``."""
    pressure_ratio: float
    """``P / p_max``."""

    def dimensional(self, r: float, c: float, N: float, length: float, P: float) -> dict:
        """Convert to ``h0`` [m], ``f``, torque [N m], power loss [W], ``Q``, ``Qs`` [m^3/s],
        ``p_max`` [Pa]."""
        f = self.friction_var * c / r
        W = P * length * 2 * r
        T = f * W * r
        Q = self.flow_var * r * c * N * length
        return {"h0": self.h0_over_c * c, "f": f, "torque": T,
                "power_loss": 2 * math.pi * N * T, "Q": Q, "Qs": self.side_flow_ratio * Q,
                "p_max": P / self.pressure_ratio, "attitude_deg": self.attitude_deg}


def raimondi_boyd(S: float) -> RaimondiBoyd:
    """Performance of a full journal bearing with ``l/d = 1`` at Sommerfeld
    number ``S`` (interpolated in ``log S``; valid 0.00474 <= S <= 1.33)."""
    t = RB_TABLE_LD1
    Ss = t[::-1, 2]
    if not Ss[0] <= S <= Ss[-1]:
        raise ValueError(f"S = {S:.4g} outside table range {Ss[0]}..{Ss[-1]}")
    x = np.log(S)
    xs = np.log(Ss)

    def col(i):
        return float(np.interp(x, xs, t[::-1, i]))

    return RaimondiBoyd(S, col(0), col(1), col(3), col(4), col(5), col(6), col(7))


@dataclass(frozen=True)
class OcvirkResult:
    eccentricity: float
    load: float
    attitude_deg: float
    friction_torque: float
    p_max: float


def _ocvirk_load(eps, mu, U, L, c):
    return (mu * U * L**3 / (4 * c**2) * eps / (1 - eps**2) ** 2
            * math.sqrt(math.pi**2 * (1 - eps**2) + 16 * eps**2))


def ocvirk(eps: float, mu: float, N: float, r: float, length: float, c: float) -> OcvirkResult:
    """Short-bearing (Ocvirk) solution at eccentricity ratio ``eps``.

    Load ``W = mu U L^3 eps sqrt(pi^2(1-eps^2) + 16 eps^2) / (4 c^2 (1-eps^2)^2)``
    with surface speed ``U = 2 pi r N``.
    """
    U = 2 * math.pi * r * N
    W = _ocvirk_load(eps, mu, U, length, c)
    phi = math.degrees(math.atan2(math.pi * math.sqrt(1 - eps**2), 4 * eps))
    # journal friction torque (shear term only; Petroff / sqrt(1 - eps^2))
    T = 2 * math.pi * mu * U * r**2 * length / (c * math.sqrt(1 - eps**2))
    # maximum film pressure along the mid-plane
    th = np.linspace(0.0, math.pi, 4001)
    p = 3 * mu * U / (r * c**2) * (length**2 / 4) * eps * np.sin(th) / (1 + eps * np.cos(th)) ** 3
    return OcvirkResult(eps, W, phi, T, float(p.max()))


def ocvirk_eccentricity(W: float, mu: float, N: float, r: float, length: float,
                        c: float) -> OcvirkResult:
    """Solve the short-bearing equations for the eccentricity under load ``W``."""
    U = 2 * math.pi * r * N
    eps = brentq(lambda e: _ocvirk_load(e, mu, U, length, c) - W, 1e-9, 1 - 1e-9)
    return ocvirk(eps, mu, N, r, length, c)


def temperature_rise(friction_var: float, flow_var: float, side_flow_ratio: float,
                     P: float, *, rho: float = 861.0, cp: float = 1760.0) -> float:
    """Film temperature rise [K] from the energy balance.

    Heat generated ``2 pi N f W r`` is carried by the side flow (leaving at
    ``dT/2`` on average) and the remaining flow (leaving at ``dT``):
    ``dT = 4 pi ((r/c) f) P / (rho cp (Q/(rcNl)) (1 - Qs/(2Q)))``.
    """
    return 4 * math.pi * friction_var * P / (rho * cp * flow_var * (1 - 0.5 * side_flow_ratio))


def solve_film_temperature(mu_of_T: Callable[[float], float], T_inlet: float, W: float,
                           N: float, r: float, length: float, c: float, *,
                           rho: float = 861.0, cp: float = 1760.0,
                           T_max: Optional[float] = None) -> dict:
    """Effective film temperature of an ``l/d = 1`` bearing.

    Finds ``Tf`` such that ``Tf = T_inlet + dT(mu(Tf)) / 2``. ``mu_of_T`` takes
    a temperature (same units as ``T_inlet``) and returns viscosity [Pa s].

    Returns a dict with ``Tf``, ``mu``, ``S``, the :class:`RaimondiBoyd` result
    and the dimensional quantities.
    """
    if abs(length / (2 * r) - 1) > 0.05:
        raise ValueError("this solver uses the l/d = 1 table")
    P = W / (2 * r * length)
    T_hi = T_inlet + 200 if T_max is None else T_max

    def resid(Tf):
        mu = mu_of_T(Tf)
        S = min(max(sommerfeld(mu, N, P, r, c), 0.00474), 1.33)
        rb = raimondi_boyd(S)
        dT = temperature_rise(rb.friction_var, rb.flow_var, rb.side_flow_ratio, P,
                              rho=rho, cp=cp)
        return Tf - (T_inlet + dT / 2)

    Tf = brentq(resid, T_inlet + 1e-6, T_hi)
    mu = mu_of_T(Tf)
    S = sommerfeld(mu, N, P, r, c)
    rb = raimondi_boyd(S)
    return {"Tf": Tf, "mu": mu, "S": S, "P": P, "rb": rb,
            "T_max": T_inlet + temperature_rise(rb.friction_var, rb.flow_var,
                                                rb.side_flow_ratio, P, rho=rho, cp=cp),
            **rb.dimensional(r, c, N, length, P)}


# ---------------------------------------------------------------------------
# Finite-length bearing: numerical Reynolds equation
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class FiniteBearing:
    """Dimensionless performance of a finite full journal bearing.

    Same variables as :class:`RaimondiBoyd`, from a numerical solution of the
    Reynolds equation with Reynolds (Swift-Stieber) cavitation conditions.
    """

    l_over_d: float
    eccentricity: float
    S: float
    h0_over_c: float
    attitude_deg: float
    friction_var: float
    flow_var: float
    side_flow_ratio: float
    pressure_ratio: float
    theta_pmax_deg: float
    theta_cav_deg: float
    W_bar: float
    """Load ``W c^2 / (mu omega R^4)``."""

    def as_raimondi_boyd(self) -> RaimondiBoyd:
        return RaimondiBoyd(self.S, self.eccentricity, self.h0_over_c, self.attitude_deg,
                            self.friction_var, self.flow_var, self.side_flow_ratio,
                            self.pressure_ratio)


def _solve_reynolds(eps: float, lam: float, n_theta: int, n_z: int):
    """Pressure field ``P = p c^2 / (mu omega R^2)`` on theta x z/R in [0, lam]
    (half bearing, mid-plane symmetry). Returns ``(theta, zbar, P)``."""
    from scipy.sparse import csr_matrix
    from scipy.sparse.linalg import spsolve

    th = np.linspace(0.0, 2 * np.pi, n_theta, endpoint=False)
    dth = th[1] - th[0]
    z = np.linspace(0.0, lam, n_z + 1)  # last node is the free edge (P = 0)
    dz = z[1] - z[0]
    H = 1 + eps * np.cos(th)
    Hp = (1 + eps * np.cos(th + dth / 2)) ** 3
    Hm = (1 + eps * np.cos(th - dth / 2)) ** 3
    nz = n_z  # unknown rows j = 0..n_z-1
    N = n_theta * nz
    idx = lambda i, j: (i % n_theta) * nz + j  # noqa: E731
    rhs_node = -6 * eps * np.sin(th)

    rows, cols, vals = [], [], []
    diag = np.zeros(N)
    for i in range(n_theta):
        aE, aW = Hp[i] / dth**2, Hm[i] / dth**2
        az = H[i] ** 3 / dz**2
        for j in range(nz):
            k = idx(i, j)
            rows += [k, k]
            cols += [idx(i + 1, j), idx(i - 1, j)]
            vals += [aE, aW]
            aN = az
            aS = 2 * az if j == 0 else az  # symmetry at the mid-plane
            if j + 1 < nz:
                rows.append(k)
                cols.append(idx(i, j + 1))
                vals.append(aN if j > 0 else 2 * az)
            if j > 0:
                rows.append(k)
                cols.append(idx(i, j - 1))
                vals.append(aS if j > 1 else az)
            diag[k] = -(aE + aW + 2 * az)
    offd = csr_matrix((vals, (rows, cols)), shape=(N, N))
    b = np.repeat(rhs_node, nz)

    cav = np.zeros(N, dtype=bool)
    P = np.zeros(N)
    for _ in range(100):
        free = ~cav
        A = (offd + csr_matrix((diag, (np.arange(N), np.arange(N))), shape=(N, N))).tocsr()
        Aff = A[free][:, free]
        P = np.zeros(N)
        P[free] = spsolve(Aff.tocsc(), b[free])
        # complementarity: cavitate negative nodes; release cavitated nodes that
        # the neighbours would push positive
        neg = free & (P < 0)
        push = offd @ P - b
        release = cav & (push > 0)
        if not neg.any() and not release.any():
            break
        cav = (cav | neg) & ~release
    P2 = np.hstack([np.maximum(P, 0.0).reshape(n_theta, nz),
                    np.zeros((n_theta, 1))])  # free edge
    return th, z, P2


def finite_bearing(eps: float, l_over_d: float, *, n_theta: int = 144,
                   n_z: int = 24) -> FiniteBearing:
    """Solve the Reynolds equation for a full journal bearing.

    Parameters
    ----------
    eps : eccentricity ratio (0 < eps < 1)
    l_over_d : length-to-diameter ratio
    n_theta, n_z : grid (circumferential, half-length)
    """
    if not 0 < eps < 1:
        raise ValueError("0 < eps < 1")
    lam = l_over_d  # half-length over radius: (L/2)/R = L/D
    th, z, P = _solve_reynolds(eps, lam, n_theta, n_z)
    dth = th[1] - th[0]
    dz = z[1] - z[0]
    wz = np.full(len(z), dz)
    wz[0] = wz[-1] = dz / 2
    # integrate over the full length (x2 for symmetry)
    Pint = 2 * (P @ wz)  # function of theta
    Fr = -np.sum(Pint * np.cos(th)) * dth
    Ft = np.sum(Pint * np.sin(th)) * dth
    W = math.hypot(Fr, Ft)
    attitude = math.degrees(math.atan2(abs(Ft), abs(Fr)))
    L_over_R = 2 * lam
    S = L_over_R / (math.pi * W)
    H = 1 + eps * np.cos(th)
    dPdth = (np.roll(P, -1, axis=0) - np.roll(P, 1, axis=0)) / (2 * dth)
    shear = 1 / H[:, None] + 0.5 * H[:, None] * dPdth
    F = 2 * np.sum((shear @ wz)) * dth
    friction_var = F / W
    # circumferential flow at the maximum film (theta = 0): inflow Q
    q0 = 2 * (((H[0] / 2) - H[0] ** 3 / 12 * dPdth[0]) @ wz)
    flow_var = 2 * math.pi * q0 / L_over_R
    # side leakage through both ends
    dPdz_edge = (P[:, -1] - P[:, -2]) / dz
    Qs = 2 * np.sum(-(H**3) / 12 * dPdz_edge) * dth
    side_ratio = Qs / q0 if q0 > 0 else 0.0
    pmax = P.max()
    i_max = int(np.argmax(P[:, 0]))
    cav_idx = np.nonzero((P[:, 0] <= 0) & (np.arange(len(th)) > i_max))[0]
    theta_cav = math.degrees(th[cav_idx[0]]) if len(cav_idx) else 360.0
    P_avg = W / (2 * L_over_R)  # (W per unit R^2) / projected area 2 R L
    return FiniteBearing(l_over_d, eps, S, 1 - eps, attitude, friction_var,
                         flow_var, min(max(side_ratio, 0.0), 1.0), P_avg / pmax,
                         math.degrees(th[i_max]), theta_cav, W)


def finite_bearing_at_S(S: float, l_over_d: float, **grid) -> FiniteBearing:
    """Finite-bearing solution at a given Sommerfeld number (solves for ``eps``)."""
    f = lambda e: finite_bearing(e, l_over_d, **grid).S - S  # noqa: E731
    lo, hi = 0.02, 0.97
    if f(lo) < 0 or f(hi) > 0:
        raise ValueError("S outside the range covered by 0.02 <= eps <= 0.97")
    eps = brentq(lambda e: math.log(finite_bearing(e, l_over_d, **grid).S / S), lo, hi,
                 xtol=1e-5)
    return finite_bearing(eps, l_over_d, **grid)


__all__ += ["FiniteBearing", "finite_bearing", "finite_bearing_at_S"]
