"""Clutches and brakes.

* Axial disk clutches and brakes, cone clutches (uniform wear and uniform
  pressure).
* Short-shoe and long-shoe (internal expanding and external contracting)
  drum brakes, including self-energizing/locking checks and pin reactions.
* Band brakes.
* Energy dissipated, slip time and temperature rise.

SI units, angles in radians unless the argument name says ``_deg``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Literal

__all__ = [
    "disk_clutch", "cone_clutch", "short_shoe_torque", "LongShoe", "band_brake",
    "engagement_energy", "slip_time", "temperature_rise",
]

Model = Literal["uniform_wear", "uniform_pressure"]


def disk_clutch(D: float, d: float, f: float, *, pa: float | None = None,
                F: float | None = None, surfaces: int = 1,
                model: Model = "uniform_wear") -> Dict[str, float]:
    """Annular disk clutch or caliper-free disk brake.

    Give the maximum pressure ``pa`` or the actuating force ``F``. Under
    uniform wear the maximum pressure occurs at the inner diameter ``d``.

    Returns ``F``, ``T`` (total for ``surfaces`` friction faces), ``pa``.
    """
    if (pa is None) == (F is None):
        raise ValueError("give exactly one of pa or F")
    if model == "uniform_wear":
        if F is None:
            assert pa is not None
            F = math.pi * pa * d * (D - d) / 2
        else:
            pa = 2 * F / (math.pi * d * (D - d))
        T = F * f * (D + d) / 4 * surfaces
    else:
        if F is None:
            assert pa is not None
            F = math.pi * pa * (D**2 - d**2) / 4
        else:
            pa = 4 * F / (math.pi * (D**2 - d**2))
        T = F * f * (D**3 - d**3) / (3 * (D**2 - d**2)) * surfaces
    assert pa is not None
    return {"F": F, "T": T, "pa": pa}


def cone_clutch(D: float, d: float, f: float, alpha_deg: float, *, pa: float | None = None,
                F: float | None = None, model: Model = "uniform_wear") -> Dict[str, float]:
    """Cone clutch with cone half-angle ``alpha``; ``D, d`` large and small
    diameters of the friction surface."""
    s = math.sin(math.radians(alpha_deg))
    r = disk_clutch(D, d, f, pa=pa, F=F, model=model)
    return {"F": r["F"], "T": r["T"] / s, "pa": r["pa"]}


def short_shoe_torque(N: float, f: float, r: float) -> float:
    """Braking torque of a short shoe ``f N r``."""
    return f * N * r


@dataclass
class LongShoe:
    """Long-shoe drum brake (pin-hinged shoe), pressure ``p = pa sin(theta)/sin(theta_a)``.

    Parameters
    ----------
    r : drum radius
    a : distance from the drum centre to the shoe pin
    b : face width
    c : moment arm of the actuating force about the pin
    theta1_deg, theta2_deg : angular extent of the lining measured from the
        line through the drum centre and the pin
    f : friction coefficient
    internal : True for an internal expanding shoe, False for external contracting
    """

    r: float
    a: float
    b: float
    c: float
    theta1_deg: float
    theta2_deg: float
    f: float
    internal: bool = True

    @property
    def _t(self):
        return math.radians(self.theta1_deg), math.radians(self.theta2_deg)

    @property
    def sin_theta_a(self) -> float:
        """``sin(theta_a)``, with ``theta_a = min(theta2, 90 deg)``."""
        return 1.0 if self.theta2_deg >= 90 else math.sin(math.radians(self.theta2_deg))

    def moments_per_pa(self) -> Dict[str, float]:
        """Moments about the pin of the normal (``MN``) and friction (``Mf``)
        forces per unit maximum pressure."""
        t1, t2 = self._t
        k = self.b * self.r / self.sin_theta_a
        MN = k * self.a * (0.5 * (t2 - t1) - 0.25 * (math.sin(2 * t2) - math.sin(2 * t1)))
        Mf = k * self.f * (-self.r * (math.cos(t2) - math.cos(t1))
                           - self.a / 2 * (math.sin(t2) ** 2 - math.sin(t1) ** 2))
        return {"MN": MN, "Mf": Mf}

    def torque_per_pa(self) -> float:
        t1, t2 = self._t
        return self.f * self.b * self.r**2 * (math.cos(t1) - math.cos(t2)) / self.sin_theta_a

    def analyze(self, *, pa: float | None = None, F: float | None = None,
                self_energizing: bool = True) -> Dict[str, float]:
        """Actuating force, maximum pressure and braking torque.

        ``self_energizing``: the drum rotates so that friction moment aids
        the actuating force, ``F = (MN - Mf)/c``; otherwise ``(MN + Mf)/c``.
        A self-energizing shoe with ``Mf >= MN`` is self-locking.
        """
        m = self.moments_per_pa()
        sign = -1.0 if self_energizing else 1.0
        F_per_pa = (m["MN"] + sign * m["Mf"]) / self.c
        if pa is None:
            if F is None:
                raise ValueError("give pa or F")
            pa = F / F_per_pa
        F = F_per_pa * pa
        return {"F": F, "pa": pa, "T": self.torque_per_pa() * pa,
                "MN": m["MN"] * pa, "Mf": m["Mf"] * pa,
                "self_locking": self_energizing and m["Mf"] >= m["MN"]}

    def pin_reactions(self, pa: float, Fx: float, Fy: float, *,
                      self_energizing: bool = True) -> Dict[str, float]:
        """Hinge-pin reactions for actuating force components ``Fx, Fy``
        (x along the centre-to-pin line) for a clockwise-rotating drum with
        the friction direction set by ``self_energizing``."""
        t1, t2 = self._t
        k = pa * self.b * self.r / self.sin_theta_a
        A = 0.5 * (math.sin(t2) ** 2 - math.sin(t1) ** 2)
        B = 0.5 * (t2 - t1) - 0.25 * (math.sin(2 * t2) - math.sin(2 * t1))
        s = 1.0 if self_energizing else -1.0
        Rx = k * (A - s * self.f * B) - Fx
        Ry = k * (B + s * self.f * A) - Fy
        return {"Rx": Rx, "Ry": Ry, "R": math.hypot(Rx, Ry)}


def band_brake(D: float, f: float, phi: float, *, P1: float | None = None,
               P2: float | None = None, width: float | None = None) -> Dict[str, float]:
    """Band brake: ``P1/P2 = exp(f phi)``, torque ``(P1 - P2) D/2``,
    maximum pressure ``2 P1 / (b D)`` (needs ``width``)."""
    if (P1 is None) == (P2 is None):
        raise ValueError("give exactly one of P1 or P2")
    e = math.exp(f * phi)
    if P1 is None:
        assert P2 is not None
        P1 = P2 * e
    else:
        P2 = P1 / e
    out: Dict[str, float] = {"P1": P1, "P2": P2, "T": (P1 - P2) * D / 2}
    if width is not None:
        out["pa"] = 2 * P1 / (width * D)
    return out


def engagement_energy(I1: float, I2: float, w1: float, w2: float) -> float:
    """Energy dissipated bringing two inertias to a common speed [J]."""
    return I1 * I2 * (w1 - w2) ** 2 / (2 * (I1 + I2))


def slip_time(I1: float, I2: float, w1: float, w2: float, T: float) -> float:
    """Slip duration under constant clutch torque ``T`` [s]."""
    return I1 * I2 * abs(w1 - w2) / (T * (I1 + I2))


def temperature_rise(E: float, mass: float, cp: float = 500.0) -> float:
    """Bulk temperature rise ``E / (m cp)`` [K] (cp default for steel/cast iron)."""
    return E / (mass * cp)
