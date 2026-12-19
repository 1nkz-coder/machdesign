"""Roller chains (ANSI standard) and wire rope.

Roller chain
    Pitch diameter, chain speed, chordal speed variation, length in pitches,
    centre distance, link-plate and roller-bushing power limits, multiple
    strand factors and allowable power.
Wire rope
    Tension (with acceleration and rope weight), bending stress over a sheave,
    equivalent bending load, static and fatigue factors of safety, bearing
    pressure on the sheave.

SI units; chain power ratings are evaluated in their published US form.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict

from .units import hp, inch

__all__ = [
    "ANSI_PITCH", "MULTI_STRAND_FACTOR", "RollerChain",
    "WireRope", "WIRE_ROPES",
]

#: ANSI chain number -> pitch [m].
ANSI_PITCH = {n: n // 10 / 8 * inch if n not in (25, 35, 41) else
              {25: 0.25, 35: 0.375, 41: 0.5}[n] * inch
              for n in (25, 35, 40, 41, 50, 60, 80, 100, 120, 140, 160, 180, 200, 240)}

#: Multiple-strand factor K2.
MULTI_STRAND_FACTOR = {1: 1.0, 2: 1.7, 3: 2.5, 4: 3.3, 5: 3.9, 6: 4.6, 8: 6.0}


@dataclass
class RollerChain:
    """A roller chain drive.

    Parameters
    ----------
    number : ANSI chain number (e.g. 40, 60)
    N1, N2 : driving (small) and driven sprocket teeth
    strands : number of strands
    """

    number: int
    N1: int
    N2: int
    strands: int = 1

    @property
    def pitch(self) -> float:
        return ANSI_PITCH[self.number]

    def pitch_diameter(self, N: int) -> float:
        """``p / sin(180 deg / N)`` [m]."""
        return self.pitch / math.sin(math.pi / N)

    @property
    def ratio(self) -> float:
        return self.N2 / self.N1

    def speed(self, rpm_small: float) -> float:
        """Average chain velocity ``N p n`` [m/s]."""
        return self.N1 * self.pitch * rpm_small / 60

    def chordal_speed_variation(self) -> float:
        """``(Vmax - Vmin)/V = pi/N (1/sin(180/N) - 1/tan(180/N))`` on the small sprocket."""
        a = math.pi / self.N1
        return math.pi / self.N1 * (1 / math.sin(a) - 1 / math.tan(a))

    def length_pitches(self, C: float) -> float:
        """Chain length in pitches for centre distance ``C`` (round up to an even integer)."""
        Cp = C / self.pitch
        return 2 * Cp + (self.N1 + self.N2) / 2 + (self.N2 - self.N1) ** 2 / (4 * math.pi**2 * Cp)

    def center_distance(self, L_pitches: float) -> float:
        """Centre distance [m] for a chain of ``L_pitches`` links."""
        A = (self.N1 + self.N2) / 2 - L_pitches
        Cp = 0.25 * (-A + math.sqrt(A**2 - 8 * ((self.N2 - self.N1) / (2 * math.pi)) ** 2))
        return Cp * self.pitch

    def power_ratings(self, rpm_small: float) -> Dict[str, float]:
        """Single-strand power limits [W]: link-plate fatigue ``H1`` and
        roller-bushing impact ``H2``; the rating is the smaller."""
        p = self.pitch / inch
        n, N = rpm_small, self.N1
        H1 = 0.004 * N**1.08 * n**0.9 * p ** (3 - 0.07 * p)
        Kr = 29.0 if self.number in (25, 35) else (3.4 if self.number == 41 else 17.0)
        H2 = 1000 * Kr * N**1.5 * p**0.8 / n**1.5
        return {"link_plate": H1 * hp, "roller_bushing": H2 * hp, "rated": min(H1, H2) * hp}

    def allowable_power(self, rpm_small: float, *, Ks: float = 1.0, nd: float = 1.0) -> float:
        """Allowable power ``K2 H_rated / (Ks nd)`` [W] with service factor
        ``Ks`` and design factor ``nd``."""
        K2 = MULTI_STRAND_FACTOR[self.strands]
        return K2 * self.power_ratings(rpm_small)["rated"] / (Ks * nd)


# ---------------------------------------------------------------------------
# Wire rope
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class WireRope:
    """Wire rope properties as multiples of the rope diameter ``d``.

    ``area_coef``: metal area ``Am = area_coef d^2``; ``wire_coef``: wire
    diameter ``dw = wire_coef d``; ``weight_coef``: weight per length
    ``w = weight_coef d^2`` [N/m per m^2]; ``Er`` rope modulus; ``min_sheave``
    recommended minimum sheave diameter in rope diameters.
    """

    name: str
    area_coef: float
    wire_coef: float
    weight_coef: float
    Er: float
    min_sheave: float


#: Constants for common constructions (steel, fibre core) as tabulated in
#: Shigley's *Mechanical Engineering Design* (wire-rope data table): weight
#: 1.50, 1.60, 1.55, 1.45 d^2 lb/ft; rope modulus 14, 12, 11, 10 Mpsi.
#: 6x7 and 6x19 rows checked against a published copy of the table.
WIRE_ROPES = {
    "6x7": WireRope("6x7 haulage", 0.38, 0.111, 3.39e4, 96.5e9, 42),
    "6x19": WireRope("6x19 standard hoisting", 0.40, 0.067, 3.62e4, 82.7e9, 30),
    "6x37": WireRope("6x37 extra flexible", 0.40, 0.048, 3.51e4, 75.8e9, 18),
    "8x19": WireRope("8x19 extra flexible", 0.35, 0.050, 3.28e4, 68.9e9, 21),
}


def wire_rope_tension(W: float, d: float, length: float, rope: WireRope, *,
                      accel: float = 0.0, ropes: int = 1, g: float = 9.80665) -> float:
    """Tension per rope [N] lifting load ``W`` [N] with ``length`` of rope
    hanging, accelerating upward at ``accel`` [m/s^2]."""
    w = rope.weight_coef * d**2
    return (W / ropes + w * length) * (1 + accel / g)


def wire_rope_bending_stress(d: float, D_sheave: float, rope: WireRope) -> float:
    """Bending stress ``Er dw / D`` [Pa]."""
    return rope.Er * rope.wire_coef * d / D_sheave


def wire_rope_factors(W: float, d: float, D_sheave: float, length: float, rope: WireRope,
                      Fu: float, *, Su: float = 1.65e9, p_over_Su: float = 0.0014,
                      accel: float = 0.0, ropes: int = 1) -> Dict[str, float]:
    """Static and fatigue factors of safety for a hoist rope.

    Parameters
    ----------
    Fu : minimum breaking strength of the rope [N] (from the rope maker)
    Su : ultimate strength of the wire, for the fatigue check [Pa]
    p_over_Su : allowable bearing-pressure ratio for the desired number of
        bends (about 0.0014 for 10^6 bends)

    Returns ``Ft`` (tension), ``Fb`` (equivalent bending load), ``n_static``
    ``= (Fu - Fb)/Ft``, ``n_fatigue = Ff / Ft`` with ``Ff = (p/Su) Su d D / 2``,
    and the sheave bearing pressure ``p = 2 Ft / (d D)``.
    """
    Ft = wire_rope_tension(W, d, length, rope, accel=accel, ropes=ropes)
    sb = wire_rope_bending_stress(d, D_sheave, rope)
    Fb = sb * rope.area_coef * d**2
    Ff = p_over_Su * Su * d * D_sheave / 2
    return {"Ft": Ft, "Fb": Fb, "sigma_b": sb, "n_static": (Fu - Fb) / Ft,
            "n_fatigue": Ff / Ft, "bearing_pressure": 2 * Ft / (d * D_sheave)}


__all__ += ["wire_rope_tension", "wire_rope_bending_stress", "wire_rope_factors"]
