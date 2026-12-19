"""Gears.

Geometry
    Spur and helical involute geometry (metric module), interference limits,
    transverse contact ratio, straight bevel geometry, worm geometry.
Forces
    Spur, helical, straight bevel and worm (with friction) mesh forces.
Bending (Lewis)
    Lewis form factor and stress with Barth velocity factors.
AGMA 2001 rating (stress method as published in standard machine design texts)
    Dynamic, size, load-distribution, rim, overload, reliability, stress-cycle
    and hardness-ratio factors, elastic coefficient, pitting geometry factor
    ``I``, through-hardened steel strengths, and bending/contact safety
    factors for spur and helical gear pairs.
Worm gearing
    Sliding velocity, friction coefficient, efficiency and AGMA allowable load.
Gear trains
    Train value, planetary (epicyclic) speeds, two-stage compound train
    tooth-count search.

SI units. The AGMA bending geometry factor ``J`` can be given from the
AGMA 908 chart, or computed for spur and helical gears from the generated
tooth form (:mod:`machdesign.tooth_form`) by leaving ``J_pinion``/``J_gear``
unset. Straight bevel gears are rated by ANSI/AGMA 2003 (:meth:`BevelPair.agma`).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from itertools import product
from typing import Dict, List, Literal, Optional, Sequence, Tuple

import numpy as np

from .units import MPa, inch, lbf

__all__ = [
    # geometry
    "min_pinion_teeth", "max_gear_teeth", "SpurHelicalMesh",
    "BevelPair", "WormSet", "worm_friction_coefficient",
    # Lewis
    "LEWIS_Y", "lewis_form_factor", "barth_velocity_factor", "lewis_stress",
    # AGMA
    "agma_dynamic_factor", "agma_size_factor", "agma_load_distribution_factor",
    "agma_rim_factor", "OVERLOAD_FACTOR", "agma_reliability_factor",
    "agma_bending_cycle_factor", "agma_pitting_cycle_factor", "agma_hardness_ratio_factor",
    "elastic_coefficient", "through_hardened_bending_strength",
    "through_hardened_contact_strength", "AGMAResult", "BevelAGMAResult",
    # trains
    "train_value", "planetary_speed", "compound_train_teeth",
]

ToothForm = Literal["full_depth", "stub"]
Enclosure = Literal["open", "commercial", "precision", "extra_precision"]


# ---------------------------------------------------------------------------
# Interference
# ---------------------------------------------------------------------------
def min_pinion_teeth(ratio: float = 1.0, phi_deg: float = 20.0, *, k: float = 1.0,
                     helix_deg: float = 0.0, rack: bool = False) -> int:
    """Smallest pinion that avoids interference for gear ratio ``ratio = NG/NP``.

    ``k = 1`` full depth, 0.8 stub. ``helix_deg`` for helical gears
    (uses the transverse pressure angle).
    """
    psi = math.radians(helix_deg)
    phit = math.atan(math.tan(math.radians(phi_deg)) / math.cos(psi))
    s2 = math.sin(phit) ** 2
    if rack:
        return math.ceil(2 * k * math.cos(psi) / s2 - 1e-9)
    m = ratio
    N = 2 * k * math.cos(psi) / ((1 + 2 * m) * s2) * (m + math.sqrt(m**2 + (1 + 2 * m) * s2))
    return math.ceil(N - 1e-9)


def max_gear_teeth(NP: int, phi_deg: float = 20.0, *, k: float = 1.0) -> float:
    """Largest spur gear that can mesh with an ``NP``-tooth pinion without
    interference (``inf`` if any gear will do)."""
    s2 = math.sin(math.radians(phi_deg)) ** 2
    den = 4 * k - 2 * NP * s2
    if den <= 0:
        return math.inf
    return math.floor((NP**2 * s2 - 4 * k**2) / den)


# ---------------------------------------------------------------------------
# Lewis
# ---------------------------------------------------------------------------
#: Lewis form factor ``Y`` for 20 deg full-depth teeth (diametral-pitch form).
LEWIS_Y = {
    12: 0.245, 13: 0.261, 14: 0.277, 15: 0.290, 16: 0.296, 17: 0.303, 18: 0.309,
    19: 0.314, 20: 0.322, 21: 0.328, 22: 0.331, 24: 0.337, 26: 0.346, 28: 0.353,
    30: 0.359, 34: 0.371, 38: 0.384, 43: 0.397, 50: 0.409, 60: 0.422, 75: 0.435,
    100: 0.447, 150: 0.460, 300: 0.472, 400: 0.480,
}
_Y_RACK = 0.485


def lewis_form_factor(N: float) -> float:
    """Lewis ``Y`` for 20 deg full-depth teeth, interpolated (``inf`` = rack)."""
    if math.isinf(N):
        return _Y_RACK
    ns = sorted(LEWIS_Y)
    if N < ns[0]:
        raise ValueError("table starts at 12 teeth")
    if N > ns[-1]:
        # interpolate in 1/N towards the rack value
        return float(np.interp(1 / N, [0.0, 1 / ns[-1]], [_Y_RACK, LEWIS_Y[ns[-1]]]))
    return float(np.interp(N, ns, [LEWIS_Y[n] for n in ns]))


def barth_velocity_factor(V: float, process: Literal["cast", "cut", "hobbed", "ground"]
                          = "hobbed") -> float:
    """Barth velocity factor ``Kv`` (``V`` pitch-line velocity in m/s)."""
    if process == "cast":
        return (3.05 + V) / 3.05
    if process == "cut":
        return (6.1 + V) / 6.1
    if process == "hobbed":
        return (3.56 + math.sqrt(V)) / 3.56
    if process == "ground":
        return (5.56 + math.sqrt(V)) / 5.56
    raise ValueError("process must be cast, cut, hobbed or ground")


def lewis_stress(Wt: float, face: float, module: float, Y: float, Kv: float = 1.0) -> float:
    """Lewis bending stress ``Kv Wt / (F m Y)`` [Pa]."""
    return Kv * Wt / (face * module * Y)


# ---------------------------------------------------------------------------
# AGMA factors
# ---------------------------------------------------------------------------
def agma_dynamic_factor(V: float, Qv: int) -> float:
    """AGMA dynamic factor ``Kv = ((A + sqrt(200 V))/A)^B`` (``V`` m/s, quality ``Qv`` 3-12)."""
    if not 3 <= Qv <= 12:
        raise ValueError("Qv must be between 3 and 12")
    B = 0.25 * (12 - Qv) ** (2 / 3)
    A = 50 + 56 * (1 - B)
    Vmax = (A + Qv - 3) ** 2 / 200
    if V > Vmax * 1.0001:
        import warnings

        warnings.warn(f"V = {V:.1f} m/s exceeds the limit {Vmax:.1f} m/s for Qv = {Qv}",
                      stacklevel=2)
    return ((A + math.sqrt(200 * V)) / A) ** B


def agma_size_factor(face: float, module: float, Y: float) -> float:
    """AGMA size factor ``Ks = 1.192 (F sqrt(Y) / P)^0.0535`` (min 1)."""
    F_in = face / inch
    P = 25.4e-3 / module  # teeth per inch
    return max(1.0, 1.192 * (F_in * math.sqrt(Y) / P) ** 0.0535)


_CMA = {
    "open": (0.247, 0.0167, -0.765e-4),
    "commercial": (0.127, 0.0158, -0.930e-4),
    "precision": (0.0675, 0.0128, -0.926e-4),
    "extra_precision": (0.00360, 0.0102, -0.822e-4),
}


def agma_load_distribution_factor(face: float, d_pinion: float, *,
                                  enclosure: Literal["open", "commercial", "precision",
                                                     "extra_precision"] = "commercial",
                                  crowned: bool = False, straddle_ratio: float = 0.0,
                                  adjusted_at_assembly: bool = False) -> float:
    """AGMA load-distribution factor ``Km = 1 + Cmc (Cpf Cpm + Cma Ce)``.

    ``straddle_ratio`` is ``S1/S`` (offset of the pinion from the bearing
    span centre over the span); ``Cpm = 1`` if below 0.175, else 1.1.
    """
    F = face / inch
    d = d_pinion / inch
    if F > 40:
        raise ValueError("face width beyond 40 in")
    r = max(F / (10 * d), 0.05)
    if F <= 1:
        Cpf = r - 0.025
    elif F <= 17:
        Cpf = r - 0.0375 + 0.0125 * F
    else:
        Cpf = r - 0.1109 + 0.0207 * F - 0.000228 * F**2
    Cmc = 0.8 if crowned else 1.0
    Cpm = 1.0 if straddle_ratio < 0.175 else 1.1
    A, B, C = _CMA[enclosure]
    Cma = A + B * F + C * F**2
    Ce = 0.8 if adjusted_at_assembly else 1.0
    return 1 + Cmc * (Cpf * Cpm + Cma * Ce)


def agma_rim_factor(rim_thickness: Optional[float], whole_depth: float) -> float:
    """AGMA rim-thickness factor ``KB`` (1 for solid gears)."""
    if rim_thickness is None:
        return 1.0
    mB = rim_thickness / whole_depth
    return 1.6 * math.log(2.242 / mB) if mB < 1.2 else 1.0


#: Overload factor ``Ko[(power_source, driven_machine)]``.
OVERLOAD_FACTOR = {
    ("uniform", "uniform"): 1.00, ("uniform", "moderate"): 1.25, ("uniform", "heavy"): 1.75,
    ("light", "uniform"): 1.25, ("light", "moderate"): 1.50, ("light", "heavy"): 2.00,
    ("medium", "uniform"): 1.50, ("medium", "moderate"): 1.75, ("medium", "heavy"): 2.25,
}


def agma_reliability_factor(R: float) -> float:
    """AGMA reliability factor ``KR`` (``YZ``).

    Tabulated values are returned at R = 0.5, 0.9, 0.99, 0.999, 0.9999
    (0.70, 0.85, 1.00, 1.25, 1.50); the AGMA curve fit is used in between.
    """
    if not 0.5 <= R < 1:
        raise ValueError("R must be in [0.5, 1)")
    for r, k in ((0.5, 0.70), (0.9, 0.85), (0.99, 1.00), (0.999, 1.25), (0.9999, 1.50)):
        if abs(R - r) < 1e-12:
            return k
    if R < 0.99:
        return 0.658 - 0.0759 * math.log(1 - R)
    return 0.50 - 0.109 * math.log(1 - R)


def agma_bending_cycle_factor(N: float) -> float:
    """Bending stress-cycle factor ``YN = 1.3558 N^-0.0178`` (N >= 1e7).

    Below 1e7 cycles the factor depends on hardness; the 1e7 value is
    returned (conservative) - use the AGMA chart for low-cycle life.
    """
    return 1.3558 * max(N, 1e7) ** -0.0178


def agma_pitting_cycle_factor(N: float) -> float:
    """Pitting stress-cycle factor ``ZN = 1.4488 N^-0.023`` (N >= 1e7, as above)."""
    return 1.4488 * max(N, 1e7) ** -0.023


def agma_hardness_ratio_factor(HB_pinion: float, HB_gear: float, ratio: float) -> float:
    """Hardness-ratio factor ``CH`` (``ZW``) for the **gear** (through-hardened pair)."""
    h = HB_pinion / HB_gear
    if h < 1.2:
        Ap = 0.0
    elif h <= 1.7:
        Ap = 8.98e-3 * h - 8.29e-3
    else:
        Ap = 0.00698
    return 1 + Ap * (ratio - 1)


def elastic_coefficient(E1: float, nu1: float, E2: float, nu2: float) -> float:
    """Elastic coefficient ``ZE = sqrt(1 / (pi ((1-nu1^2)/E1 + (1-nu2^2)/E2)))`` [sqrt(Pa)]."""
    return math.sqrt(1 / (math.pi * ((1 - nu1**2) / E1 + (1 - nu2**2) / E2)))


def through_hardened_bending_strength(HB: float, grade: int = 1) -> float:
    """Allowable bending stress number ``St`` of through-hardened steel [Pa]."""
    return ((0.533 * HB + 88.3) if grade == 1 else (0.703 * HB + 113)) * MPa


def through_hardened_contact_strength(HB: float, grade: int = 1) -> float:
    """Allowable contact stress number ``Sc`` of through-hardened steel [Pa]."""
    return ((2.22 * HB + 200) if grade == 1 else (2.41 * HB + 237)) * MPa


# ---------------------------------------------------------------------------
# Spur / helical mesh
# ---------------------------------------------------------------------------
@dataclass
class AGMAResult:
    Wt: float
    V: float
    factors: Dict[str, float]
    sigma_bending: Tuple[float, float]
    """Bending stress (pinion, gear) [Pa]."""
    sigma_contact: float
    S_F: Tuple[float, float]
    """Bending factor of safety (pinion, gear)."""
    S_H: Tuple[float, float]
    """Wear (pitting) factor of safety (pinion, gear); compare ``S_H^2`` with ``S_F``."""

    def summary(self) -> str:
        sb = self.sigma_bending
        return (f"Wt = {self.Wt:.1f} N, V = {self.V:.2f} m/s\n"
                f"bending: pinion {sb[0] / MPa:.1f} MPa (SF {self.S_F[0]:.2f}), "
                f"gear {sb[1] / MPa:.1f} MPa (SF {self.S_F[1]:.2f})\n"
                f"contact: {self.sigma_contact / MPa:.1f} MPa "
                f"(SH pinion {self.S_H[0]:.2f}, gear {self.S_H[1]:.2f})")


@dataclass
class SpurHelicalMesh:
    """External spur or helical gear pair (metric).

    Parameters
    ----------
    module : **normal** module ``mn`` [m] (equal to the module for spur gears)
    NP, NG : pinion and gear teeth
    face : face width [m]
    phi_n_deg : normal pressure angle
    helix_deg : helix angle (0 for spur)
    k : addendum coefficient (1 full depth, 0.8 stub); dedendum 1.25 m
    """

    module: float
    NP: int
    NG: int
    face: float
    phi_n_deg: float = 20.0
    helix_deg: float = 0.0
    k: float = 1.0
    meta: dict = field(default_factory=dict)

    # -- geometry --------------------------------------------------------------
    @property
    def psi(self) -> float:
        return math.radians(self.helix_deg)

    @property
    def phi_n(self) -> float:
        return math.radians(self.phi_n_deg)

    @property
    def phi_t(self) -> float:
        """Transverse pressure angle [rad]."""
        return math.atan(math.tan(self.phi_n) / math.cos(self.psi))

    @property
    def mt(self) -> float:
        """Transverse module [m]."""
        return self.module / math.cos(self.psi)

    @property
    def ratio(self) -> float:
        return self.NG / self.NP

    @property
    def dP(self) -> float:
        return self.NP * self.mt

    @property
    def dG(self) -> float:
        return self.NG * self.mt

    @property
    def center_distance(self) -> float:
        return (self.dP + self.dG) / 2

    @property
    def addendum(self) -> float:
        return self.k * self.module

    @property
    def dedendum(self) -> float:
        return 1.25 * self.module

    @property
    def whole_depth(self) -> float:
        return self.addendum + self.dedendum

    @property
    def base_pitch_transverse(self) -> float:
        return math.pi * self.mt * math.cos(self.phi_t)

    @property
    def length_of_action(self) -> float:
        """Length of the line of action ``Z`` (transverse plane) [m]."""
        rP, rG, a = self.dP / 2, self.dG / 2, self.addendum
        rbP, rbG = rP * math.cos(self.phi_t), rG * math.cos(self.phi_t)
        return (math.sqrt((rP + a) ** 2 - rbP**2) + math.sqrt((rG + a) ** 2 - rbG**2)
                - (rP + rG) * math.sin(self.phi_t))

    @property
    def contact_ratio(self) -> float:
        """Transverse contact ratio ``Z / pb``."""
        return self.length_of_action / self.base_pitch_transverse

    @property
    def face_contact_ratio(self) -> float:
        """Axial (face) contact ratio ``F tan(psi) / pt`` for helical gears."""
        return self.face * math.tan(self.psi) / (math.pi * self.mt)

    @property
    def interference_free(self) -> bool:
        return self.NP >= min_pinion_teeth(self.ratio, self.phi_n_deg, k=self.k,
                                           helix_deg=self.helix_deg)

    @property
    def virtual_teeth(self) -> Tuple[float, float]:
        """Virtual (formative) tooth numbers ``N / cos^3(psi)``."""
        c3 = math.cos(self.psi) ** 3
        return self.NP / c3, self.NG / c3

    @property
    def I(self) -> float:
        """AGMA pitting geometry factor (external gears)."""
        mN = 1.0
        if self.helix_deg:
            pN = math.pi * self.module * math.cos(self.phi_n)
            mN = pN / (0.95 * self.length_of_action)
        return (math.cos(self.phi_t) * math.sin(self.phi_t) / (2 * mN)
                * self.ratio / (self.ratio + 1))

    # -- kinematics and forces -------------------------------------------------
    def pitch_line_velocity(self, rpm_pinion: float) -> float:
        return math.pi * self.dP * rpm_pinion / 60

    def forces(self, *, torque_pinion: Optional[float] = None,
               power: Optional[float] = None, rpm_pinion: Optional[float] = None
               ) -> Dict[str, float]:
        """Mesh forces from pinion torque (or power and speed): tangential
        ``Wt``, radial ``Wr``, axial ``Wa`` and total ``W`` [N]."""
        if torque_pinion is None:
            if power is None or rpm_pinion is None:
                raise ValueError("give torque_pinion, or power and rpm_pinion")
            torque_pinion = power / (rpm_pinion * 2 * math.pi / 60)
        Wt = 2 * torque_pinion / self.dP
        Wr = Wt * math.tan(self.phi_t)
        Wa = Wt * math.tan(self.psi)
        W = Wt / (math.cos(self.phi_n) * math.cos(self.psi))
        return {"Wt": Wt, "Wr": Wr, "Wa": Wa, "W": W, "T_pinion": torque_pinion}

    # -- AGMA rating -----------------------------------------------------------
    def agma(self, *, power: float, rpm_pinion: float, J_pinion: Optional[float] = None,
             J_gear: Optional[float] = None,
             HB_pinion: float, HB_gear: float, grade: int = 1, Qv: int = 6,
             life_cycles_pinion: float = 1e8, reliability: float = 0.99,
             Ko: float = 1.0, enclosure: Enclosure = "commercial", crowned: bool = False,
             straddle_ratio: float = 0.0, KB: float = 1.0, KT: float = 1.0,
             ZR: float = 1.0, E: Tuple[float, float] = (207e9, 207e9),
             nu: Tuple[float, float] = (0.3, 0.3),
             St: Optional[Tuple[float, float]] = None,
             Sc: Optional[Tuple[float, float]] = None) -> AGMAResult:
        """AGMA bending and pitting safety factors.

        ``J_pinion, J_gear`` from the AGMA 908 chart; if omitted they are
        computed from the generated tooth form (standard full-depth teeth, hob
        tip radius 0.25 m; spur gears loaded at the HPSTC, conventional helical
        gears by the virtual-spur-gear method). Strengths default to through-hardened
        steel of the given ``grade`` and Brinell hardnesses.
        """
        if J_pinion is None or J_gear is None:
            from .tooth_form import agma_j_factor, agma_j_factor_helical

            if self.helix_deg:
                mF = self.face_contact_ratio
                if mF <= 1.0:
                    raise ValueError("face contact ratio <= 1 (LACR helical): give J "
                                     "from the AGMA 908 tables")

                def jf(n1, n2):
                    return agma_j_factor_helical(n1, n2, self.helix_deg, self.phi_n_deg,
                                                 face_contact_ratio=mF).J
            else:
                def jf(n1, n2):
                    return agma_j_factor(n1, n2, self.phi_n_deg).J
            if J_pinion is None:
                J_pinion = jf(self.NP, self.NG)
            if J_gear is None:
                J_gear = jf(self.NG, self.NP)
        V = self.pitch_line_velocity(rpm_pinion)
        Wt = self.forces(power=power, rpm_pinion=rpm_pinion)["Wt"]
        Kv = agma_dynamic_factor(V, Qv)
        NvP, NvG = self.virtual_teeth
        YP, YG = lewis_form_factor(max(NvP, 12)), lewis_form_factor(max(NvG, 12))
        KsP = agma_size_factor(self.face, self.module, YP)
        KsG = agma_size_factor(self.face, self.module, YG)
        Km = agma_load_distribution_factor(self.face, self.dP, enclosure=enclosure,
                                           crowned=crowned, straddle_ratio=straddle_ratio)
        KR = agma_reliability_factor(reliability)
        NG_cycles = life_cycles_pinion / self.ratio
        YNP, YNG = (agma_bending_cycle_factor(life_cycles_pinion),
                    agma_bending_cycle_factor(NG_cycles))
        ZNP, ZNG = (agma_pitting_cycle_factor(life_cycles_pinion),
                    agma_pitting_cycle_factor(NG_cycles))
        CH = agma_hardness_ratio_factor(HB_pinion, HB_gear, self.ratio)
        ZE = elastic_coefficient(E[0], nu[0], E[1], nu[1])
        I = self.I

        sb = lambda Ks, J: Wt * Ko * Kv * Ks / (self.face * self.mt) * Km * KB / J  # noqa: E731
        sP, sG = sb(KsP, J_pinion), sb(KsG, J_gear)
        sc = ZE * math.sqrt(Wt * Ko * Kv * KsP * Km / (self.dP * self.face) * ZR / I)

        StP, StG = St if St is not None else (
            through_hardened_bending_strength(HB_pinion, grade),
            through_hardened_bending_strength(HB_gear, grade))
        ScP, ScG = Sc if Sc is not None else (
            through_hardened_contact_strength(HB_pinion, grade),
            through_hardened_contact_strength(HB_gear, grade))
        SF = (StP * YNP / (KT * KR * sP), StG * YNG / (KT * KR * sG))
        scG = sc * math.sqrt(KsG / KsP)
        SH = (ScP * ZNP / (KT * KR * sc), ScG * ZNG * CH / (KT * KR * scG))
        factors = dict(Kv=Kv, Ks_pinion=KsP, Ks_gear=KsG, Km=Km, Ko=Ko, KB=KB, KR=KR, KT=KT,
                       YN_pinion=YNP, YN_gear=YNG, ZN_pinion=ZNP, ZN_gear=ZNG, CH=CH,
                       ZE=ZE, I=I, J_pinion=J_pinion, J_gear=J_gear)
        return AGMAResult(Wt, V, factors, (sP, sG), sc, SF, SH)


# ---------------------------------------------------------------------------
# Straight bevel gears
# ---------------------------------------------------------------------------
@dataclass
class BevelAGMAResult:
    Wt: float
    """Tangential load at the large-end pitch diameter [N]."""
    factors: Dict[str, float]
    sigma_bending: Tuple[float, float]
    sigma_contact: float
    S_F: Tuple[float, float]
    S_H: Tuple[float, float]


@dataclass
class BevelPair:
    """Straight bevel gears on shafts at 90 deg."""

    module: float
    """Module at the large (outer) end [m]."""
    NP: int
    NG: int
    face: float
    phi_deg: float = 20.0

    @property
    def gamma(self) -> float:
        """Pinion pitch-cone angle [rad]."""
        return math.atan(self.NP / self.NG)

    @property
    def Gamma(self) -> float:
        """Gear pitch-cone angle [rad]."""
        return math.pi / 2 - self.gamma

    @property
    def dP(self) -> float:
        return self.module * self.NP

    @property
    def dG(self) -> float:
        return self.module * self.NG

    @property
    def cone_distance(self) -> float:
        return self.dP / (2 * math.sin(self.gamma))

    @property
    def r_avg_pinion(self) -> float:
        """Pinion pitch radius at the middle of the face [m]."""
        return self.dP / 2 - self.face / 2 * math.sin(self.gamma)

    @property
    def virtual_teeth(self) -> Tuple[float, float]:
        """Tredgold's approximation ``N / cos(pitch angle)``."""
        return self.NP / math.cos(self.gamma), self.NG / math.cos(self.Gamma)

    def agma(self, *, torque_pinion: Optional[float] = None, power: Optional[float] = None,
             rpm_pinion: float, J_pinion: float, J_gear: float, I: float,
             HB_pinion: float, HB_gear: float, grade: int = 1, Qv: int = 7,
             Ko: float = 1.0, mounting: Literal["both", "one", "neither"] = "neither",
             crowned: bool = False, life_cycles_pinion: float = 1e7,
             reliability: float = 0.99, KT: float = 1.0, Cf: float = 1.0,
             Cp: Optional[float] = None) -> "BevelAGMAResult":
        """ANSI/AGMA 2003 rating of straight bevel gears (stress method as
        published in standard machine design texts).

        ``J_pinion, J_gear, I`` from the AGMA 2003 charts. ``mounting``: number
        of members straddle-mounted (``Kmb`` = 1.00, 1.10, 1.25). Stresses are
        at the large-end pitch diameter. Through-hardened steel allowables
        ``sat = 44 HB + 2100 psi`` and ``sac = 341 HB + 23620 psi`` (grade 1).
        """
        from .units import psi as PSI

        if torque_pinion is None:
            if power is None:
                raise ValueError("give torque_pinion or power")
            torque_pinion = power / (rpm_pinion * 2 * math.pi / 60)
        Wt = 2 * torque_pinion / self.dP
        F_in = self.face / inch
        Pd = 25.4e-3 / self.module
        vt = math.pi * (self.dP / inch) * rpm_pinion / 12  # ft/min
        B = 0.25 * (12 - Qv) ** (2 / 3)
        A = 50 + 56 * (1 - B)
        Kv = ((A + math.sqrt(vt)) / A) ** B
        Ks = 0.4867 + 0.2132 / Pd if Pd <= 16 else 0.5
        Kmb = {"both": 1.00, "one": 1.10, "neither": 1.25}[mounting]
        Km = Kmb + 0.0036 * F_in**2
        Cs = 0.5 if F_in < 0.5 else (0.125 * F_in + 0.4375 if F_in <= 4.5 else 1.0)
        Cxc = 1.5 if crowned else 2.0
        Kx = 1.0
        if Cp is None:
            Cp = 2290 * math.sqrt(PSI)  # steel on steel
        ratio = self.NG / self.NP
        N_G = life_cycles_pinion / ratio

        def KL(N):
            if N < 3e6:
                import warnings

                warnings.warn("bending stress-cycle factor fit used below 3e6 cycles",
                              stacklevel=3)
            return 1.6831 * N**-0.0323

        def CL(N):
            return 2.0 if N < 1e4 else 3.4822 * N**-0.0602

        R = reliability
        KR = (0.50 - 0.25 * math.log10(1 - R)) if R >= 0.99 else (
            0.70 - 0.15 * math.log10(1 - R))
        CR = math.sqrt(KR)
        CH = agma_hardness_ratio_factor(HB_pinion, HB_gear, ratio)
        if grade == 1:
            sat = lambda HB: (44 * HB + 2100) * PSI  # noqa: E731
            sac = lambda HB: (341 * HB + 23620) * PSI  # noqa: E731
        else:
            sat = lambda HB: (48 * HB + 5980) * PSI  # noqa: E731
            sac = lambda HB: (363.6 * HB + 29560) * PSI  # noqa: E731
        sb = lambda J: Wt / self.face / self.module * Ko * Kv * Ks * Km / (Kx * J)  # noqa: E731
        sP, sG = sb(J_pinion), sb(J_gear)
        sc = Cp * math.sqrt(Wt * Ko * Kv * Km * Cs * Cxc / (self.face * self.dP * I))
        SF = (sat(HB_pinion) * KL(life_cycles_pinion) / (KT * KR * sP),
              sat(HB_gear) * KL(N_G) / (KT * KR * sG))
        SH = (sac(HB_pinion) * CL(life_cycles_pinion) * Cf / (KT * CR * sc),
              sac(HB_gear) * CL(N_G) * CH * Cf / (KT * CR * sc))
        factors = dict(Kv=Kv, Ks=Ks, Km=Km, Kmb=Kmb, Cs=Cs, Cxc=Cxc, Kx=Kx, Ko=Ko, KR=KR,
                       CR=CR, CH=CH, KL_pinion=KL(life_cycles_pinion), KL_gear=KL(N_G),
                       CL_pinion=CL(life_cycles_pinion), CL_gear=CL(N_G), Cp=Cp,
                       vt_fpm=vt, Pd=Pd)
        return BevelAGMAResult(Wt, factors, (sP, sG), sc, SF, SH)

    def forces(self, torque_pinion: float) -> Dict[str, float]:
        """Pinion forces at the mean radius: tangential, radial and axial [N].
        The gear's axial force equals the pinion's radial force and vice versa."""
        Wt = torque_pinion / self.r_avg_pinion
        tp = math.tan(math.radians(self.phi_deg))
        return {"Wt": Wt, "Wr_pinion": Wt * tp * math.cos(self.gamma),
                "Wa_pinion": Wt * tp * math.sin(self.gamma)}


# ---------------------------------------------------------------------------
# Worm gearing
# ---------------------------------------------------------------------------
def worm_friction_coefficient(Vs: float) -> float:
    """Friction coefficient of a hardened steel worm on a bronze gear vs
    sliding velocity ``Vs`` [m/s] (fit to typical data)."""
    v = Vs / 0.00508  # ft/min
    if v == 0:
        return 0.15
    if v <= 10:
        return 0.124 * math.exp(-0.074 * v**0.645)
    return 0.103 * math.exp(-0.110 * v**0.450) + 0.012


@dataclass
class WormSet:
    """Cylindrical worm and worm gear, shafts at 90 deg.

    Parameters
    ----------
    px : axial pitch of the worm = circular pitch of the gear [m]
    NW : worm starts (threads)
    NG : gear teeth
    dW : worm pitch diameter [m]
    phi_n_deg : normal pressure angle
    face_gear : gear face width [m]
    """

    px: float
    NW: int
    NG: int
    dW: float
    phi_n_deg: float = 20.0
    face_gear: Optional[float] = None

    @property
    def lead(self) -> float:
        return self.px * self.NW

    @property
    def lead_angle(self) -> float:
        return math.atan(self.lead / (math.pi * self.dW))

    @property
    def dG(self) -> float:
        return self.NG * self.px / math.pi

    @property
    def center_distance(self) -> float:
        return (self.dW + self.dG) / 2

    @property
    def ratio(self) -> float:
        return self.NG / self.NW

    def sliding_velocity(self, rpm_worm: float) -> float:
        return math.pi * self.dW * rpm_worm / 60 / math.cos(self.lead_angle)

    def efficiency(self, f: float) -> float:
        """Efficiency with the worm driving."""
        lam, cn = self.lead_angle, math.cos(math.radians(self.phi_n_deg))
        return (cn - f * math.tan(lam)) / (cn + f / math.tan(lam))

    def self_locking(self, f_static: float = 0.1) -> bool:
        """True if the gear cannot drive the worm (``f > cos(phi_n) tan(lambda)``)."""
        return f_static > math.cos(math.radians(self.phi_n_deg)) * math.tan(self.lead_angle)

    def forces(self, torque_gear: float, f: float) -> Dict[str, float]:
        """Forces for output torque ``torque_gear`` [N]: worm tangential/axial/
        radial, gear tangential, friction force."""
        lam, cn = self.lead_angle, math.cos(math.radians(self.phi_n_deg))
        WGt = 2 * torque_gear / self.dG
        W = WGt / (cn * math.cos(lam) - f * math.sin(lam))
        WWt = W * (cn * math.sin(lam) + f * math.cos(lam))
        WWr = W * math.sin(math.radians(self.phi_n_deg))
        Wf = f * W
        return {"W": W, "WGt": WGt, "WWt": WWt, "WWa": WGt, "WWr": WWr, "Wf": Wf,
                "T_worm": WWt * self.dW / 2}

    def agma_allowable_load(self, rpm_worm: float, *,
                            casting: Literal["sand", "chill", "centrifugal"] = "centrifugal"
                            ) -> float:
        """AGMA allowable gear tangential load ``Cs dG^0.8 Fe Cm Cv`` [N]."""
        dG = self.dG / inch
        Fe = min(self.face_gear / inch if self.face_gear else 0.67 * self.dW / inch,
                 0.67 * self.dW / inch)
        if casting == "sand":
            Cs = 1000 if dG <= 2.5 else 1190 - 477 * math.log10(dG)
        elif casting == "chill":
            Cs = 1000 if dG <= 8 else 1412 - 456 * math.log10(dG)
        else:
            Cs = 1000 if dG <= 25 else 1251 - 180 * math.log10(dG)
        mG = self.ratio
        if mG <= 20:
            Cm = 0.02 * math.sqrt(-(mG**2) + 40 * mG - 76) + 0.46
        elif mG <= 76:
            Cm = 0.0107 * math.sqrt(-(mG**2) + 56 * mG + 5145)
        else:
            Cm = 1.1483 - 0.00658 * mG
        vs = self.sliding_velocity(rpm_worm) / 0.00508
        if vs < 700:
            Cv = 0.659 * math.exp(-0.0011 * vs)
        elif vs < 3000:
            Cv = 13.31 * vs**-0.571
        else:
            Cv = 65.52 * vs**-0.774
        return Cs * dG**0.8 * Fe * Cm * Cv * lbf


# ---------------------------------------------------------------------------
# Gear trains
# ---------------------------------------------------------------------------
def train_value(drivers: Sequence[int], driven: Sequence[int]) -> float:
    """Train value ``e = prod(driver teeth) / prod(driven teeth)``
    (output speed = e x input speed, sign not included)."""
    return float(np.prod(drivers) / np.prod(driven))


def planetary_speed(e: float, *, n_first: Optional[float] = None,
                    n_last: Optional[float] = None, n_arm: Optional[float] = None) -> float:
    """Solve ``(n_last - n_arm) / (n_first - n_arm) = e`` for the missing speed.

    ``e`` is the train value from the first to the last gear with the arm
    fixed, **including sign** (negative for an external-internal reversal).
    Give exactly two of the three speeds.
    """
    given = [v is not None for v in (n_first, n_last, n_arm)]
    if sum(given) != 2:
        raise ValueError("give exactly two of n_first, n_last, n_arm")
    if n_last is None:
        assert n_first is not None and n_arm is not None
        return e * (n_first - n_arm) + n_arm
    if n_first is None:
        assert n_arm is not None
        return (n_last - n_arm) / e + n_arm
    return (n_last - e * n_first) / (1 - e)


def compound_train_teeth(ratio: float, *, min_teeth: int = 16, max_teeth: int = 100,
                         reverted: bool = False, tol: float = 1e-9, top: int = 5
                         ) -> List[Tuple[Tuple[int, int, int, int], float]]:
    """Two-stage compound reduction ``(N2/N3) (N4/N5) = 1/ratio`` search.

    Returns up to ``top`` solutions ``((N2, N3, N4, N5), achieved_ratio)``
    sorted by ratio error then total teeth. ``reverted=True`` requires
    ``N2 + N3 == N4 + N5`` (coaxial input and output, same module).
    """
    sols = []
    rng = range(min_teeth, max_teeth + 1)
    for N2, N4 in product(rng, rng):
        for N3 in rng:
            if N3 < N2:
                continue
            r1 = N3 / N2
            N5f = ratio / r1 * N4
            for N5 in {math.floor(N5f), math.ceil(N5f)}:
                if not min_teeth <= N5 <= max_teeth:
                    continue
                if reverted and N2 + N3 != N4 + N5:
                    continue
                r = r1 * N5 / N4
                sols.append(((N2, N3, N4, N5), r, abs(r - ratio), N2 + N3 + N4 + N5))
    sols.sort(key=lambda s: (0.0 if s[2] <= tol else s[2], s[3]))
    return [(s[0], s[1]) for s in sols[:top]]
