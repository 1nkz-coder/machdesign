"""Threaded fasteners, bolted joints and power screws.

Threads
    ISO metric coarse and UNC thread data, tensile stress and minor areas.
Bolt grades
    ISO property classes and SAE grades (proof, yield, tensile strength and
    fully corrected endurance strength of rolled threads).
Tension joints
    Bolt and member stiffness (frustum and Wileman methods), joint constant,
    preload and tightening torque, load sharing, yield, overload, separation
    and fatigue factors of safety.
Shear joints
    Eccentrically loaded bolt groups.
Power screws
    Raising/lowering torque, self-locking, efficiency and thread stresses.

SI units throughout.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Literal, Optional, Sequence, Tuple

from .units import MPa, accepts_quantities, inch, ksi, mm

__all__ = [
    "Thread", "metric_thread", "unc_thread", "METRIC_COARSE_PITCH", "UNC_TPI",
    "BoltGrade", "bolt_grade", "BOLT_GRADES",
    "bolt_stiffness", "member_stiffness", "member_stiffness_wileman", "joint_constant",
    "preload", "tightening_torque", "BoltedJoint", "JointResult",
    "bolt_group_shear", "PowerScrew",
]


# ---------------------------------------------------------------------------
# Thread data
# ---------------------------------------------------------------------------
#: ISO metric coarse pitches [mm] by nominal diameter [mm].
METRIC_COARSE_PITCH: Dict[float, float] = {
    1.6: 0.35, 2: 0.4, 2.5: 0.45, 3: 0.5, 3.5: 0.6, 4: 0.7, 5: 0.8, 6: 1.0, 8: 1.25,
    10: 1.5, 12: 1.75, 14: 2.0, 16: 2.0, 20: 2.5, 24: 3.0, 30: 3.5, 36: 4.0, 42: 4.5,
    48: 5.0, 56: 5.5, 64: 6.0, 72: 6.0, 80: 6.0, 90: 6.0, 100: 6.0,
}

#: UNC threads per inch by nominal size (name: (diameter in, TPI)).
UNC_TPI: Dict[str, Tuple[float, int]] = {
    "#4": (0.1120, 40), "#6": (0.1380, 32), "#8": (0.1640, 32), "#10": (0.1900, 24),
    "#12": (0.2160, 24), "1/4": (0.2500, 20), "5/16": (0.3125, 18), "3/8": (0.3750, 16),
    "7/16": (0.4375, 14), "1/2": (0.5000, 13), "9/16": (0.5625, 12), "5/8": (0.6250, 11),
    "3/4": (0.7500, 10), "7/8": (0.8750, 9), "1": (1.0000, 8), "1 1/4": (1.2500, 7),
    "1 1/2": (1.5000, 6),
}


@dataclass(frozen=True)
class Thread:
    """Basic thread geometry (SI)."""

    d: float
    """Major (nominal) diameter [m]."""
    p: float
    """Pitch [m]."""
    At: float
    """Tensile stress area [m^2]."""
    Ar: float
    """Minor (root) area [m^2]."""
    name: str = ""

    @property
    def dm(self) -> float:
        """Approximate mean (pitch) diameter [m]."""
        return self.d - 0.649519 * self.p

    @property
    def dr(self) -> float:
        """Minor diameter from ``Ar`` [m]."""
        return math.sqrt(4 * self.Ar / math.pi)

    @property
    def Ad(self) -> float:
        """Major-diameter (shank) area [m^2]."""
        return math.pi * self.d**2 / 4


def metric_thread(d_mm: float, pitch_mm: Optional[float] = None) -> Thread:
    """ISO metric thread ``M d x p`` (coarse pitch by default). Arguments in mm."""
    if pitch_mm is None:
        try:
            pitch_mm = METRIC_COARSE_PITCH[d_mm]
        except KeyError:
            raise ValueError(f"no coarse pitch for M{d_mm}; give pitch_mm") from None
    d, p = d_mm * mm, pitch_mm * mm
    At = math.pi / 4 * (d - 0.938194 * p) ** 2
    Ar = math.pi / 4 * (d - 1.226869 * p) ** 2
    return Thread(d, p, At, Ar, name=f"M{d_mm:g}x{pitch_mm:g}")


def unc_thread(size: str) -> Thread:
    """Unified coarse thread, e.g. ``unc_thread("1/2")`` (1/2-13 UNC)."""
    try:
        d_in, n = UNC_TPI[size]
    except KeyError:
        raise ValueError(f"unknown UNC size '{size}'; options: {list(UNC_TPI)}") from None
    At = math.pi / 4 * (d_in - 0.9743 / n) ** 2 * inch**2
    Ar = math.pi / 4 * (d_in - 1.299038 / n) ** 2 * inch**2
    return Thread(d_in * inch, inch / n, At, Ar, name=f"{size}-{n} UNC")


# ---------------------------------------------------------------------------
# Bolt grades
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class BoltGrade:
    name: str
    Sp: float
    """Minimum proof strength [Pa]."""
    Sy: float
    """Minimum yield strength [Pa]."""
    Sut: float
    """Minimum tensile strength [Pa]."""
    Se: Optional[float] = None
    """Fully corrected endurance strength (rolled threads, includes Kf) [Pa]."""
    size_range: str = ""


def _iso(name, Sp, Sy, Sut, Se=None, rng=""):
    return BoltGrade(name, Sp * MPa, Sy * MPa, Sut * MPa, None if Se is None else Se * MPa, rng)


def _sae(name, Sp, Sy, Sut, Se=None, rng=""):
    return BoltGrade(name, Sp * ksi, Sy * ksi, Sut * ksi, None if Se is None else Se * ksi, rng)


#: Proof, yield and tensile strengths: ISO 898-1 and SAE J429 (checked against
#: published copies). Endurance strengths ``Se`` (rolled threads, fully
#: corrected) are from Shigley's *Mechanical Engineering Design*, Table 8-17;
#: these could not be re-checked against an independent source.
BOLT_GRADES: Dict[str, BoltGrade] = {g.name: g for g in [
    _iso("4.6", 225, 240, 400, rng="M5-M36"),
    _iso("4.8", 310, 340, 420, rng="M1.6-M16"),
    _iso("5.8", 380, 420, 520, rng="M5-M24"),
    _iso("8.8", 600, 660, 830, 129, rng="M16-M36"),
    _iso("9.8", 650, 720, 900, 140, rng="M1.6-M16"),
    _iso("10.9", 830, 940, 1040, 162, rng="M5-M36"),
    _iso("12.9", 970, 1100, 1220, 190, rng="M1.6-M36"),
    _sae("SAE 1", 33, 36, 60, rng="1/4-1 1/2 in"),
    _sae("SAE 2", 55, 57, 74, rng="1/4-3/4 in"),
    _sae("SAE 4", 65, 100, 115, rng="1/4-1 1/2 in"),
    _sae("SAE 5", 85, 92, 120, 18.6, rng="1/4-1 in"),
    _sae("SAE 5.2", 85, 92, 120, rng="1/4-1 in"),
    _sae("SAE 7", 105, 115, 133, 20.6, rng="1/4-1 1/2 in"),
    _sae("SAE 8", 120, 130, 150, 23.2, rng="1/4-1 1/2 in"),
]}


def bolt_grade(name: str) -> BoltGrade:
    """Look up an ISO property class (``"8.8"``) or SAE grade (``"SAE 5"``)."""
    try:
        return BOLT_GRADES[name]
    except KeyError:
        raise KeyError(f"unknown grade '{name}'; options: {list(BOLT_GRADES)}") from None


# ---------------------------------------------------------------------------
# Stiffness
# ---------------------------------------------------------------------------
def metric_threaded_length(d: float, L: float) -> float:
    """Standard threaded length of a metric bolt [m] (2d+6, 2d+12, 2d+25 mm)."""
    Lm, dm = L / mm, d / mm
    if Lm <= 125:
        LT = 2 * dm + 6
    elif Lm <= 200:
        LT = 2 * dm + 12
    else:
        LT = 2 * dm + 25
    return min(LT, Lm) * mm


__all__.append("metric_threaded_length")


@accepts_quantities
def bolt_stiffness(thread: Thread, grip: float, *, bolt_length: Optional[float] = None,
                   threaded_length: Optional[float] = None, E: float = 207e9) -> float:
    """Bolt stiffness ``kb = Ad At E / (Ad lt + At ld)`` [N/m].

    Parameters
    ----------
    thread : bolt thread
    grip : clamped length ``l`` [m]
    bolt_length : overall bolt length ``L``; if omitted the bolt is assumed
        threaded through the whole grip (conservative, stiffness of a stud)
    threaded_length : thread length ``LT``; defaults to the metric standard
    """
    Ad, At = thread.Ad, thread.At
    if bolt_length is None:
        ld, lt = 0.0, grip
    else:
        LT = metric_threaded_length(thread.d, bolt_length) if threaded_length is None \
            else threaded_length
        ld = max(0.0, bolt_length - LT)
        ld = min(ld, grip)
        lt = grip - ld
    return Ad * At * E / (Ad * lt + At * ld)


def _frustum(E: float, d: float, D: float, t: float, alpha: float) -> float:
    ta = math.tan(alpha)
    num = (2 * t * ta + D - d) * (D + d)
    den = (2 * t * ta + D + d) * (D - d)
    return math.pi * E * d * ta / math.log(num / den)


@accepts_quantities
def member_stiffness(d: float, layers: Sequence[Tuple[float, float]], *,
                     D: Optional[float] = None, alpha_deg: float = 30.0) -> float:
    """Member stiffness of a bolted joint by the pressure-cone (frustum) method.

    Parameters
    ----------
    d : bolt diameter [m]
    layers : ``(thickness, E)`` of each clamped member from head to nut
        (include washers as layers if desired)
    D : washer-face diameter [m], default ``1.5 d``
    alpha_deg : cone half-angle (30 deg is standard)

    Two cones grow from the head and nut faces and meet at mid-grip; each
    layer is split where it crosses mid-grip, and all frusta act in series.
    """
    D = 1.5 * d if D is None else D
    alpha = math.radians(alpha_deg)
    grip = sum(t for t, _ in layers)
    half = grip / 2
    inv = 0.0
    # walk from the head side
    for side_layers in (list(layers), list(reversed(layers))):
        pos, Dcur = 0.0, D
        for t, E in side_layers:
            if pos >= half - 1e-15:
                break
            seg = min(t, half - pos)
            inv += 1.0 / _frustum(E, d, Dcur, seg, alpha)
            Dcur += 2 * seg * math.tan(alpha)
            pos += seg
    return 1.0 / inv


@accepts_quantities
def member_stiffness_wileman(d: float, grip: float, E: float, *, A: float = 0.78715,
                             B: float = 0.62873) -> float:
    """Wileman et al. member stiffness ``km = E d A exp(B d / l)``.

    Default ``A, B`` are for steel; aluminum 0.79670, 0.63816; copper 0.79568,
    0.63553; gray cast iron 0.77871, 0.61616.
    """
    return E * d * A * math.exp(B * d / grip)


def joint_constant(kb: float, km: float) -> float:
    """Fraction of the external load carried by the bolt: ``C = kb / (kb + km)``."""
    return kb / (kb + km)


# ---------------------------------------------------------------------------
# Preload and torque
# ---------------------------------------------------------------------------
@accepts_quantities
def preload(thread: Thread, Sp: float, *, permanent: bool = False,
            fraction: Optional[float] = None) -> float:
    """Recommended preload ``Fi = 0.75 At Sp`` (reusable) or ``0.90 At Sp`` (permanent)."""
    f = fraction if fraction is not None else (0.90 if permanent else 0.75)
    return f * thread.At * Sp


@accepts_quantities
def tightening_torque(Fi: float, d: float, K: float = 0.2, *, thread: Optional[Thread] = None,
                      f: Optional[float] = None, fc: Optional[float] = None,
                      dc: Optional[float] = None) -> float:
    """Tightening torque [N m].

    Short form ``T = K Fi d`` (K = 0.2 dry/unplated, about 0.18 lubricated).
    If ``thread``, ``f`` (thread friction) and ``fc`` (collar friction) are
    given, the full form for a 60 deg thread is used with collar mean
    diameter ``dc`` (default ``1.25 d``).
    """
    if thread is None or f is None:
        return K * Fi * d
    fc = f if fc is None else fc
    dc = 1.25 * d if dc is None else dc
    dm, lead = thread.dm, thread.p
    sec_a = 1 / math.cos(math.radians(30))
    tan_l = lead / (math.pi * dm)
    thread_t = Fi * dm / 2 * (tan_l + f * sec_a) / (1 - f * tan_l * sec_a)
    return thread_t + Fi * fc * dc / 2


# ---------------------------------------------------------------------------
# Tension joint
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class JointResult:
    C: float
    Fi: float
    Fb: float
    """Bolt force under the maximum external load [N]."""
    Fm: float
    """Member force (negative = compression) [N]."""
    n_proof: float
    """Yield (proof) factor ``Sp At / Fb``."""
    n_load: float
    """Load factor ``(Sp At - Fi) / (C P)``."""
    n_separation: float
    """Separation factor ``Fi / (P (1 - C))``."""
    n_fatigue: Optional[float] = None
    sigma_a: Optional[float] = None
    sigma_m: Optional[float] = None


@dataclass
class BoltedJoint:
    """A tension joint with ``n_bolts`` identical bolts sharing the external load.

    Parameters
    ----------
    thread, grade : bolt thread and property class
    grip : clamped length [m]
    layers : ``(thickness, E)`` of clamped members; default a single steel
        layer of thickness ``grip``
    bolt_length : overall bolt length (for shank/thread split)
    Fi : preload per bolt; default 75 % of proof load
    E_bolt : bolt modulus
    km, kb : override computed stiffnesses
    """

    thread: Thread
    grade: BoltGrade
    grip: float
    layers: Optional[Sequence[Tuple[float, float]]] = None
    bolt_length: Optional[float] = None
    Fi: Optional[float] = None
    n_bolts: int = 1
    E_bolt: float = 207e9
    kb: Optional[float] = None
    km: Optional[float] = None

    def __post_init__(self) -> None:
        if self.layers is None:
            self.layers = [(self.grip, 207e9)]
        if self.kb is None:
            self.kb = bolt_stiffness(self.thread, self.grip, bolt_length=self.bolt_length,
                                     E=self.E_bolt)
        if self.km is None:
            self.km = member_stiffness(self.thread.d, self.layers)
        if self.Fi is None:
            self.Fi = preload(self.thread, self.grade.Sp)

    @property
    def C(self) -> float:
        assert self.kb is not None and self.km is not None
        return joint_constant(self.kb, self.km)

    def analyze(self, P_max: float, P_min: float = 0.0, *,
                fatigue_criterion: Literal["goodman", "gerber", "asme_elliptic"] = "goodman",
                Se: Optional[float] = None) -> JointResult:
        """Analyze for a total external tensile load varying between
        ``P_min`` and ``P_max`` (shared by all bolts).

        Fatigue is evaluated when ``P_max != P_min``, using the grade's
        fully corrected endurance strength unless ``Se`` is given.
        """
        assert self.Fi is not None
        C, Fi, At = self.C, self.Fi, self.thread.At
        P = P_max / self.n_bolts
        Pmin = P_min / self.n_bolts
        Fb = C * P + Fi
        Fm = (1 - C) * P - Fi
        Sp = self.grade.Sp
        n_p = Sp * At / Fb
        n_L = math.inf if P == 0 else (Sp * At - Fi) / (C * P)
        n_0 = math.inf if P == 0 else Fi / (P * (1 - C))
        nf = sa = sm = None
        if P != Pmin:
            Se_ = self.grade.Se if Se is None else Se
            if Se_ is None:
                raise ValueError(f"grade {self.grade.name} has no endurance strength; give Se")
            sa = C * (P - Pmin) / (2 * At)
            sm = C * (P + Pmin) / (2 * At) + Fi / At
            si = Fi / At
            Sut = self.grade.Sut
            if fatigue_criterion == "goodman":
                nf = Se_ * (Sut - si) / (Sut * sa + Se_ * (sm - si))
            elif fatigue_criterion == "gerber":
                nf = (Sut * math.sqrt(Sut**2 + 4 * Se_ * (Se_ + si)) - Sut**2
                      - 2 * si * Se_) / (2 * sa * Se_)
            elif fatigue_criterion == "asme_elliptic":
                nf = Se_ / (sa * (Sp**2 + Se_**2)) * (
                    Sp * math.sqrt(Sp**2 + Se_**2 - si**2) - si * Se_)
            else:
                raise ValueError("unknown fatigue criterion")
        return JointResult(C, Fi, Fb, Fm, n_p, n_L, n_0, nf, sa, sm)


# ---------------------------------------------------------------------------
# Eccentric shear bolt groups
# ---------------------------------------------------------------------------
def bolt_group_shear(bolts: Sequence[Tuple[float, float]], Fx: float, Fy: float,
                     x_load: float, y_load: float,
                     areas: Optional[Sequence[float]] = None) -> List[Tuple[float, float, float]]:
    """Shear force on each bolt of an eccentrically loaded group.

    Primary shear is shared in proportion to bolt area; secondary shear from
    the moment about the group centroid is proportional to the distance.

    Returns
    -------
    list of ``(Fx_i, Fy_i, |F_i|)`` per bolt [N].
    """
    n = len(bolts)
    A = [1.0] * n if areas is None else list(areas)
    At = sum(A)
    xc = sum(a * x for a, (x, _) in zip(A, bolts, strict=True)) / At
    yc = sum(a * y for a, (_, y) in zip(A, bolts, strict=True)) / At
    M = (x_load - xc) * Fy - (y_load - yc) * Fx
    J = sum(a * ((x - xc) ** 2 + (y - yc) ** 2) for a, (x, y) in zip(A, bolts, strict=True))
    out = []
    for a, (x, y) in zip(A, bolts, strict=True):
        fx = Fx * a / At - M * a * (y - yc) / J
        fy = Fy * a / At + M * a * (x - xc) / J
        out.append((fx, fy, math.hypot(fx, fy)))
    return out


# ---------------------------------------------------------------------------
# Power screws
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class PowerScrew:
    """A power screw (square, Acme or trapezoidal thread).

    Parameters
    ----------
    d : major diameter [m]
    p : pitch [m]
    starts : number of thread starts (lead = starts * p)
    thread_angle_deg : full thread angle: 0 square, 29 Acme, 30 metric
        trapezoidal
    f : thread friction coefficient
    fc : collar (thrust bearing) friction coefficient (0 for a rolling bearing)
    dc : collar mean diameter [m]
    """

    d: float
    p: float
    starts: int = 1
    thread_angle_deg: float = 29.0
    f: float = 0.15
    fc: float = 0.0
    dc: float = 0.0

    @property
    def lead(self) -> float:
        return self.starts * self.p

    @property
    def dm(self) -> float:
        """Mean diameter ``d - p/2`` [m]."""
        return self.d - self.p / 2

    @property
    def dr(self) -> float:
        """Root diameter ``d - p`` [m]."""
        return self.d - self.p

    @property
    def _sec(self) -> float:
        return 1 / math.cos(math.radians(self.thread_angle_deg / 2))

    @property
    def lead_angle(self) -> float:
        return math.atan(self.lead / (math.pi * self.dm))

    def torque_raise(self, F: float) -> float:
        """Torque to raise (move against) load ``F`` [N m]."""
        dm, l, f, s = self.dm, self.lead, self.f, self._sec
        return (F * dm / 2 * (l + math.pi * f * dm * s) / (math.pi * dm - f * l * s)
                + F * self.fc * self.dc / 2)

    def torque_lower(self, F: float) -> float:
        """Torque to lower load ``F`` [N m]; negative means it back-drives."""
        dm, l, f, s = self.dm, self.lead, self.f, self._sec
        return (F * dm / 2 * (math.pi * f * dm * s - l) / (math.pi * dm + f * l * s)
                + F * self.fc * self.dc / 2)

    @property
    def self_locking(self) -> bool:
        """True if the thread will not back-drive (ignoring collar friction)."""
        return math.pi * self.f * self.dm * self._sec > self.lead

    def efficiency(self, F: float = 1.0) -> float:
        """Efficiency when raising ``F l / (2 pi T_R)``."""
        return F * self.lead / (2 * math.pi * self.torque_raise(F))

    def stresses(self, F: float, T: Optional[float] = None, *, engaged_threads: float = 1.0,
                 load_share_first: float = 0.38) -> Dict[str, float]:
        """Body and thread stresses.

        Returns axial and torsional stress in the screw body, von Mises stress
        at the root surface, and bearing and root-bending stresses in the most
        heavily loaded thread (which carries ``load_share_first`` of ``F``).
        """
        T = self.torque_raise(F) if T is None else T
        dr = self.dr
        sig_ax = -4 * F / (math.pi * dr**2)
        tau = 16 * T / (math.pi * dr**3)
        Ft = load_share_first * F
        nt = engaged_threads
        bearing = -2 * Ft / (math.pi * self.dm * nt * self.p)
        bending = 6 * Ft / (math.pi * dr * nt * self.p)
        vm = math.sqrt(sig_ax**2 + 3 * tau**2)
        return {"axial": sig_ax, "torsion": tau, "von_mises_body": vm,
                "thread_bearing": bearing, "thread_bending": bending}
