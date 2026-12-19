"""Tests for shafts, keys, fasteners, welds and springs."""

import math

import pytest

from machdesign import fasteners as fs
from machdesign import keys, shafts, springs, welds
from machdesign.units import MPa, inch, kN, ksi, lbf, mm

E = 207e9


# ----------------------------------------------------------------- shafts ----
def test_shaft_simply_supported_central_load():
    L, d, F = 0.5, 0.03, 1000.0
    I = math.pi * d**4 / 64
    s = shafts.Shaft([(L, d)], (0, L), E=E).add_force(L / 2, Fy=-F)
    assert s.reactions["A"][0] == pytest.approx(F / 2)
    assert s.deflection(L / 2)[0] == pytest.approx(-F * L**3 / (48 * E * I), rel=1e-6)
    assert s.slope(0)[0] == pytest.approx(-F * L**2 / (16 * E * I), rel=1e-6)
    assert s.max_moment()[1] == pytest.approx(F * L / 4)


def test_shaft_overhang_and_two_planes():
    L, d, F, l, a = 0.5, 0.03, 1000.0, 0.4, 0.1
    I = math.pi * d**4 / 64
    s = shafts.Shaft([(L, d)], (0, l), E=E).add_force(0.5, Fz=-F)
    assert s.deflection(0.5)[1] == pytest.approx(-F * a**2 * (l + a) / (3 * E * I), rel=1e-6)
    assert s.reactions["B"][1] == pytest.approx(F * (l + a) / l)


def test_stepped_shaft_equals_split_uniform():
    s1 = shafts.Shaft([(0.3, 0.04)], (0, 0.3)).add_force(0.1, Fy=-2000)
    s2 = shafts.Shaft([(0.1, 0.04), (0.1, 0.04), (0.1, 0.04)], (0, 0.3)).add_force(0.1, Fy=-2000)
    assert s1.deflection(0.1)[0] == pytest.approx(s2.deflection(0.1)[0], rel=1e-9)
    # a stepped shaft is stiffer than its smallest diameter and softer than its largest
    st = shafts.Shaft([(0.1, 0.03), (0.1, 0.04), (0.1, 0.03)], (0, 0.3)).add_force(0.15, Fy=-1)
    small = shafts.Shaft([(0.3, 0.03)], (0, 0.3)).add_force(0.15, Fy=-1)
    big = shafts.Shaft([(0.3, 0.04)], (0, 0.3)).add_force(0.15, Fy=-1)
    y = abs(st.deflection(0.15)[0])
    assert abs(big.deflection(0.15)[0]) < y < abs(small.deflection(0.15)[0])


def test_shaft_concentrated_moment():
    # couple M0 at midspan of simply supported beam: reactions +-M0/L
    L, M0 = 1.0, 100.0
    s = shafts.Shaft([(L, 0.05)], (0, L)).add_moment(0.5, My=M0)
    RA, RB = s.reactions["A"][0], s.reactions["B"][0]
    assert RB == pytest.approx(-M0 / L) and RA == pytest.approx(M0 / L)


def test_critical_speeds():
    L, d, m = 0.5, 0.03, 5.0
    I = math.pi * d**4 / 64
    sh = shafts.Shaft([(L, d)], (0, L), E=E)
    exact = math.sqrt(48 * E * I / (L**3 * m))
    assert shafts.rayleigh_critical_speed(sh, [(L / 2, m)]) == pytest.approx(exact, rel=1e-6)
    assert shafts.dunkerley_critical_speed(sh, [(L / 2, m)]) == pytest.approx(exact, rel=1e-6)
    w_u = shafts.uniform_shaft_critical_speed(L, d, E, 7850)
    w_r = shafts.rayleigh_critical_speed(sh, [], include_shaft_mass=7850, n_lumps=50)
    assert w_r == pytest.approx(w_u, rel=2e-3)
    # Dunkerley is a lower bound, Rayleigh an upper bound
    masses = [(0.15, 4.0), (0.35, 6.0)]
    assert shafts.dunkerley_critical_speed(sh, masses) < shafts.rayleigh_critical_speed(sh, masses)


def test_shaft_fatigue_and_design_round_trip():
    kw = dict(Ma=150.0, Tm=120.0, Kf=1.6, Kfs=1.4)
    Se, Sut, Sy = 250 * MPa, 700 * MPa, 550 * MPa
    for crit in shafts.CRITERIA:
        d = shafts.design_diameter(2.0, Se=Se, Sut=Sut, Sy=Sy, criterion=crit, **kw)
        n = shafts.fatigue_safety_factor(d, Se=Se, Sut=Sut, Sy=Sy, criterion=crit, **kw)
        assert n == pytest.approx(2.0)
    d = 0.03
    ns = {c: shafts.fatigue_safety_factor(d, Se=Se, Sut=Sut, Sy=Sy, criterion=c, **kw)
          for c in shafts.CRITERIA}
    assert ns["soderberg"] < ns["goodman"] < ns["gerber"]
    # Goodman with no mean load equals Se / sigma_a'
    sa, _ = shafts.von_mises_amplitudes(d, Ma=150, Kf=1.6)
    n = shafts.fatigue_safety_factor(d, Se=Se, Sut=Sut, Ma=150, Kf=1.6)
    assert n == pytest.approx(Se / sa)
    assert sa == pytest.approx(32 * 1.6 * 150 / (math.pi * d**3))


def test_design_diameter_iterates_size_factor():
    d = shafts.design_diameter(1.5, Sut=690 * MPa, Sy=580 * MPa, Ma=200, Tm=150,
                               Kf=1.7, Kfs=1.5)
    from machdesign import fatigue as fa
    Se = fa.marin_endurance_limit(690 * MPa, finish="machined", d=d)
    n = shafts.fatigue_safety_factor(d, Se=Se, Sut=690 * MPa, Ma=200, Tm=150, Kf=1.7, Kfs=1.5)
    assert n == pytest.approx(1.5, rel=1e-4)


def test_shaft_yield():
    n = shafts.yield_safety_factor(0.03, 500 * MPa, Ma=100, Tm=100)
    s = 32 * 100 / (math.pi * 0.03**3)
    t = 16 * 100 / (math.pi * 0.03**3)
    assert n == pytest.approx(500e6 / math.sqrt(s**2 + 3 * t**2))


# ------------------------------------------------------------------- keys ----
def test_keys():
    b, h = keys.metric_key_size(40 * mm)
    assert (b / mm, h / mm) == (12, 8)
    r = keys.parallel_key(T=300, d=40 * mm, b=b, h=h, length=40 * mm, Sy=400 * MPa)
    F = 2 * 300 / 0.04
    assert r.force == pytest.approx(F)
    assert r.n_shear == pytest.approx(0.577 * 400e6 * b * 0.04 / F)
    assert r.n_bearing == pytest.approx(400e6 * (h / 2) * 0.04 / F)
    L = keys.key_length(300, 40 * mm, b, h, 400 * MPa, r.n)
    assert L == pytest.approx(0.04)
    assert keys.shear_pin(100, 0.02, 0.005, 200e6) == pytest.approx(
        200e6 / ((100 / 0.02) / (math.pi * 0.005**2 / 4)))


# -------------------------------------------------------------- fasteners ----
def test_thread_areas_match_tables():
    m12 = fs.metric_thread(12)
    assert m12.At / mm**2 == pytest.approx(84.3, abs=0.1)
    assert m12.Ar / mm**2 == pytest.approx(76.3, abs=0.1)
    assert fs.metric_thread(20).At / mm**2 == pytest.approx(245, abs=0.5)
    half = fs.unc_thread("1/2")
    assert half.At / inch**2 == pytest.approx(0.1419, abs=1e-4)
    assert half.Ar / inch**2 == pytest.approx(0.1257, abs=1e-4)


def test_member_stiffness_closed_form():
    d, l = 12 * mm, 40 * mm
    km = fs.member_stiffness(d, [(l / 2, E), (l / 2, E)])
    a = math.tan(math.radians(30))
    ref = math.pi * a * E * d / (2 * math.log(
        (2 * a * l / 2 + 0.5 * d) * 2.5 * d / ((2 * a * l / 2 + 2.5 * d) * 0.5 * d)))
    assert km == pytest.approx(ref, rel=1e-9)
    # splitting a layer does not change stiffness
    km3 = fs.member_stiffness(d, [(10 * mm, E), (10 * mm, E), (20 * mm, E)])
    assert km3 == pytest.approx(km, rel=1e-9)
    # Wileman is close to the frustum result for steel
    assert fs.member_stiffness_wileman(d, l, E) == pytest.approx(km, rel=0.1)


def test_bolt_stiffness():
    t = fs.metric_thread(12)
    assert fs.bolt_stiffness(t, 0.05) == pytest.approx(t.At * E / 0.05)
    # with shank: stiffer than fully threaded
    kb = fs.bolt_stiffness(t, 0.05, bolt_length=0.07)
    assert kb > t.At * E / 0.05
    assert fs.metric_threaded_length(12 * mm, 0.07) == pytest.approx(30 * mm)


def test_bolted_joint_static_and_fatigue():
    t = fs.metric_thread(12)
    g = fs.bolt_grade("8.8")
    j = fs.BoltedJoint(t, g, grip=40 * mm, bolt_length=55 * mm, n_bolts=4)
    assert j.Fi == pytest.approx(0.75 * t.At * g.Sp)
    r = j.analyze(80 * kN)
    P = 20 * kN
    assert r.Fb == pytest.approx(j.C * P + j.Fi)
    assert r.n_separation == pytest.approx(j.Fi / (P * (1 - j.C)))
    assert r.n_load == pytest.approx((g.Sp * t.At - j.Fi) / (j.C * P))
    rf = j.analyze(80 * kN, 0.0)
    assert rf.n_fatigue is not None
    # Goodman: the failure point on the load line from (sigma_i, 0) lies on the line
    si = j.Fi / t.At
    nf = rf.n_fatigue
    Sa = nf * rf.sigma_a
    Sm = si + nf * (rf.sigma_m - si)
    assert Sa / g.Se + Sm / g.Sut == pytest.approx(1.0)
    rg = j.analyze(80 * kN, 0.0, fatigue_criterion="gerber")
    assert rg.n_fatigue > nf


def test_tightening_torque_short_form():
    assert fs.tightening_torque(10e3, 0.012) == pytest.approx(0.2 * 10e3 * 0.012)
    t = fs.metric_thread(12)
    T = fs.tightening_torque(10e3, 0.012, thread=t, f=0.15, fc=0.15)
    assert 0.15 < T / (10e3 * 0.012) < 0.25  # full form gives a K near 0.2


def test_bolt_group_shear():
    bolts = [(0, 0), (0.1, 0), (0, 0.1), (0.1, 0.1)]
    f = fs.bolt_group_shear(bolts, 0, -4000, 0.05, 0.05)
    assert all(fi[2] == pytest.approx(1000) for fi in f)
    f = fs.bolt_group_shear(bolts, 0, -4000, 0.35, 0.05)
    assert sum(fi[1] for fi in f) == pytest.approx(-4000)
    assert sum(fi[0] for fi in f) == pytest.approx(0, abs=1e-9)
    # moment balance about centroid (0.05, 0.05)
    M = sum((x - 0.05) * fy - (y - 0.05) * fx for (x, y), (fx, fy, _) in zip(bolts, f, strict=True))
    assert M == pytest.approx(0.3 * -4000)


def s0_lower_check(F):
    s0 = fs.PowerScrew(d=32 * mm, p=4 * mm, starts=2, thread_angle_deg=0, f=0.08)
    return s0.torque_lower(F) == pytest.approx(-0.466, abs=0.001)


def test_power_screw_worked_example():
    # Square thread, 32 mm major, 4 mm pitch, double thread, f = fc = 0.08,
    # collar 40 mm, load 6.4 kN: TR = 15.94 + 10.24, TL = -0.466 + 10.24, e = 0.311
    s = fs.PowerScrew(d=32 * mm, p=4 * mm, starts=2, thread_angle_deg=0, f=0.08,
                      fc=0.08, dc=40 * mm)
    F = 6.4 * kN
    assert s.dm / mm == 30 and s.dr / mm == 28 and s.lead / mm == 8
    assert s.torque_raise(F) == pytest.approx(26.18, abs=0.01)
    assert s.torque_lower(F) == pytest.approx(9.77, abs=0.01)
    assert s0_lower_check(F)
    s0 = fs.PowerScrew(d=32 * mm, p=4 * mm, starts=2, thread_angle_deg=0, f=0.08)
    assert s0.torque_raise(F) == pytest.approx(15.94, abs=0.01)
    assert s.efficiency(F) == pytest.approx(0.311, abs=0.001)
    # thread alone back-drives (pi f dm < l); collar friction holds the load
    assert not s.self_locking
    st = s0.stresses(F)
    assert st["torsion"] / MPa == pytest.approx(3.70, abs=0.01)
    assert st["axial"] / MPa == pytest.approx(-10.39, abs=0.01)
    assert st["thread_bearing"] / MPa == pytest.approx(-12.9, abs=0.05)
    assert st["thread_bending"] / MPa == pytest.approx(41.5, abs=0.1)


# ------------------------------------------------------------------ welds ----
def test_weld_unit_moments():
    b, d, h = 0.1, 0.15, 6 * mm
    two = welds.WeldGroup.rectangle(h, b, d, sides="verticals")
    assert two.Ju == pytest.approx(d * (3 * b**2 + d**2) / 6)
    box = welds.WeldGroup.rectangle(h, b, d)
    assert box.Ju == pytest.approx((b + d) ** 3 / 6)
    hz = welds.WeldGroup.rectangle(h, b, d, sides="horizontals")
    assert hz.Iu == pytest.approx(b * d**2 / 2)
    circ = welds.WeldGroup.circle(h, 0.05)
    assert circ.Ju == pytest.approx(2 * math.pi * 0.05**3, rel=1e-4)
    assert box.centroid == pytest.approx((b / 2, d / 2))


def test_weld_stresses():
    h = 6 * mm
    g = welds.WeldGroup.rectangle(h, 0.1, 0.1)
    tau, _ = g.torsion(0, -10e3, 0.05, 0.05)
    assert tau == pytest.approx(10e3 / g.throat_area)
    tau_e, pt = g.torsion(0, -10e3, 0.25, 0.05)
    assert tau_e > tau and pt in [(0.1, 0), (0.1, 0.1), (0, 0), (0, 0.1)]
    assert welds.fillet_weld_stress(10e3, h, 0.1) == pytest.approx(10e3 / (0.707 * h * 0.1))
    assert welds.allowable_shear("E70xx") == pytest.approx(0.3 * 482e6)
    tb = g.bending(V=5e3, M=500.0)
    assert tb == pytest.approx(math.hypot(5e3 / g.throat_area, 500 * 0.05 / g.I))


# ---------------------------------------------------------------- springs ----
def test_music_wire_strength_and_rate():
    mw = springs.wire("music")
    d = 0.037 * inch
    assert mw.Sut(d) / ksi == pytest.approx(324, rel=0.005)
    s = springs.CompressionSpring(d=d, D=0.4005 * inch, Na=10.5, material=mw,
                                  ends="squared", L0=0.5 * inch)
    assert s.k / (lbf / inch) == pytest.approx(4.13, rel=0.01)
    assert s.Nt == 12.5
    assert s.Ls == pytest.approx(d * 13.5)
    assert springs.bergstrasser_factor(s.C) == pytest.approx(1.124, abs=1e-3)


def test_compression_spring_relations():
    mw = springs.wire("music wire A228")
    s = springs.CompressionSpring(d=2 * mm, D=16 * mm, Na=10, material=mw, L0=60 * mm)
    F = 50.0
    assert s.stress(F) == pytest.approx(springs.bergstrasser_factor(8) * 8 * F * 0.016
                                        / (math.pi * 0.002**3))
    assert s.k == pytest.approx(0.002**4 * mw.G / (8 * 0.016**3 * 10))
    assert s.Fs == pytest.approx(s.k * (0.06 - 0.024))
    # pitch and free length are inverse operations
    s2 = springs.CompressionSpring(d=2 * mm, D=16 * mm, Na=10, material=mw, pitch=s.coil_pitch)
    assert s2.free_length == pytest.approx(0.06)
    Lc = s.critical_length("fixed_fixed")
    assert Lc == pytest.approx(math.pi * 0.016 / 0.5 * math.sqrt(
        2 * (mw.E - mw.G) / (2 * mw.G + mw.E)))
    assert s.is_stable()
    # Gerber >= Goodman, fully reversed equals Sse / tau_a
    ng = s.fatigue_safety_factor(60, 20, criterion="gerber")
    nG = s.fatigue_safety_factor(60, 20, criterion="goodman")
    assert ng > nG
    assert s.surge_frequency > 0


def test_extension_torsion_belleville():
    hd = springs.wire("hard-drawn")
    e = springs.ExtensionSpring(d=2 * mm, D=14 * mm, Nb=20, material=hd, Fi=20.0)
    assert e.Na == pytest.approx(20 + hd.G / hd.E)
    lo, hi = e.preferred_initial_stress_range()
    assert lo < hi
    sA, tB = e.hook_stresses(100.0)
    assert sA > tB > 0
    assert e.deflection(10.0) == 0.0
    t = springs.TorsionSpring(d=2 * mm, D=20 * mm, Nb=6, material=springs.wire("music"))
    assert t.stress(1.0) == pytest.approx(t.Ki * 32 / (math.pi * 0.002**3))
    assert t.k_per_turn == pytest.approx(0.002**4 * t.material.E / (10.8 * 0.02 * 6))
    assert t.diameter_under_load(1) == pytest.approx(0.02 * 6 / 7)
    b = springs.BellevilleSpring(Do=50 * mm, Di=25 * mm, t=1 * mm, h=1.41 * mm)
    assert b._K[0] == pytest.approx(0.689, abs=1e-3)
    assert b.force(0) == 0
    # h/t = 1.41: load near flat is nearly constant
    assert b.force(1.2 * mm) == pytest.approx(b.force(1.41 * mm), rel=0.05)
    assert b.stress_inner_top(1 * mm) < 0
