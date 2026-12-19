import math

import pytest

from machdesign import concentration as kc
from machdesign import failure as fl
from machdesign import fracture as fr
from machdesign import materials, sections
from machdesign import stress as st
from machdesign.units import GPa, MPa, ksi, mm


# --- principal stresses / Mohr ------------------------------------------------
def test_principal_2d_classic():
    # sx=80, sy=0, txy=-50 MPa (CW positive Mohr convention example)
    s1, s2, th = st.principal_2d(80 * MPa, 0, -50 * MPa)
    assert s1 / MPa == pytest.approx(104.03, abs=0.01)
    assert s2 / MPa == pytest.approx(-24.03, abs=0.01)
    assert math.degrees(th) == pytest.approx(-25.67, abs=0.01)
    # transforming by theta_p gives zero shear
    _, _, t = st.transform_2d(80 * MPa, 0, -50 * MPa, th)
    assert abs(t) < 1e-6


def test_principal_3d_matches_2d():
    s = st.StressState(sx=80 * MPa, txy=-50 * MPa)
    p = s.principal
    assert p[0] / MPa == pytest.approx(104.03, abs=0.01)
    assert p[1] == pytest.approx(0, abs=1e-6)
    assert s.max_shear / MPa == pytest.approx(64.03, abs=0.01)


def test_von_mises_forms_agree():
    a = st.von_mises(sx=100, sy=-40, txy=30)
    b = st.von_mises_2d(100, -40, 30)
    assert a == pytest.approx(b)
    assert st.von_mises_2d(0, 0, 50) == pytest.approx(50 * math.sqrt(3))


def test_mohr_circle():
    mc = st.mohr_circle(60, -20, 30)
    assert mc.center == 20 and mc.radius == pytest.approx(50)


# --- cylinders, fits, disks ---------------------------------------------------
def test_thick_cylinder_boundaries():
    ri, ro, p = 0.05, 0.1, 50 * MPa
    st_i, sr_i, sl = st.thick_cylinder(ri, ri, ro, pi=p)
    _, sr_o, _ = st.thick_cylinder(ro, ri, ro, pi=p)
    assert sr_i == pytest.approx(-p)
    assert sr_o == pytest.approx(0, abs=1e-6)
    assert st_i == pytest.approx(p * (ro**2 + ri**2) / (ro**2 - ri**2))
    assert sl == pytest.approx(p * ri**2 / (ro**2 - ri**2))


def test_press_fit_same_material_closed_form():
    E, nu = 207 * GPa, 0.292
    R, ri, ro, delta = 0.025, 0.0, 0.05, 0.02 * mm
    p = st.press_fit_pressure(delta, R, ri, ro, E, E, nu, nu)
    p_ref = E * delta / R * ((ro**2 - R**2) * (R**2 - ri**2) / (2 * R**2 * (ro**2 - ri**2)))
    assert p == pytest.approx(p_ref)


def test_rotating_solid_disk_center():
    rho, w, nu, ro = 7850, 300.0, 0.3, 0.2
    stt, srr = st.rotating_disk(0.0, 0.0, ro, w, rho, nu)
    assert stt == pytest.approx(srr)
    assert srr == pytest.approx(rho * w**2 * (3 + nu) / 8 * ro**2)


def test_curved_beam_rectangular():
    ri, ro, b = 0.05, 0.1, 0.02
    h = ro - ri
    rn = st.curved_beam_rectangular_rn(ri, ro)
    rc = (ri + ro) / 2
    A = b * h
    M = 1000.0
    si = st.curved_beam_stress(M, ri, rn, rc, A)
    so = st.curved_beam_stress(M, ro, rn, rc, A)
    assert si > 0 > so
    assert abs(si) > abs(so)  # inner fibre stress is larger
    # moment equilibrium: integral of sigma*(rn - r) dA = M
    import numpy as np
    r = np.linspace(ri, ro, 20001)
    sig = M * (rn - r) / (A * (rc - rn) * r)
    assert np.trapezoid(sig * (rn - r) * b, r) == pytest.approx(M, rel=1e-4)
    assert np.trapezoid(sig * b, r) == pytest.approx(0, abs=1e-3 * M / A * A)


def test_hertz_spheres_and_cylinders():
    E, nu = 207 * GPa, 0.3
    hs = st.hertz_spheres(1000.0, 0.02, 0.02, E, E, nu, nu)
    # load equilibrium: F = 2/3 pmax * pi a^2
    assert 2 / 3 * hs.p_max * math.pi * hs.a**2 == pytest.approx(1000.0)
    sx, _, sz, _ = hs.subsurface(0.0, nu)
    assert sz == pytest.approx(-hs.p_max)
    assert sx == pytest.approx(-hs.p_max * (1 + 2 * nu) / 2)
    hc = st.hertz_cylinders(1000.0, 0.01, 0.02, math.inf, E, E, nu, nu)
    assert math.pi / 2 * hc.p_max * hc.b * 0.01 == pytest.approx(1000.0)
    # max shear about 0.30 pmax at z ~ 0.786 b
    *_, tmax = hc.subsurface(0.786 * hc.b, nu)
    assert tmax / hc.p_max == pytest.approx(0.30, abs=0.01)


# --- sections -----------------------------------------------------------------
def test_sections():
    c = sections.circle(0.02)
    assert c.J == pytest.approx(math.pi * 0.02**4 / 32)
    assert c.max_transverse_shear_stress(1000) == pytest.approx(4 / 3 * 1000 / c.A)
    r = sections.rectangle(0.01, 0.02)
    assert r.max_transverse_shear_stress(1000) == pytest.approx(1.5 * 1000 / r.A)
    # square torsion constant ~ 0.1406 a^4, Wt ~ 0.208 a^3
    sq = sections.rectangle(0.01, 0.01)
    assert sq.J == pytest.approx(0.1406 * 0.01**4, rel=2e-3)
    assert sq.Wt == pytest.approx(0.208 * 0.01**3, rel=3e-3)


# --- static failure -----------------------------------------------------------
def test_failure_theories_ductile():
    Sy = 300 * MPa
    state = (100 * MPa, -100 * MPa)  # pure shear tau = 100
    assert fl.distortion_energy(state, Sy) == pytest.approx(300 / (100 * math.sqrt(3)))
    assert fl.max_shear_stress(state, Sy) == pytest.approx(1.5)
    # uniaxial: all agree
    for f in (fl.distortion_energy, fl.max_shear_stress):
        assert f((150 * MPa, 0), Sy) == pytest.approx(2.0)
    # plane stress, both positive: Tresca uses s1 - 0
    assert fl.max_shear_stress((150 * MPa, 100 * MPa), Sy) == pytest.approx(2.0)


def test_brittle_theories_cast_iron():
    ci = materials.get("Gray Cast Iron ASTM 30")
    Sut, Suc = ci.Sut, ci.Suc
    # sA = 50, sB = -150 MPa (|sB/sA| > 1)
    s = (50 * MPa, -150 * MPa)
    n_cm = fl.brittle_coulomb_mohr(s, Sut, Suc)
    assert 1 / n_cm == pytest.approx(50 / 214 + 150 / 752)
    n_mm = fl.modified_mohr(s, Sut, Suc)
    assert 1 / n_mm == pytest.approx((752 - 214) * 50 / (752 * 214) + 150 / 752)
    assert n_mm >= n_cm
    # |sB/sA| <= 1 -> Sut/sA
    assert fl.modified_mohr((100 * MPa, -50 * MPa), Sut, Suc) == pytest.approx(2.14)
    assert fl.static_safety_factor(s, ci) == pytest.approx(n_mm)


def test_static_auto_uses_von_mises_for_steel():
    steel = materials.get("AISI 1018 CD")
    s = st.StressState(sx=100 * MPa, txy=60 * MPa)
    assert fl.static_safety_factor(s, steel) == pytest.approx(steel.Sy / s.von_mises)


# --- stress concentration -----------------------------------------------------
def test_neuber_kf_shaft_shoulder_example():
    # Sut = 690 MPa, r = 3 mm, Kt = 1.65 -> sqrt(a) = 0.0622 sqrt(in), Kf = 1.55
    sa = kc.neuber_constant_sqrt(690 * MPa) / math.sqrt(0.0254)
    assert sa == pytest.approx(0.0622, abs=5e-4)
    q = kc.notch_sensitivity(3 * mm, 690 * MPa)
    assert kc.fatigue_kf(1.65, q) == pytest.approx(1.55, abs=0.005)


def test_kt_closed_forms():
    assert kc.kt_elliptical_hole(1, 1) == 3.0
    assert kc.kt_circular_hole_biaxial(-1) == 4.0
    assert kc.kt_circular_hole_finite_width(0, 1) == 3.0
    assert kc.kt_circular_hole_finite_width(0.5, 1) == pytest.approx(2.16, abs=0.01)


def test_kfm():
    assert kc.mean_stress_kfm(2.0, 50 * MPa, 50 * MPa, 300 * MPa) == 2.0
    assert kc.mean_stress_kfm(2.0, 200 * MPa, 10 * MPa, 300 * MPa) == 0.0
    assert kc.mean_stress_kfm(2.0, 50 * MPa, 150 * MPa, 300 * MPa) == pytest.approx(
        (300 - 100) / 150)


# --- fracture -----------------------------------------------------------------
def test_fracture():
    KIc, sigma = 50e6, 200e6
    ac = fr.critical_crack_length(KIc, sigma)
    assert fr.stress_intensity(sigma, ac) == pytest.approx(KIc)
    assert fr.fracture_safety_factor(KIc, sigma, ac / 4) == pytest.approx(2.0)


def test_paris_closed_form_matches_numeric():
    C, m = 6.9e-12 / (1e6) ** 3, 3.0  # C for MPa*sqrt(m), m/cycle -> SI
    n1 = fr.paris_cycles(1e-3, 10e-3, 100e6, C, m, 1.12)
    n2 = fr.paris_cycles(1e-3, 10e-3, 100e6, C, m, lambda a: 1.12)
    assert n1 == pytest.approx(n2, rel=1e-6)
    assert n1 > 0


def test_materials_db():
    s = materials.get("aisi-1045 cd")
    assert s.Sy / MPa == 530
    assert s.is_ductile
    assert not materials.get("Gray Cast Iron ASTM 30").is_ductile
    assert materials.get("AISI 1018 CD").G == pytest.approx(79.3 * GPa)
    with pytest.raises(KeyError):
        materials.get("unobtainium")
    custom = s.with_(Sut=700 * MPa, name="my 1045")
    assert custom.Sut == 700 * MPa and s.Sut == 630 * MPa
    assert ksi > 0
