"""v1.0 validation: verified data tables, Kt fits, helical J, bevel AGMA rating."""

import math

import pytest

from machdesign import bearings as br
from machdesign import chains, fasteners, keys, materials, springs
from machdesign import concentration as kc
from machdesign import gears as gr
from machdesign import tooth_form as tf
from machdesign.units import GPa, MPa, inch, ksi, lbf, mm


# ----------------------------------------------- verified data tables -------
@pytest.mark.parametrize("name,C,C0", [("6201", 7.28, 3.10), ("6205", 14.8, 7.80),
                                       ("6208", 32.5, 19.0), ("6210", 37.1, 23.2),
                                       ("6214", 63.7, 45.0), ("6220", 127.0, 93.0)])
def test_skf_ratings(name, C, C0):
    b = {x.designation: x for x in br.DEEP_GROOVE_02}[name]
    assert b.C10 / 1e3 == pytest.approx(C) and b.C0 / 1e3 == pytest.approx(C0)


def test_skf_table_monotonic():
    t = br.DEEP_GROOVE_02
    assert all(a.bore < b.bore and a.C10 < b.C10 for a, b in zip(t, t[1:], strict=False))


@pytest.mark.parametrize("name,Sut,Sy", [
    ("AISI 1018 CD", 440, 370), ("AISI 1035 CD", 550, 460), ("AISI 1040 CD", 590, 490),
    ("AISI 1050 HR", 620, 340), ("AISI 1050 CD", 690, 580), ("AISI 4140 Q&T 540C", 1054, 903),
    ("AISI 4340 Q&T 540C", 1254, 1116), ("Al 2024-T3", 483, 345), ("Al 6061-T6", 310, 276),
    ("Ti-6Al-4V Annealed", 950, 880), ("AISI 4340 Annealed", 745, 470),
])
def test_material_values_match_published(name, Sut, Sy):
    m = materials.get(name)
    assert m.Sut / MPa == pytest.approx(Sut) and m.Sy / MPa == pytest.approx(Sy)


@pytest.mark.parametrize("cls,Sp,Sy,Sut", [("4.6", 225, 240, 400), ("4.8", 310, 340, 420),
                                           ("5.8", 380, 420, 520), ("8.8", 600, 660, 830),
                                           ("9.8", 650, 720, 900), ("10.9", 830, 940, 1040),
                                           ("12.9", 970, 1100, 1220)])
def test_iso_898_classes(cls, Sp, Sy, Sut):
    g = fasteners.bolt_grade(cls)
    assert (g.Sp / MPa, g.Sy / MPa, g.Sut / MPa) == pytest.approx((Sp, Sy, Sut))


def test_sae_grades():
    for name, (Sp, Sut) in {"SAE 2": (55, 74), "SAE 5": (85, 120), "SAE 8": (120, 150)}.items():
        g = fasteners.bolt_grade(name)
        assert (g.Sp / ksi, g.Sut / ksi) == pytest.approx((Sp, Sut))


def test_din_6885_keys():
    expected = {7: (2, 2), 20: (6, 6), 25: (8, 7), 35: (10, 8), 40: (12, 8), 47: (14, 9),
                55: (16, 10), 80: (22, 14), 90: (25, 14), 100: (28, 16), 120: (32, 18),
                220: (50, 28)}
    for d, (b, h) in expected.items():
        kb, kh = keys.metric_key_size(d * mm)
        assert (kb / mm, kh / mm) == (b, h)


def test_wire_rope_and_spring_constants():
    assert chains.WIRE_ROPES["6x7"].Er == pytest.approx(14e6 * 6894.757, rel=0.002)
    assert chains.WIRE_ROPES["6x19"].Er == pytest.approx(12e6 * 6894.757, rel=0.002)
    lbft = 4.4482216 / 0.3048
    for k, c in {"6x7": 1.50, "6x19": 1.60, "6x37": 1.55, "8x19": 1.45}.items():
        assert chains.WIRE_ROPES[k].weight_coef == pytest.approx(c * lbft / inch**2, rel=0.01)
    # A in SI from US: A_SI = 6.895 (25.4)^m A_US (music wire 201 kpsi in^m)
    mw = springs.wire("music")
    assert mw.A_MPa == pytest.approx(6.894757 * 25.4**0.145 * 201, rel=0.003)
    oq = springs.wire("oil-tempered")
    assert oq.A_MPa == pytest.approx(6.894757 * 25.4**0.187 * 147, rel=0.003)
    assert springs.wire("302").G == pytest.approx(69.0 * GPa)


# ------------------------------------------------------------ Kt fits -------
def test_stepped_shaft_kt_matches_chart_example():
    # D = 38, d = 32, r = 3 mm in bending: chart value 1.65
    assert kc.kt_stepped_shaft(38 * mm, 32 * mm, 3 * mm) == pytest.approx(1.65, rel=0.03)


def test_kt_fit_trends_and_ranges():
    D, d = 1.5, 1.0
    vals = [kc.kt_stepped_shaft(D, d, r) for r in (0.03, 0.05, 0.1, 0.2)]
    assert all(a > b for a, b in zip(vals, vals[1:], strict=False))
    # bending > torsion for the same shoulder; tension > bending
    r = 0.1
    assert (kc.kt_stepped_shaft(D, d, r, "tension") > kc.kt_stepped_shaft(D, d, r, "bending")
            > kc.kt_stepped_shaft(D, d, r, "torsion"))
    # a groove concentrates more than a shoulder of the same depth and radius
    assert kc.kt_grooved_shaft(1.2, 1.0, 0.1) > kc.kt_stepped_shaft(1.2, 1.0, 0.1)
    with pytest.raises(ValueError):
        kc.kt_stepped_shaft(2.0, 1.0, 0.01, "torsion")  # h/r = 50 out of range
    with pytest.raises(ValueError):
        kc.kt_stepped_shaft(1.0, 1.2, 0.1)


def test_kt_fit_branches_continuous():
    # the two h/r ranges meet at h/r = 2
    D, d = 1.4, 1.0
    r = (D - d) / 2 / 2.0
    a = kc.kt_stepped_shaft(D, d, r * (1 + 1e-9), "bending")
    b = kc.kt_stepped_shaft(D, d, r * (1 - 1e-9), "bending")
    assert a == pytest.approx(b, rel=0.02)


# ---------------------------------------------------------- helical J -------
def test_helical_j_matches_agma_chart_example():
    # 18-tooth pinion, 30 deg helix, 72-tooth gear: chart 0.45 x 1.013 and 0.525 x 0.965
    assert tf.agma_j_factor_helical(18, 72, 30).J == pytest.approx(0.456, rel=0.04)
    assert tf.agma_j_factor_helical(72, 18, 30).J == pytest.approx(0.507, rel=0.04)


def test_agma_kf_constants():
    # AGMA 908: H = 0.331 - 0.436 phi, L = 0.324 - 0.492 phi, M = 0.261 + 0.545 phi, rounded
    phi = math.radians(20)
    sF, hF, rF = 2.0, 1.5, 0.4
    assert tf._kf(phi, sF, hF, rF) == pytest.approx(0.18 + (sF / rF) ** 0.15 * (sF / hF) ** 0.45)


def test_helical_rating_uses_computed_j():
    m = gr.SpurHelicalMesh(module=3 * mm, NP=18, NG=72, face=40 * mm, helix_deg=30)
    r = m.agma(power=5e3, rpm_pinion=1500, HB_pinion=250, HB_gear=220)
    assert 0.35 < r.factors["J_pinion"] < 0.55


# --------------------------------------------------------- bevel AGMA -------
def _miter():
    return gr.BevelPair(module=25.4e-3 / 5, NP=25, NG=25, face=1.10 * inch)


def test_bevel_agma_worked_example():
    # Straight miter gears, P = 5, N = 25, F = 1.10 in, 180 HB grade 1, Qv = 7,
    # outboard mounted, 600 rpm, 1e7 cycles, R = 0.99: allowable Wt = 552.6 lbf
    # (bending) and 458.1 lbf (wear)
    b = _miter()
    kw = dict(rpm_pinion=600, J_pinion=0.216, J_gear=0.216, I=0.065, HB_pinion=180,
              HB_gear=180, Qv=7, mounting="neither")
    r = b.agma(torque_pinion=552.6 * lbf * b.dP / 2, **kw)
    assert r.S_F[0] == pytest.approx(1.0, abs=0.005)
    assert r.factors["Kv"] == pytest.approx(1.299, abs=0.001)
    assert r.factors["Ks"] == pytest.approx(0.5293, abs=1e-4)
    assert r.factors["Km"] == pytest.approx(1.254, abs=1e-3)
    assert r.factors["CL_pinion"] == pytest.approx(1.32, abs=0.005)
    r = b.agma(torque_pinion=458.1 * lbf * b.dP / 2, **kw)
    assert r.S_H[0] == pytest.approx(1.0, abs=0.005)


def test_bevel_reliability_and_life_factors():
    b = _miter()
    r = b.agma(torque_pinion=50, rpm_pinion=600, J_pinion=0.216, J_gear=0.216, I=0.065,
               HB_pinion=180, HB_gear=180, life_cycles_pinion=1e9, reliability=0.995)
    assert r.factors["KR"] == pytest.approx(1.075, abs=0.001)
    assert r.factors["KL_pinion"] == pytest.approx(0.862, abs=0.001)
    assert r.factors["CL_pinion"] == pytest.approx(1.00, abs=0.005)
