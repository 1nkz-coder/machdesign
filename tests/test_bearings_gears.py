"""Tests for rolling bearings, journal bearings and gears."""

import math

import pytest

from machdesign import bearings as br
from machdesign import gears as gr
from machdesign import journal_bearings as jb
from machdesign.units import MPa, inch, kN, mm


# ------------------------------------------------------------ rolling --------
def test_l10_life():
    assert br.l10_life(20e3, 10e3) == pytest.approx(8e6)
    assert br.l10_life(20e3, 10e3, "roller") == pytest.approx(2 ** (10 / 3) * 1e6)
    assert br.life_hours(60e6, 1000) == pytest.approx(1000)


def test_rating_reliability_round_trip():
    FD, LD = 2 * kN, 30000 * 60 * 1200
    for R in (0.9, 0.95, 0.99):
        C = br.rated_load_required(FD, LD, R, af=1.2)
        assert br.reliability(C, FD, LD, af=1.2) == pytest.approx(R, abs=1e-9)
    # higher reliability needs a bigger bearing
    assert br.rated_load_required(FD, LD, 0.99) > br.rated_load_required(FD, LD, 0.9)
    # at the rating life and R = 0.9 the Weibull gives C10 ~ FD
    assert br.rated_load_required(FD, 1e6, 0.9) == pytest.approx(FD, rel=0.01)


def test_timken_rating():
    C = br.rated_load_required(5e3, 90e6, 0.9, kind="roller", dist=br.WEIBULL_TIMKEN)
    assert C == pytest.approx(5e3, rel=0.01)


def test_ball_equivalent_load():
    Fe, X, Y, e = br.ball_equivalent_load(Fr=5e3, Fa=200.0, C0=20e3)
    assert (X, Y) == (1.0, 0.0) and Fe == 5e3
    Fe, X, Y, e = br.ball_equivalent_load(Fr=2e3, Fa=2e3, C0=20e3)  # Fa/C0 = 0.1
    assert X == 0.56 and e == pytest.approx(0.2923, abs=1e-4)
    assert Fe == pytest.approx(0.56 * 2e3 + Y * 2e3)


def test_tapered_roller_equivalent_loads():
    FeA, FeB = br.tapered_roller_equivalent_loads(4000, 3000, 1000)
    FiB = 0.47 * 3000 / 1.5
    assert FeA == pytest.approx(0.4 * 4000 + 1.5 * (FiB + 1000))
    assert FeB == 3000
    # large induced thrust at A pushes load onto B
    FeA, FeB = br.tapered_roller_equivalent_loads(10000, 1000, 0)
    assert FeA == 10000 and FeB == pytest.approx(0.4 * 1000 + 1.5 * 0.47 * 10000 / 1.5)


def test_variable_load_and_system():
    Fe = br.variable_load_equivalent([1000, 2000], [0.5, 0.5])
    assert Fe == pytest.approx(((1000**3 + 2000**3) / 2) ** (1 / 3))
    assert br.system_reliability([0.95, 0.98]) == pytest.approx(0.931)


def test_select_bearing():
    sel = br.select_bearing(Fr=3 * kN, LD=20000 * 60 * 1500, RD=0.95)
    b, Creq, R = sel
    assert b.C10 >= Creq and R >= 0.95
    smaller = [x for x in br.DEEP_GROOVE_02 if x.C10 < b.C10]
    assert all(x.C10 < Creq for x in smaller)
    assert br.select_bearing(Fr=1e6, LD=1e9) is None


# ------------------------------------------------------------ journal --------
def test_petroff_consistency():
    mu, N, r, l, c = 0.02, 30.0, 0.02, 0.04, 0.02e-3
    P = 1e6
    T = jb.petroff_torque(mu, N, r, l, c)
    f = jb.petroff_friction_coefficient(mu, N, P, r, c)
    assert T == pytest.approx(f * P * 2 * r * l * r)


def test_raimondi_boyd_table_points():
    rb = jb.raimondi_boyd(0.121)
    assert rb.h0_over_c == pytest.approx(0.4) and rb.friction_var == pytest.approx(3.22)
    rb = jb.raimondi_boyd(0.135)
    assert 0.4 < rb.h0_over_c < 0.6
    with pytest.raises(ValueError):
        jb.raimondi_boyd(5.0)


def test_ocvirk():
    mu, N, r, L, c = 0.03, 50.0, 0.025, 0.02, 0.025e-3
    res = jb.ocvirk(0.6, mu, N, r, L, c)
    back = jb.ocvirk_eccentricity(res.load, mu, N, r, L, c)
    assert back.eccentricity == pytest.approx(0.6, abs=1e-8)
    # attitude angle -> 90 deg as eps -> 0
    assert jb.ocvirk(1e-6, mu, N, r, L, c).attitude_deg == pytest.approx(90, abs=1e-3)
    assert res.p_max > res.load / (2 * r * L)


def test_film_temperature_solver():
    # viscosity falling with temperature (deg C)
    def mu(T):
        return 0.08 * math.exp(-0.035 * (T - 40))

    out = jb.solve_film_temperature(mu, 40.0, W=4000, N=30, r=0.02, length=0.04, c=0.03e-3)
    rb = out["rb"]
    dT = jb.temperature_rise(rb.friction_var, rb.flow_var, rb.side_flow_ratio, out["P"])
    assert out["Tf"] == pytest.approx(40 + dT / 2, rel=1e-6)
    assert out["h0"] > 0 and out["power_loss"] > 0


# -------------------------------------------------------------- gears --------
def test_interference_limits():
    assert gr.min_pinion_teeth(1) == 13
    assert gr.min_pinion_teeth(4) == 16
    assert gr.min_pinion_teeth(rack=True) == 18
    assert gr.max_gear_teeth(13) == 16
    assert gr.max_gear_teeth(16) == 101
    assert math.isinf(gr.max_gear_teeth(18))


def test_lewis():
    assert gr.lewis_form_factor(17) == 0.303
    assert gr.lewis_form_factor(23) == pytest.approx((0.331 + 0.337) / 2)
    assert gr.lewis_form_factor(math.inf) == 0.485
    assert gr.lewis_stress(1000, 0.03, 0.004, 0.3, 1.2) == pytest.approx(1.2 * 1000 / (
        0.03 * 0.004 * 0.3))
    assert gr.barth_velocity_factor(0, "cut") == 1.0


def test_spur_geometry():
    g = gr.SpurHelicalMesh(module=4 * mm, NP=17, NG=52, face=40 * mm)
    assert g.dP == pytest.approx(68 * mm) and g.center_distance == pytest.approx(138 * mm)
    assert 1.2 < g.contact_ratio < 2.0
    assert g.I == pytest.approx(math.cos(math.radians(20)) * math.sin(math.radians(20)) / 2
                                * 52 / 69)
    f = g.forces(torque_pinion=50.0)
    assert f["Wt"] == pytest.approx(50 / 0.034)
    assert f["Wr"] == pytest.approx(f["Wt"] * math.tan(math.radians(20)))
    assert g.interference_free


def test_helical_geometry_and_forces():
    h = gr.SpurHelicalMesh(module=3 * mm, NP=20, NG=60, face=30 * mm, helix_deg=25)
    assert h.phi_t == pytest.approx(math.atan(math.tan(math.radians(20))
                                              / math.cos(math.radians(25))))
    assert h.dP == pytest.approx(20 * 3 * mm / math.cos(math.radians(25)))
    f = h.forces(torque_pinion=100)
    assert f["Wa"] == pytest.approx(f["Wt"] * math.tan(math.radians(25)))
    assert f["W"] ** 2 == pytest.approx(f["Wt"] ** 2 + f["Wr"] ** 2 + f["Wa"] ** 2, rel=1e-9)
    assert h.face_contact_ratio > 0


def test_agma_factors():
    # tabulated 191 sqrt(MPa) (2300 sqrt(psi)) is a rounded value of about 190
    assert gr.elastic_coefficient(207e9, 0.292, 207e9, 0.292) / math.sqrt(MPa) == pytest.approx(
        190, abs=1.0)
    assert gr.agma_reliability_factor(0.99) == 1.0
    assert gr.agma_reliability_factor(0.95) == pytest.approx(0.658 - 0.0759 * math.log(0.05))
    assert gr.agma_reliability_factor(0.9999) == pytest.approx(1.50, abs=0.005)
    assert gr.agma_reliability_factor(0.9) == pytest.approx(0.85, abs=0.005)
    # Kv increases with speed and with lower quality
    assert gr.agma_dynamic_factor(10, 6) > gr.agma_dynamic_factor(5, 6)
    assert gr.agma_dynamic_factor(10, 6) > gr.agma_dynamic_factor(10, 10)
    assert gr.through_hardened_bending_strength(200) / MPa == pytest.approx(194.9)
    assert gr.through_hardened_contact_strength(200) / MPa == pytest.approx(644)
    assert gr.agma_hardness_ratio_factor(200, 200, 3) == 1.0
    assert gr.agma_rim_factor(None, 0.01) == 1.0
    assert gr.agma_rim_factor(0.005, 0.01) == pytest.approx(1.6 * math.log(2.242 / 0.5))
    # Km for 1.5 in face, 1.7 in pinion, commercial enclosed: about 1.22
    Km = gr.agma_load_distribution_factor(1.5 * inch, 1.7 * inch)
    assert Km == pytest.approx(1.22, abs=0.01)


def test_agma_rating_scales_correctly():
    g = gr.SpurHelicalMesh(module=4 * mm, NP=17, NG=52, face=40 * mm)
    kw = dict(rpm_pinion=1800, J_pinion=0.30, J_gear=0.40, HB_pinion=240, HB_gear=200)
    r1 = g.agma(power=5e3, **kw)
    r2 = g.agma(power=10e3, **kw)
    # bending stress is linear in load, contact stress goes with sqrt(load)
    assert r2.sigma_bending[0] == pytest.approx(2 * r1.sigma_bending[0])
    assert r2.sigma_contact == pytest.approx(math.sqrt(2) * r1.sigma_contact)
    assert r2.S_F[0] == pytest.approx(r1.S_F[0] / 2)
    assert "SF" in r1.summary()


def test_bevel():
    b = gr.BevelPair(module=5 * mm, NP=20, NG=40, face=25 * mm)
    assert b.gamma == pytest.approx(math.atan(0.5))
    f = b.forces(100)
    tp = math.tan(math.radians(20))
    assert f["Wr_pinion"] / f["Wa_pinion"] == pytest.approx(1 / math.tan(b.gamma))
    assert math.hypot(f["Wr_pinion"], f["Wa_pinion"]) == pytest.approx(f["Wt"] * tp)


def test_worm():
    w = gr.WormSet(px=0.25 * inch, NW=2, NG=30, dW=2 * inch, phi_n_deg=14.5,
                   face_gear=1 * inch)
    assert w.ratio == 15
    assert w.lead_angle == pytest.approx(math.atan(0.5 / (math.pi * 2)))
    f = 0.05
    e = w.efficiency(f)
    F = w.forces(torque_gear=100.0, f=f)
    # efficiency = output power / input power
    n_w = 100.0
    P_in = F["T_worm"] * n_w
    P_out = 100.0 * n_w / w.ratio
    assert P_out / P_in == pytest.approx(e, rel=1e-9)
    assert 0 < gr.worm_friction_coefficient(w.sliding_velocity(1800)) < 0.1
    assert w.agma_allowable_load(1800) > 0
    assert w.self_locking(0.1)


def test_trains():
    assert gr.train_value([20, 16], [40, 48]) == pytest.approx(1 / 6)
    # sun fixed (n_first = 0), ring is last with e = -N_sun/N_ring ... solve arm
    assert gr.planetary_speed(-0.25, n_first=0, n_arm=100) == pytest.approx(125)
    assert gr.planetary_speed(-0.25, n_first=0, n_last=125) == pytest.approx(100)
    assert gr.planetary_speed(-0.25, n_last=125, n_arm=100) == pytest.approx(0)
    sols = gr.compound_train_teeth(12, reverted=True)
    (N2, N3, N4, N5), r = sols[0]
    assert r == pytest.approx(12) and N2 + N3 == N4 + N5
