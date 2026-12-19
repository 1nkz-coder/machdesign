"""Worked example: a gearbox intermediate shaft.

A stepped AISI 1050 CD shaft carries a spur gear between two bearings and an
overhung V-belt pulley outboard of bearing B. Find the bearing reactions, the
fatigue factor of safety at the critical shoulder, the bearing slopes, the
first critical speed, and size the key under the gear.
"""

import math

from machdesign import concentration as kc
from machdesign import fatigue, keys, materials, shafts
from machdesign.units import N, kg, mm, rpm

steel = materials.get("AISI 1050 CD")

shaft = shafts.Shaft(
    segments=[(40 * mm, 30 * mm), (80 * mm, 40 * mm), (40 * mm, 30 * mm)],
    supports=(20 * mm, 140 * mm),
    E=steel.E,
)
x_gear, x_pulley = 60 * mm, 155 * mm
shaft.add_force(x_gear, Fy=-4000 * N, Fz=1500 * N)   # gear radial and tangential forces
shaft.add_force(x_pulley, Fy=1800 * N)               # net belt pull
T = 250.0  # N m transmitted from gear to pulley
shaft.add_torque(x_gear, T).add_torque(x_pulley, -T)

for k, (ry, rz, r) in shaft.reactions.items():
    print(f"Bearing {k}: Ry = {ry:8.1f} N, Rz = {rz:8.1f} N, R = {r:8.1f} N")

# Critical section: shoulder at x = 120 mm (step from 40 down to 30 mm),
# which carries both bending and the transmitted torque
x_sh = 120 * mm
M = shaft.moment(x_sh + 1e-6)[2]
d = 30 * mm
r = 3 * mm  # fillet radius at the 40 -> 30 mm shoulder
Kt = kc.kt_stepped_shaft(40 * mm, d, r, "bending")
Kts = kc.kt_stepped_shaft(40 * mm, d, r, "torsion")
Kf = kc.fatigue_kf(Kt, kc.notch_sensitivity(r, steel.Sut))
Kfs = kc.fatigue_kf(Kts, kc.notch_sensitivity(r, steel.Sut, "torsion"))
Se = fatigue.marin_endurance_limit(steel.Sut, finish="machined", d=d, reliability=0.99)

print(f"\nShoulder: M = {M:.1f} N m, T = {shaft.torque(x_sh):.1f} N m, "
      f"Kt = {Kt:.2f}, Kts = {Kts:.2f}, Kf = {Kf:.2f}, Kfs = {Kfs:.2f}, "
      f"Se = {Se / 1e6:.0f} MPa")
for crit in shafts.CRITERIA:
    n = shafts.fatigue_safety_factor(d, Se=Se, Sut=steel.Sut, Sy=steel.Sy, Ma=M,
                                     Tm=shaft.torque(x_sh), Kf=Kf, Kfs=Kfs, criterion=crit)
    print(f"  n_fatigue ({crit:13s}) = {n:.2f}")
ny = shafts.yield_safety_factor(d, steel.Sy, Ma=M, Tm=shaft.torque(x_sh), Kf=Kf, Kfs=Kfs)
print(f"  n_yield                   = {ny:.2f}")

d_min = shafts.design_diameter(2.0, Sut=steel.Sut, Sy=steel.Sy, Ma=M, Tm=shaft.torque(x_sh),
                               Kf=Kf, Kfs=Kfs, reliability=0.99)
print(f"  diameter for n = 2 (DE-Goodman): {d_min / mm:.1f} mm")

for name, x in (("A", 20 * mm), ("B", 140 * mm)):
    print(f"Slope at bearing {name}: {shaft.slope(x)[2] * 1e3:.3f} mrad")
xm, dmax = shaft.max_deflection()
print(f"Max deflection {dmax * 1e6:.1f} um at x = {xm / mm:.0f} mm")

w = shafts.rayleigh_critical_speed(shaft, [(x_gear, 3.5 * kg), (x_pulley, 2.0 * kg)],
                                   include_shaft_mass=7850)
print(f"First critical speed: {w / rpm:,.0f} rpm ({w / (2 * math.pi):.0f} Hz)")

b, h = keys.metric_key_size(40 * mm)
L = keys.key_length(T, 40 * mm, b, h, Sy=steel.Sy, n=2.5)
print(f"Key under gear: {b / mm:.0f} x {h / mm:.0f} mm, min length {L / mm:.1f} mm")
