"""Worked example: a single-stage spur gear reducer.

A 7.5 kW motor at 1450 rpm drives a 3:1 spur reducer (17/51 teeth, 4 mm
module, 45 mm face, quality 7). Through-hardened grade 1 steel: pinion
250 HB, gear 210 HB. Uniform motor, moderate shock from the driven machine;
99 % reliability;
pinion life 10^9 cycles. Then pick the pinion-shaft bearings.
"""

from machdesign import bearings as br
from machdesign import gears as gr
from machdesign.units import kW, mm

mesh = gr.SpurHelicalMesh(module=4 * mm, NP=17, NG=51, face=45 * mm)
print(f"dP = {mesh.dP / mm:.0f} mm, dG = {mesh.dG / mm:.0f} mm, "
      f"C = {mesh.center_distance / mm:.0f} mm, contact ratio = {mesh.contact_ratio:.2f}, "
      f"interference-free: {mesh.interference_free}")

P, n = 7.5 * kW, 1450
F = mesh.forces(power=P, rpm_pinion=n)
print(f"Wt = {F['Wt']:.0f} N, Wr = {F['Wr']:.0f} N")

res = mesh.agma(
    power=P, rpm_pinion=n,
    J_pinion=0.30, J_gear=0.41,          # from the AGMA 908 chart for 17/51 teeth
    HB_pinion=250, HB_gear=210, Qv=7, Ko=gr.OVERLOAD_FACTOR[("uniform", "moderate")],
    life_cycles_pinion=1e9, reliability=0.99,
)
print(res.summary())

# Same rating with J computed from the generated tooth form instead of the chart
auto = mesh.agma(power=P, rpm_pinion=n, HB_pinion=250, HB_gear=210, Qv=7,
                 Ko=gr.OVERLOAD_FACTOR[("uniform", "moderate")], life_cycles_pinion=1e9)
print(f"Computed J: pinion {auto.factors['J_pinion']:.3f}, gear {auto.factors['J_gear']:.3f}"
      f" -> SF pinion {auto.S_F[0]:.2f}, gear {auto.S_F[1]:.2f}")
print("Wear vs bending: compare S_H^2 with S_F ->",
      f"pinion {res.S_H[0] ** 2:.2f} vs {res.S_F[0]:.2f}, "
      f"gear {res.S_H[1] ** 2:.2f} vs {res.S_F[1]:.2f}")

# Pinion straddle-mounted midway between two bearings: each carries half the mesh load
Fr_bearing = (F["Wt"] ** 2 + F["Wr"] ** 2) ** 0.5 / 2
LD = 20000 * 60 * n   # 20 000 h
sel = br.select_bearing(Fr_bearing, LD, RD=0.99, af=1.2, min_bore=30 * mm)
b, Creq, R = sel
print(f"\nBearing load {Fr_bearing:.0f} N each; required C10 = {Creq / 1e3:.1f} kN "
      f"-> {b.designation} (C10 = {b.C10 / 1e3:.1f} kN), reliability {R:.4f}, "
      f"pair reliability {br.system_reliability([R, R]):.4f}")
