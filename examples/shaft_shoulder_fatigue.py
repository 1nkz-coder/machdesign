"""Worked example: fatigue check at a shaft shoulder.

A rotating 30 mm AISI 1050 CD shaft, machined, has a shoulder fillet of
r = 3 mm (Kt = 1.65 from a stepped-shaft chart). At the fillet the nominal
bending stress is fully reversed at 80 MPa, with a steady axial-plus-bending
mean of 40 MPa. Check fatigue (Goodman, Gerber, ASME-elliptic) and first-cycle
yield at 99 % reliability.
"""

from machdesign import concentration as kc
from machdesign import fatigue, materials
from machdesign.units import MPa, mm

steel = materials.get("AISI 1050 CD")
print(steel)

Se, f = fatigue.marin_endurance_limit(
    steel.Sut, finish="machined", d=30 * mm, reliability=0.99, return_factors=True
)
print(f"Marin: ka={f.ka:.3f} kb={f.kb:.3f} ke={f.ke:.3f} -> Se = {Se / MPa:.1f} MPa")

q = kc.notch_sensitivity(3 * mm, steel.Sut)
Kf = kc.fatigue_kf(1.65, q)
print(f"q = {q:.3f}, Kf = {Kf:.3f}")

sa, sm = Kf * 80 * MPa, Kf * 40 * MPa
for crit in ("goodman", "gerber", "asme_elliptic"):
    n = fatigue.fatigue_safety_factor(sa, sm, Se, Sut=steel.Sut, Sy=steel.Sy, criterion=crit)
    print(f"  n_fatigue ({crit:13s}) = {n:.2f}")
print(f"  n_yield (Langer)          = {fatigue.langer_yield_factor(sa, sm, steel.Sy):.2f}")
