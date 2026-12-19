# Getting started

```bash
pip install "machdesign[units,plot]"
```

## Units

All functions use SI internally. Either multiply by conversion constants:

```python
from machdesign.units import MPa, mm, kN
F = 12 * kN
d = 25 * mm
```

or pass pint quantities, which are converted automatically.

## A static failure check

```python
from machdesign import materials, failure, StressState
from machdesign.units import MPa

steel = materials.get("AISI 1018 CD")
state = StressState(sx=120 * MPa, txy=70 * MPa)
n = failure.static_safety_factor(state, steel)   # von Mises for ductile
```

## A fatigue check with a load history

```python
from machdesign import fatigue
from machdesign.units import MPa

curve = fatigue.sn_curve(Sut=630 * MPa, Se=220 * MPa)
history = [0, 300, -150, 250, -280, 100, 0]          # MPa
D = fatigue.damage_from_history([h * MPa for h in history], curve)
print("Miner damage per block:", D)
```

See `examples/` in the repository for complete worked problems.
