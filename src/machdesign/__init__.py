"""machdesign — machine design calculations in Python.

Modules
-------
units          SI conversion constants and optional pint support
materials      engineering materials database
sections       cross-section properties
stress         stress states, principal stresses, Mohr's circle, cylinders,
               press fits, rotating disks, curved beams, Hertz contact
failure        static failure theories
concentration  stress concentration and notch sensitivity
fatigue        stress-life, mean-stress criteria, rainflow, Miner, strain-life
fracture       linear-elastic fracture mechanics, Paris law
shafts         stepped-shaft beam solver, critical speeds, fatigue design
keys           parallel keys and shear pins
fasteners      threads, bolt grades, bolted joints, bolt groups, power screws
welds          butt and fillet welds, weld groups (torsion and bending)
springs        compression, extension, torsion and Belleville springs
bearings       rolling bearings: life, reliability, equivalent loads, selection
journal_bearings  hydrodynamic bearings: Petroff, Raimondi-Boyd, Ocvirk, numerical
                  Reynolds solver for any l/d, heat balance
gears          spur/helical/bevel/worm geometry and forces, Lewis, AGMA, trains
tooth_form     generated involute tooth, Lewis Y and AGMA J from geometry
belts          flat, V and timing belts
chains         roller chains and wire rope
clutches_brakes  disk/cone clutches, drum (short/long shoe) and band brakes
flywheels      energy fluctuation, inertia, rim sizing and stresses
couplings      flange and friction couplings, universal joints

Quick start
-----------
>>> from machdesign import materials, fatigue
>>> from machdesign.units import MPa, mm
>>> steel = materials.get("AISI 1050 CD")
>>> Se = fatigue.marin_endurance_limit(steel.Sut, finish="machined", d=30*mm)
>>> round(Se / MPa, 1)
237.2
"""

from . import (
    bearings,
    belts,
    chains,
    clutches_brakes,
    concentration,
    couplings,
    failure,
    fasteners,
    fatigue,
    flywheels,
    fracture,
    gears,
    journal_bearings,
    keys,
    materials,
    sections,
    shafts,
    springs,
    stress,
    tooth_form,
    units,
    welds,
)
from .materials import Material
from .stress import StressState

__version__ = "1.0.0"
__author__ = "Brakohiapa Amoako Kofi"

__all__ = [
    "units", "materials", "sections", "stress", "failure", "concentration", "fatigue",
    "fracture", "shafts", "keys", "fasteners", "welds", "springs", "bearings",
    "journal_bearings", "gears", "belts", "chains", "clutches_brakes", "flywheels",
    "couplings", "tooth_form",
    "Material", "StressState", "__version__",
]
