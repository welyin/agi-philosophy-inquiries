"""Separate the angular impulses on two independently driven supports."""
import argparse
import json
from fractions import Fraction as F
from pathlib import Path


def response(f, a, b):
    common = a + f*b
    shape = a-b
    locked = (1-f)*b
    scale = a+b
    tt = shape**2 / (scale*common)
    tl = shape * locked / (scale*common)
    ll = (locked + locked**2/common) / scale
    return tt, tl, ll


def calculate():
    for f in [F(i, 10) for i in range(1, 11)]:
        for a in [F(i, 4) for i in range(1, 9)]:
            b = F(1)
            tt, tl, ll = response(f, a, b)
            assert tt >= 0 and ll >= 0 and tt*ll >= tl**2
            for trap, lattice in [(1, 0), (0, 1), (1, 1), (1, -2)]:
                phase = ((a-b)*trap + (1-f)*b*lattice)/(a+f*b)
                momentum = ((a-f*b)*phase + (1-f)*b*lattice)/(a+b)
                assert momentum == (tt+tl)*trap + (tl+ll)*lattice
                kinetic = ((a+f*b)*phase**2 + (1-f)*b*lattice**2)/(a+b)
                assert kinetic == tt*trap**2 + 2*tl*trap*lattice + ll*lattice**2
    a, b, f = F(4, 9), F(1), F(1, 4)
    tt, tl, ll = response(f, a, b)
    fixed, lattice_only = tt+tl, tl+ll
    return {"example_geometry_frequency_Hz": [54, 36], "assumed_longitudinal_fraction": str(f),
            "generalized_inertia_over_rigid": [[str(tt), str(tl)], [str(tl), str(ll)]],
            "fixed_lattice_atomic_angular_response": str(fixed),
            "lattice_only_atomic_angular_response": str(lattice_only),
            "corotating_atomic_angular_response": str(fixed+lattice_only),
            "lattice_over_trap_at_zero_atom_angular_momentum": str(-fixed/lattice_only),
            "checked_kinetic_and_angular_identities": 320}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    values = calculate()
    if args.check:
        assert values == json.loads(Path(__file__).with_name("independent_results.json").read_bytes())
    else:
        print(json.dumps(values, indent=2))
