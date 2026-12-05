"""Clock and charge controls on separate inventories or one travelling controller."""

import argparse
import hashlib
import json
import math
import runpy
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
I = np.eye(2, dtype=complex)


def display(z):
    return [round(float(e), 10) + 0. for e in (z.real, z.imag)]


def binary_flags(u, v, angle):
    # Work first in local frames where the two single-control overlaps are real.
    a, b = abs(u), abs(v)
    k = math.sqrt((1-b*b)/(1-a*a))
    slope = k*np.exp(1j*angle)
    intercept = b-slope*a
    normal = intercept.conjugate()*slope
    tangent = 1j if abs(normal) < 1e-13 else 1j*normal/abs(normal)
    projection = a*tangent.real
    half = math.sqrt(1-a*a+projection**2)
    minus, plus = -projection-half, -projection+half
    distances = np.array([minus, plus])
    weights = np.array([plus, -minus])/(plus-minus)
    first = a + tangent*distances
    second = intercept + slope*first.conjugate()
    first *= u/a if a else 1
    second *= v/b if b else 1
    assert np.allclose(abs(first), 1) and np.allclose(abs(second), 1)
    assert np.isclose(weights@first, u) and np.isclose(weights@second, v)
    radius = math.sqrt((1-a*a)*(1-b*b))
    rotation = (u/a if a else 1)*(v/b if b else 1)
    assert np.isclose(weights@(first*second), u*v+rotation*np.exp(1j*angle)*radius)
    return weights, first, second


def shared_controller(target):
    initial = np.array([1., 0., 0.], complex)
    common = np.eye(3, dtype=complex)[[1,0,2]]
    second = np.eye(3, dtype=complex)
    off = math.sqrt(1-abs(target)**2)
    second[1:, 1:] = [[target, -off], [off, target.conjugate()]]
    assert np.allclose(second.conj().T@second, np.eye(3))
    advanced = common @ initial
    original = np.vdot(initial, second@initial)
    shifted = np.vdot(advanced, second@advanced)
    both = np.vdot(common@initial, second@common@initial)
    assert np.isclose(both,target)
    return {"first_and_second_alone": [display(1.), display(original)],
            "second_after_common_preparation": display(shifted),
            "both_open": display(both)}


def born_carrier(birth, y, a, b):
    # The left A gives C and B. The right A remains an active spectator.
    tree = np.kron(birth, I) @ birth
    plus, minus = (I+y)/2, (I-y)/2
    p = [plus, minus]
    output = []
    ket = np.array([1.,0.],dtype=complex)
    for n in (0,1,2,3):
        clock = a if n&1 else 1
        charge = b if n&2 else 1
        factor1 = minus+clock*plus
        # The physical B has sign opposite to its parent.
        factor2 = plus+charge*minus
        unitary = np.kron(np.kron(factor1, factor2), I)
        back = tree.conj().T @ unitary @ tree
        assert np.allclose(unitary @ tree, tree @ back)
        assert np.allclose(back, p[1]+clock*charge*p[0])
        final = back@ket
        output.append(abs(np.vdot(ket, final))**2)
    return output


def calculate():
    old = runpy.run_path(str(HERE.parent/"../archive_1818_1854/1824"/"check.py"))
    birth, _ = old["original"]()
    u, v = .8, .9
    out = {}
    for key, angle in (("lower",math.pi), ("upper",0.), ("imaginary",math.pi/2)):
        weights, a, b = binary_flags(u, v, angle)
        local = np.array([born_carrier(birth,old["Y"],x,y) for x,y in zip(a,b)])
        bright = weights@local
        w = weights@(a*b)
        assert np.allclose(bright, [1,(1+u)/2,(1+v)/2,(1+w.real)/2])
        out[key] = {"coin_probabilities": [display(float(x))[0] for x in weights],
                    "first_phases": [display(x) for x in a],
                    "second_phases": [display(x) for x in b],
                    "joint_overlap": display(w), "joint_bright": display(bright[-1])[0]}
    for a0,b0 in ((.34+.71j,-.14+.9j), (0,0), (.4,.4)):
        for t in np.linspace(0, 2*math.pi, 15):
            binary_flags(a0,b0,t)
    probes = {str(z):shared_controller(z) for z in (1.,-1.,0.,.3+.4j)}
    eps = 2*math.sqrt(math.log(240)/40000)
    return {"individual_overlaps": [u,v], "separate_uncorrelated_bright": (1+u*v)/2,
            "local_classically_correlated": out, "shared_travelling_controller":probes,
            "illustrative_95pct_all_six_quadratures_complex_radius":display(eps)[0],
            "product_residual_tolerance":display(3*eps+eps**2)[0]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    data = (json.dumps(calculate(), indent=2) + "\n").encode()
    path = HERE/"independent_results.json"
    if args.check:
        if data != path.read_bytes():
            raise SystemExit("2005 independent results differ")
    else:
        path.write_bytes(data)
    print("2005 independent", hashlib.sha256(data).hexdigest()[:12])
