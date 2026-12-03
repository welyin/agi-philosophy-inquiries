"""Paid four-leaf neutral clock, charge comparison, and reference-free return."""

import argparse
import hashlib
import itertools
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
I = np.eye(2, dtype=complex)
Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
BIRTH = np.array([[1, 0], [0, -1], [0, 1], [1, 0]], dtype=complex) / math.sqrt(2)
NAMES = ("O", "A", "B", "C")
ROWS = ("AA", "CB", "CA", "CO")
H = dict(zip(NAMES, (0, 1, 0, 1)))
Q = dict(zip(NAMES, (0, 0, 1, 1)))
LEAVES = ("C", "B", "C", "B")
TREE = np.kron(BIRTH, BIRTH) @ BIRTH


def tidy(number):
    return round(float(number), 10) + 0.


def propagate(route, tau, phi):
    evolution = np.ones((1, 1), dtype=complex)
    for name, active in zip(LEAVES, route):
        angle = active*(H[name]*tau + Q[name]*phi)
        phase = np.exp(-1j*active*H[name]*tau)
        evolution = np.kron(evolution, phase*(math.cos(angle)*I-1j*math.sin(angle)*Y))
    pulled = TREE.conj().T @ evolution @ TREE
    assert np.allclose(TREE @ pulled, evolution @ TREE)
    return pulled


def interferometer(route, tau, phi):
    mirror = route[2:] + route[:2]
    arm1 = propagate(route, tau, phi)
    arm2 = propagate(mirror, tau, phi)
    bright, dark = (arm1+arm2)/2, (arm1-arm2)/2
    signs = (1, -1, -1, 1)
    hc = sum(d*s*H[k] for d,s,k in zip(route, signs, LEAVES))
    qc = sum(d*s*Q[k] for d,s,k in zip(route, signs, LEAVES))
    angle = hc*tau + qc*phi
    phase = np.exp(-1j*tau*sum(H[k]*d for k,d in zip(LEAVES, route)))
    assert np.allclose(bright, phase*math.cos(angle)*I)
    assert np.allclose(dark, -1j*phase*math.sin(angle)*Y)
    # Includes all complex input columns and both orthogonal reference labels.
    bell = np.array([1,0,0,1], dtype=complex)/math.sqrt(2)
    twice = np.kron(dark @ dark, I) @ bell
    assert np.allclose(twice, np.vdot(bell, twice)*bell)
    return {"clock_charge_coefficients": [hc, qc], "bright": tidy(math.cos(angle)**2)}


def material_account():
    count = np.array([[row.count(child) for child in NAMES] for row in ROWS], dtype=int)
    stationary = np.array([3,4,2,6])
    assert np.array_equal(stationary @ count, 2*stationary)
    centers = np.array([H[k] for k in NAMES])
    cost = count @ centers - centers
    assert np.array_equal(cost, [2,0,2,0])
    for parent, row, expense in zip(NAMES, ROWS, cost):
        for sign in (-1, 1):
            left, right = row
            assert Q[parent]*sign == (Q[left]-Q[right])*sign
            assert (H[parent]*(1+sign) + expense ==
                    H[left]*(1+sign) + H[right]*(1-sign))
    inventory = np.array([1,0,0,0])
    paid = 0
    examples = []
    for generation in range(13):
        assert sum(inventory) == 2**generation and paid == inventory @ centers
        if generation in (0,1,2,4,8,12):
            examples.append({"generation": generation, "counts": inventory.tolist(),
                             "energy_quantum_units": int(paid)})
        paid += inventory @ cost
        inventory = inventory @ count
    return {"vertex_payments": cost.tolist(), "large_generation_type_fractions_numerator_over_15":
            stationary.tolist(), "examples": examples}


def calculate():
    tau, phi = math.pi/6, math.pi/8
    routes = {"neutral_siblings": (1,1,0,0), "charge_only": (0,0,0,1),
              "mixed": (1,0,0,0)}
    readings = {key: interferometer(route, tau, phi) for key, route in routes.items()}
    readings["mixed_reverse_source"] = interferometer(routes["mixed"], tau, -phi)
    pair = [2*readings[key]["bright"]-1 for key in ("neutral_siblings", "charge_only")]
    mixed = [2*readings[key]["bright"]-1 for key in ("mixed", "mixed_reverse_source")]
    assert np.isclose(sum(mixed), 2*np.prod(pair))
    assert np.allclose(TREE.conj().T @ TREE, I)
    caps = {}
    for cap in (1,4,8,32):
        worst = 1/(cap+1)
        excess = worst*(1-worst)**cap
        assert max(p*(1-p)**cap for p in np.linspace(0,1,501)) <= excess+1e-14
        caps[str(cap)] = {"worst_dark_probability": tidy(worst),
                          "maximum_nonreturn": tidy(excess)}
    return {"four_leaf_material_account": material_account(),
            "same_root_conditional_clock_and_charge": readings,
            "maximum_failure_after_L_extra_tries": caps}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    data = (json.dumps(calculate(), indent=2) + "\n").encode()
    path = HERE / "independent_results.json"
    if args.check:
        if path.read_bytes() != data:
            raise SystemExit("2003 independent results differ")
    else:
        path.write_bytes(data)
    print("2003 independent", hashlib.sha256(data).hexdigest()[:12])
