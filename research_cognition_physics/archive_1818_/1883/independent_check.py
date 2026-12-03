"""Certify the trace probe on the same material even when its colour preparation is imperfect."""
import argparse
from fractions import Fraction
import hashlib
import itertools
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
D = 3
EYE = np.eye(D)


def permute_slots(order):
    unitary = np.zeros((27,27))
    for column, x in enumerate(itertools.product(range(D), repeat=3)):
        unitary[np.ravel_multi_index(tuple(x[i] for i in order), (D,D,D)), column] = 1
    return unitary


def local(op, site):
    factors = [op if j==site else EYE for j in range(3)]
    return np.kron(np.kron(factors[0], factors[1]), factors[2])


def calculate():
    old = json.loads((HERE.parent/"1881/results.json").read_bytes())
    old_fidelity = old["forward_results_occupancy_and_full_joint_pass"]["phase_flip_outside_two_directions"][1]
    alt = np.zeros(27)
    for perm in itertools.permutations(range(3)):
        inversions = sum(perm[i]>perm[j] for i in range(3) for j in range(i+1,3))
        alt[np.ravel_multi_index(perm,(3,3,3))] = (-1)**inversions / np.sqrt(6)
    sign = np.outer(alt, alt)
    p = (np.eye(27)-permute_slots((1,0,2)))/2
    q = (np.eye(27)-permute_slots((0,2,1)))/2
    mixed = p-sign
    sandwich = p @ q @ p
    assert np.allclose(sandwich, sign+mixed/4)
    source = local(np.diag([1,1,-1]),2) @ alt
    weight = abs(alt @ source)**2
    assert np.isclose(weight, old_fidelity) and np.isclose(weight, 1/9)
    chances = []
    for n in range(4):
        op = np.linalg.matrix_power(sandwich,n) @ p
        assert np.allclose(op, sign+mixed/(4**n))
        pass_probability = Fraction(1,9) + Fraction(8,9*16**n)
        assert np.isclose(np.linalg.norm(op @ source)**2, float(pass_probability))
        chances.append(pass_probability)
    epsilon = 16*(chances[2]-chances[3])/(15*chances[2])
    assert epsilon == Fraction(1,33)
    # A real rotation pair attains the maximum bias on the entire mixed subspace.
    c, s = np.cos(np.pi/4), np.sin(np.pi/4)
    u = np.array([[c,-s,0],[s,c,0],[0,0,1]])
    v = np.diag([1,-1,-1])
    w = (v@u).T @ (u@v)
    quadrature = (w-w.T)/(2j)
    avg = sum(local(quadrature, site) for site in range(3))/3
    assert np.allclose(sign@avg,0)
    assert np.allclose(np.linalg.eigvalsh(mixed@avg@mixed)[[0,-1]],[-2/3,2/3])
    omega = np.exp(2j*np.pi/3)
    clock = np.diag([1,omega,omega**2])
    shift = np.roll(EYE, 1, axis=0)
    witness = (shift@clock).conj().T @ (clock@shift)
    assert np.allclose(witness, omega*EYE)
    # Illustrative exact frequencies to be replaced by independent observed frequencies.
    attempts = 4096
    margin = math.sqrt(math.log(4/.05)/(2*attempts))
    upper = min(1., 16/15*(1-max(0., float(chances[3])-margin) /
                                   min(1., float(chances[2])+margin)))
    return {
        "old_source_weight_exact": "1/9",
        "negative_screen_success_probabilities_n0_to_n3": [str(prob) for prob in chances],
        "contamination_conditional_on_two_complete_cycles": str(epsilon),
        "sharp_false_quadrature_ceiling_with_real_or_reducible_transports": str(Fraction(2,3)*epsilon),
        "quadrature_abs_on_weyl_pair": round(float(abs(witness.trace().imag)/3),12),
        "two_separate_samples_per_filter_length": attempts,
        "simultaneous_95pct_frequency_halfwidth": round(margin,12),
        "illustrative_95pct_false_signal_ceiling_from_exact_frequencies": round(2*upper/3,12),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    args = parser.parse_args()
    result = calculate()
    path = HERE/"independent_results.json"
    if args.check:
        if result != json.loads(path.read_bytes()):
            raise SystemExit("Registered separation differs")
        print("1883 independent verified", hashlib.sha256(json.dumps(result,sort_keys=True).encode()).hexdigest()[:12])
    else:
        path.write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
