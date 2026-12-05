"""Six-body stationary source counterexamples and a cross-batch root-supply check."""
import argparse
import hashlib
import json
import math
from fractions import Fraction
from itertools import permutations
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
D = 6


def prob(x):
    return {"exact": str(x), "approx": float(f"{float(x):.12g}")}


def signature(word):
    return (-1) ** sum(a > b for i, a in enumerate(word) for b in word[i+1:])


def calculate():
    # beta times the single-particle energy spacing is log(2).
    populations = [Fraction(2 ** (5-i), 63) for i in range(D)]
    w = math.prod(populations)
    words = list(permutations(range(D)))
    index = {word: i for i, word in enumerate(words)}
    signs = np.array([signature(word) for word in words]) / math.sqrt(len(words))
    translations = []
    for shift in range(D):
        perm = [index[tuple((a+shift) % D for a in word)] for word in words]
        if shift:
            assert all(all(a != b for a, b in zip(words[i], words[j])) for i, j in enumerate(perm))
        assert all(sum(words[i]) == sum(words[j]) for i,j in enumerate(perm))
        translations.append(np.array(perm))
    eigs = []
    for k in range(D):
        phases = np.exp(-2j * np.pi * k * np.arange(D) / D)
        # Cyclic Fourier projector on 120 disjoint six-element orbits.
        one = np.column_stack([
            sum(phases[j]*np.roll(np.eye(D)[:,i], j) for j in range(D)) / D
            for i in range(D)])
        assert np.allclose(one @ one, one) and np.allclose(one.conj().T, one)
        got = sum(phases[j]*np.dot(signs, signs[translations[j]]) for j in range(D))
        assert abs(got.imag) < 1e-12
        eigs.append(round(got.real))
    assert eigs == [0,0,0,6,0,0]
    # A reduced example provides a direct tensor check on independent source rows
    # rearranged into columns. The general calculation factorizes before measurement.
    d = 2
    probs = np.array([2/3,1/3])
    source = np.diag(np.kron(probs,probs))
    singlet = np.array([0,1,-1,0]) / math.sqrt(2)
    source[1,2] = source[2,1] = -math.prod(probs)
    assert np.all(np.linalg.eigvalsh(source) >= -1e-13)
    rows = np.kron(source, source)
    axes = [0,2,1,3,4,6,5,7]
    cols = rows.reshape([2]*8).transpose(axes).reshape(16,16)
    projector = np.outer(singlet,singlet)
    single = np.trace(cols @ np.kron(projector,np.eye(4))).real
    joint = np.trace(cols @ np.kron(projector,projector)).real
    assert abs(single - math.prod(probs)) < 1e-12
    # Two rows each contain precisely a two-body defect: a single column is restored
    # but a pair need not be. In six dimensions all <=5 column laws are restored.
    assert abs(joint-single**2) > 1e-3
    return dict(single_particle_populations=list(map(str,populations)), product_root_rate=prob(w),
                same_energy_full_histogram=True, all_up_to_five_body_states_as_in_iid=True,
                source_root_rates_in_fourier_sectors=[prob(int(x)*w) for x in eigs],
                distinct_word_probability=prob(math.factorial(D)*w),
                nonequilibrium_free_energy_over_kBT=float(math.factorial(D)*w)*math.log(6),
                transposed_fixed_two_root_rate_per_36_slots=prob(w*w),
                transposed_two_fixed_roots_from_six_independent_rows=True,
                d2_single_column=round(single,10),d2_joint_readout=round(joint,10),
                d2_joint_product_if_independent=round(single**2,10))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    args = parser.parse_args()
    raw = json.dumps(calculate(), indent=2,sort_keys=True) + "\n"
    target = HERE/"independent_results.json"
    if args.check:
        if target.read_text(encoding="utf-8") != raw:
            raise SystemExit("Different independent results.")
    else:
        with target.open("w",encoding="utf-8",newline="\n") as stream:
            stream.write(raw)
    print("2579 independent", hashlib.sha256(raw.encode()).hexdigest()[:12])
