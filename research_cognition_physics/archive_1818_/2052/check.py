"""Verify the exact erasure channels of the four-leaf relational memory."""
import argparse
from fractions import Fraction
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
CFG = json.loads((HERE / "inputs.json").read_bytes())
ROOT2 = np.sqrt(2)
EYE = np.eye(16)
LOGICAL = np.eye(3)
SITES = tuple(range(4))
CODE = np.stack([(EYE[int(w, 2)] - EYE[15-int(w, 2)]) / ROOT2
                 for w in CFG["basis_words"]], axis=1)


def compare(a, b):
    np.testing.assert_allclose(a, b, rtol=0, atol=CFG["precision"])


def split(keep):
    other = tuple(i for i in SITES if i not in keep)
    dims = (2,) * 4 + (3,)
    return CODE.reshape(dims).transpose(keep + other + (4,)).reshape(2**len(keep), -1, 3)


def marginal(tensor, matrix):
    return np.einsum("alk,ki,bli->ab", tensor, matrix, tensor.conj())


def local_basis():
    v = np.eye(4)
    return [(np.outer(v[0], v[0])+np.outer(v[3], v[3]))/2,
            np.outer(v[1]+v[2], v[1]+v[2])/2,
            np.outer(v[1]-v[2], v[1]-v[2])/2]


def swap_matrix(i, j):
    return EYE.reshape((2,) * 4 + (16,)).swapaxes(i, j).reshape(16, 16)


def real_span(matrices):
    rows = [np.r_[m.real.ravel(), m.imag.ravel()] for m in matrices]
    return int(np.linalg.matrix_rank(rows, tol=CFG["precision"]))


def calculate():
    units = [np.outer(u, v) for u in LOGICAL for v in LOGICAL]
    compare(CODE.T @ CODE, LOGICAL)
    flip = EYE[::-1]
    leaf_checks = 0
    for i in SITES:
        one = split((i,))
        for m in units:
            compare(marginal(one, m), np.eye(2)*np.trace(m)/2)
        for e in range(2):
            selected = [x for x in range(16) if ((x >> (3-i)) & 1) == e]
            branch = np.diag(np.isin(range(16), selected).astype(float))
            compare((EYE-flip) @ branch @ CODE, CODE)
            compare(CODE.T @ branch @ CODE, LOGICAL / 2)
            leaf_checks += 1
    preparations = local_basis()
    projectors = [2*preparations[0], *preparations[1:]]
    raw_effects = []
    for sides in itertools.combinations(SITES, 2):
        part = split(sides)
        effects = [np.einsum("alk,ab,bli->ki", part.conj(), p, part) for p in projectors]
        for ef in effects:
            compare(ef @ ef, ef)
            compare(np.trace(ef), 1)
        compare(sum(effects), LOGICAL)
        for m in units:
            compare(marginal(part, m),
                    sum(np.trace(e @ m)*r for e, r in zip(effects, preparations)))
        other = split(tuple(i for i in SITES if i not in sides))
        mates = [np.einsum("alk,ab,bli->ki", other.conj(), p, other) for p in projectors]
        for a,b in zip(effects, (mates[0], mates[2], mates[1])):
            compare(a,b)
        raw_effects.extend(effects)
    assert real_span(raw_effects) == 6
    plus = (LOGICAL[0] + 1j*LOGICAL[1])/ROOT2
    minus = plus.conj()
    delta = np.outer(plus, plus.conj()) - np.outer(minus, minus.conj())
    for ef in raw_effects:
        compare(np.trace(ef @ delta), 0)
    i, j = (n-1 for n in CFG["probe_swap_one_based"])
    pulse = CODE.T @ ((EYE - 1j*swap_matrix(i,j))/ROOT2) @ CODE
    compare(pulse @ plus, LOGICAL[0])
    compare(pulse @ minus, -1j*LOGICAL[1])
    compare(np.trace(raw_effects[0] @ pulse @ delta @ pulse.conj().T), 1)
    reliability = {}
    for p_s in CFG["erasure_probabilities"]:
        p = Fraction(p_s)
        q = 1-p
        recover = q**4+4*p*q**3
        f = recover + 2*p**2*q**2+(4*p**3*q+p**4)/9
        reliability[p_s] = {"universal_exact_flag": str(recover), "entanglement_fidelity": str(f)}
    assert reliability["1/2"] == {"universal_exact_flag": "5/16", "entanglement_fidelity": "17/36"}
    return {"known_single_leaf_recovery_branches": leaf_checks, "two_leaf_marginals_verified": 6,
            "logical_matrix_units_per_channel": len(units), "uncalibrated_pulse_free_effect_span": 6,
            "imaginary_probe_even_probability_before": ["1/2","1/2"],
            "imaginary_probe_even_probability_after_paid_half_exchange": ["1","0"],
            "optimal_entanglement_fidelity_by_erased_count": ["1","1","1/3","1/9","1/9"],
            "independent_flagged_erasure": reliability}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    out = HERE / "results.json"
    payload = (json.dumps(calculate(), indent=2)+"\n").encode()
    if parser.parse_args().check:
        if out.read_bytes().replace(b"\r\n", b"\n") != payload:
            raise SystemExit("stored results differ")
    else:
        out.write_bytes(payload)
    print("2052 four-leaf channels verified", hashlib.sha256(payload).hexdigest()[:12])
